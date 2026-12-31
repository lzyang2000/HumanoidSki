"""Estimate the value of each wall trick from paired closed-loop rollouts."""

import argparse
from pathlib import Path

import torch

from skiing.control import CONTROL_DT
from skiing.course import course_for
from skiing.policy import Policy, load_policy
from skiing.sim.batch import Batch
from skiing.training.objective import Objective
from skiing.training.rider import ridge
from skiing.training.runout import explore_walls


def trials(
    rig: Batch, actor: Policy, seed: int, strength: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Share launch and sensor disturbances across the four candidate pairs."""
    n = rig.num_envs
    ids = torch.arange(n, device=rig.device)
    rig.reset(seed, strength, paired=n // 4)
    actor.reset(rig.rest, right=ids % 2)
    wall = actor.wall
    pipe = rig.course.pipe
    if pipe is None or wall is None or "gestures" not in wall.weights:
        raise ValueError("Fit the wall gestures before estimating outcomes")
    variants = ids // (n // 4)
    explore_walls(actor, variants)
    objective = Objective(rig)
    data = rig.sim.data
    failed = torch.zeros_like(ids, dtype=torch.bool)
    duration = rig.rest.new_zeros(n, 2)
    height = rig.rest.new_full((n, 2), -10.0)
    load = torch.zeros_like(duration)
    speed = torch.zeros_like(duration)
    margin = torch.ones_like(duration)
    survived = torch.zeros_like(duration, dtype=torch.bool)
    # Separate scores at the trough and after leaving the second wall.
    # Simulation state only appears in these training targets.
    for tick in range(330):
        frame = rig.capture() if tick % 2 == 0 else None
        rig.move(actor.step(*rig.sensors(), frame), failed)
        gap = rig.gap()
        room, hit = objective.limits()
        rate = (data.qvel[:, 6:].abs() / objective.rate).amax(1)
        failed |= rig.ended(gap) | (hit > 0) | (room < 0) | (rate > 1)
        j = int(tick >= 150)
        boot = data.xipos[:, rig.ski_ids]
        lip = pipe.height + boot[:, :, 0] * rig.course.pieces[0][2]
        height[:, j] = torch.maximum(height[:, j], (boot[:, :, 2] - lip).amin(1))
        force = rig.loads.sum(1)
        free = (
            (force < 5)
            & (rig.poles.sum(1) < 5)
            & (data.qpos[:, 1].abs() > pipe.half_flat)
        )
        duration[:, j] += free * CONTROL_DT
        load[:, j] = torch.maximum(load[:, j], force / objective.weight)
        speed[:, j] = torch.maximum(speed[:, j], rate)
        margin[:, j] = torch.minimum(margin[:, j], room)
        if tick in (149, 329):
            survived[:, j] = (
                (~failed) & (data.qvel[:, 0] > 6) & (wall.phase >= 3 * (j + 1))
            )
    clean = survived & (duration > 0.55) & (height > 0)
    # Prefer a clean re-entry with lower impact, room for joint travel and
    # speed reserve. Also credit first hits which set up a second landing.
    quality = (
        0.45
        + 0.15 * (height / 0.65).clamp(0, 1)
        + 0.14 * (margin / 0.10).clamp(0, 1)
        + 0.14 * (1 - speed).clamp(0, 1)
        + 0.12 * (1 - load / 6).clamp(0, 1)
    )
    reward = torch.where(clean, quality, 0.0)
    reward[:, 0] = 0.75 * reward[:, 0] + 0.25 * reward[:, 1]
    valid = (wall.tricks >= 0) & (wall.context.isfinite().all(-1)) & reward.isfinite()
    print(
        "airborne",
        strength,
        clean.float().view(4, -1, 2).mean(1).tolist(),
        "chosen",
        valid.sum(0).tolist(),
        flush=True,
    )
    return wall.context, reward, torch.where(valid, wall.tricks, -1)


def estimate(
    x: torch.Tensor, target: torch.Tensor, options: torch.Tensor
) -> dict[str, torch.Tensor]:
    """Fit both competing outcomes in common units for each approach."""
    columns = [x[options[:, j] >= 0, j] for j in range(2)]
    mean = torch.stack([v.mean(0) for v in columns])
    scale = torch.stack([v.std(0) for v in columns]).clamp_min(0.0001)
    features = torch.nn.functional.pad(
        ((x - mean) / scale).clamp(-4, 4), (0, 1), value=1.0
    )
    weights = []
    for j in range(2):
        values = []
        for option in range(2):
            use = options[:, j] == option
            data = features[use, j]
            y = target[use, j]
            if len(y) < data.size(1):
                raise ValueError("Too few valid examples of one aerial")
            avg = y.mean()
            coeff = ridge(data, y - avg, len(y) * 0.08)
            coeff[-1] += avg
            print(
                "wall",
                j + 1,
                "option",
                option,
                "mean",
                float(avg),
                "std",
                float((data @ coeff).std()),
                flush=True,
            )
            values.append(coeff)
        weights.append(torch.stack(values, 1))
    return {"mean": mean, "scale": scale, "choice": torch.stack(weights)}


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--envs", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=414401)
    parser.add_argument("--strength", type=float, default=0.02)
    args = parser.parse_args()
    if args.envs < 256 or args.envs % 32 or not 0 < args.strength <= 1:
        parser.error(
            "Use at least 256 environments in blocks of 32 and a noise scale in (0, 1]"
        )
    torch.set_num_threads(1)
    actor = load_policy(args.input, args.envs, "cuda:0")
    rig = Batch(
        actor.body.name,
        course_for(actor.body.name, "halfpipe"),
        args.envs,
        actor.device,
        ls_iterations=160,
    )
    samples = [
        trials(rig, actor, args.seed + i, args.strength * level)
        for i, level in enumerate((0.25, 0.6, 1.0))
    ]
    x, y, options = [torch.cat(column).cpu() for column in zip(*samples, strict=True)]
    ckpt = torch.load(args.input, weights_only=True, map_location="cpu")
    ckpt["wall"].update(estimate(x, y, options))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ckpt, args.output)


if __name__ == "__main__":
    main()
