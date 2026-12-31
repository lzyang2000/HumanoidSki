"""Fit perception and feedback readouts from the robot's own trials."""

import argparse
import gc
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from mjlab.utils.lab_api.math import matrix_from_quat
from torch import nn

from skiing.control import AERIAL, NAMES, STYLES, TRICKS
from skiing.course import course_for
from skiing.evaluation import trials
from skiing.metrics import Metrics
from skiing.policy import STYLE_TICK, Policy, load_policy
from skiing.sim.batch import Batch
from skiing.vision import LATENT, Perception

# Disturbance multiplier, in-run offset [m] and relative launch speed variation.
CONDITIONS = (
    (1.0, 0.0, 0.0),
    (2.0, 0.0, 0.0),
    (0.02, 0.0, 0.045),
    (0.05, 0.8, 0.03),
    (1.0, 0.9, 0.02),
    (1.0, 0.0, 0.04),
    (2.0, 0.0, 0.02),
    (1.0, 1.4, 0.0),
    (0.25, 0.0, 0.04),
    (0.7, 0.3, 0.03),
    (1.0, 0.0, 0.0),
    (2.0, 0.0, 0.0),
    (0.01, 0.2, 0.02),
    (0.01, 0.0, 0.02),
    (0.2, 1.6, 0.03),
    (0.1, 0.0, 0.04),
    (1.0, 0.15, 0.012),
    (2.0, 1.3, 0.01),
    (1.0, 2.0, 0.03),
    (0.1, 2.3, 0.012),
    (1.0, 0.0, 0.0),
    (2.0, 0.0, 0.0),
    (0.5, 0.5, 0.025),
    (1.0, 0.0, 0.024),
    # Keep near-nominal sensor histories in the calibration set alongside
    # longer and shorter approaches to the jump.
    (0.08, 0.0, 0.0),
    (0.25, 0.0, 0.0),
    (0.45, 0.0, 0.0),
    (0.05, 2.8, 0.0),
    (0.12, 2.8, 0.0),
    (0.6, 2.8, 0.0),
    (1.0, 2.8, 0.0),
    (1.0, 2.8, 0.012),
)


@torch.inference_mode()
def calibrate_surface(rig: Batch, policy: Policy, seed: int) -> torch.Tensor:
    """Fit a linear readout of glide, grip and launch speed on carving runs."""
    if rig.course.name != "carving" or not policy.actor.canonical:
        raise ValueError("Surface calibration needs a mirrored carving policy")
    rig.reset(seed, 1.15)
    ids = torch.arange(rig.num_envs, device=rig.device)
    policy.reset(rig.rest, ids % 2)
    # Supervised targets only. The recurrent state comes from the same
    # time-stamped sensor observations used at inference.
    nominal = rig.material.new_tensor(rig.host.material[:2])
    scale = nominal.new_tensor([0.008, 0.12])
    speed = rig.sim.data.qvel[:, :1] / rig.host.velocity[0]
    labels = torch.cat(
        ((rig.material[:, :2] - nominal) / scale, (speed - 1.0) / 0.05), 1
    ).double()
    width = policy.actor.width + 1
    gram = labels.new_zeros((width, width))
    cross = labels.new_zeros((width, 3))
    stopped = torch.zeros_like(ids, dtype=torch.bool)
    for tick in range(rig.max_episode_length):
        depth = rig.capture() if tick % 2 == 0 else None
        command = policy.step(*rig.sensors(), depth)
        if tick % 5 == 0:
            keep = ~stopped & (
                policy.ctrl.mode == NAMES.index("carving-left") + ids % 2
            )
            x = F.pad(policy.ctrl.memory[0].double(), (0, 1), value=1.0) * keep[:, None]
            gram.addmm_(x.T, x)
            cross.addmm_(x.T, labels)
        rig.move(command, stopped)
        stopped |= rig.ended(rig.gap())
        if tick % 16 == 15 and stopped.all():
            break
    if gram[-1, -1] == 0:
        raise RuntimeError("No carving runs selected for surface calibration")
    # Ridge regression with an unpenalized intercept. Streaming the normal
    # equations avoids retaining a full batch of recurrent histories.
    gram.diagonal()[:-1].add_(gram[-1, -1] * 1e-6)
    return torch.linalg.solve(gram, cross).T.float().cpu()


def orientation_scatter(skis: torch.Tensor, active: torch.Tensor) -> torch.Tensor:
    """Angular variation within each training group in the skis' local axes."""
    # The skew part of mean(R)^T R gives a signed, periodic measure of
    # deviation. It stays continuous across a full spin or an inverted pose.
    weight = active[..., None, None].float()
    center = (skis * weight).sum(1, keepdim=True) / weight.sum(
        1, keepdim=True
    ).clamp_min(1)
    relative = center.mT @ skis
    skew = relative - relative.mT
    error = torch.stack((skew[..., 2, 1], skew[..., 0, 2], skew[..., 1, 0]), -1)
    return (6.0 * error).clamp(-1.5, 1.5)


@torch.inference_mode()
def calibrate_flight(rig: Batch, policy: Policy, seed: int) -> torch.Tensor:
    """Fit one three-axis error readout per jump using only the GRU as input."""
    count = len(TRICKS)
    if not rig.jump or rig.num_envs % count or rig.num_envs < count * 2:
        raise ValueError("Flight calibration needs at least two groups of eight jumps")
    rig.reset(seed, 1.15)
    intent = torch.arange(rig.num_envs, device=rig.device) % count
    policy.reset(rig.rest, request=F.one_hot(intent, count).float())
    width = policy.actor.width + 1
    gram = torch.zeros((count, width, width), device=rig.device, dtype=torch.float64)
    cross = gram.new_zeros((count, width, 3))
    stopped = torch.zeros_like(intent, dtype=torch.bool)
    for tick in range(rig.max_episode_length):
        depth = rig.capture() if tick % 2 == 0 else None
        command = policy.step(*rig.sensors(), depth)
        if tick % 3 == 0:
            keep = (~stopped & (policy.ctrl.mode == AERIAL + intent)).view(-1, count).T
            # Compare simultaneous approaches only to generate training
            # labels. No time-indexed table or group state leaves this fit.
            skis = matrix_from_quat(rig.sim.data.xquat[:, rig.ski_ids]).mean(1)
            skis = skis.view(-1, count, 3, 3).transpose(0, 1)
            target = orientation_scatter(skis, keep).double()
            x = F.pad(policy.ctrl.memory[0].double(), (0, 1), value=1.0)
            x = x.view(-1, count, width).transpose(0, 1) * keep[..., None]
            gram.baddbmm_(x.mT, x)
            cross.baddbmm_(x.mT, target)
        rig.move(command, stopped)
        stopped |= rig.ended(rig.gap())
        if tick % 16 == 15 and stopped.all():
            break
    if (gram[:, -1, -1] == 0).any():
        raise RuntimeError("Not all requested jumps were triggered during calibration")
    gram.diagonal(dim1=1, dim2=2)[:, :-1].add_(gram[:, -1, -1, None] * 2e-7)
    return torch.linalg.solve(gram, cross).mT.float().cpu()


@torch.no_grad()
def starts(policy: Policy, seed: int) -> torch.Tensor:
    """Record calibration and six IMU packets before the first decision."""
    data = []
    for i, task in enumerate(STYLES):
        rig = Batch(
            policy.body.name,
            course_for(policy.body.name, task),
            policy.count,
        )
        for n, strength in enumerate((0.2, 1.0, 2.0)):
            rig.reset(seed + 7 * i + n, strength, speed=0.02)
            policy.reset(rig.rest)
            for t in range(STYLE_TICK + 1):
                camera = rig.capture() if t % 2 == 0 else None
                action = policy.step(*rig.sensors(), camera)
                if t != STYLE_TICK:
                    rig.move(action)
            data.append(
                torch.cat(
                    (
                        policy.start,
                        policy.imu_sum / (STYLE_TICK + 1),
                        rig.rest.new_full((policy.count, 1), i),
                    ),
                    1,
                )
            )
        del rig
        gc.collect()
    return torch.cat(data)


def launch(net: Perception, data: torch.Tensor, steps: int) -> None:
    opt = torch.optim.AdamW(net.technique.parameters(), lr=0.003)
    for i in range(steps):
        x = data[torch.randint(len(data), (512,), device=data.device)]
        scores = net.ground(x[:, :3], x[:, 3:9])
        loss = F.cross_entropy(scores, x[:, 9].long())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if (i + 1) % 250 == 0 or i + 1 == steps:
            print(
                "Launch",
                i + 1,
                round(loss.item(), 5),
                float((scores.argmax(1) == x[:, 9]).float().mean()),
                flush=True,
            )


def utility(row: Metrics, preference: float) -> float:
    if not row["passed"]:
        return 0.0
    spin = min(abs(float(row["air_rotation_deg"])) / 720, 1.0)
    error = math.hypot(float(row["pitch_error_deg"]), float(row["yaw_error_deg"]))
    return 1.0 - preference * (
        0.16 - 0.12 * spin - 0.04 * math.exp(-((error / 14) ** 2))
    )


def outcomes(policy: Policy, seed: int, count: int, preference: float) -> torch.Tensor:
    """The strict evaluator supplies targets. Inputs are frozen at commitment."""
    robot = policy.body.name
    complete = policy.runout is not None and "brake" in policy.runout
    # Once landing and braking are available, choose tricks by the outcome
    # of the whole sequence. Include clean snow alongside perturbed starts.
    conditions = (
        ((0.0, 0.0, 0.0), (0.02, 0.0, 0.0), *CONDITIONS) if complete else CONDITIONS
    )
    rig = Batch(
        robot,
        course_for(robot, "big-air", complete=complete),
        policy.count,
        iterations=20,
        ls_iterations=160,
    )
    data = []
    choices = torch.arange(policy.count) % len(TRICKS)
    for i in range(count):
        strength, position, speed = conditions[i % len(conditions)]
        result = trials(
            rig,
            policy,
            seed + i,
            strength=strength,
            position=position,
            speed=speed,
            balanced=True,
            sample=False,
        )
        selected = torch.tensor([r["selected"] for r in result.rows], dtype=torch.bool)
        reward = torch.tensor([utility(r, preference) for r in result.rows])
        data.append(
            torch.cat((result.context, choices[:, None], reward[:, None]), 1)[selected]
        )
        print(
            "Outcomes",
            i + 1,
            (reward > 0).view(-1, len(TRICKS)).sum(0).tolist(),
            flush=True,
        )
    if not any(len(batch) for batch in data):
        raise RuntimeError(
            "No observed kicker. Check launch classification and camera calibration."
        )
    return torch.cat(data).to(policy.device)


def fit_choice(net: Perception, data: torch.Tensor, steps: int) -> None:
    context, index, rewards = data[:, :-2], data[:, -2].long(), data[:, -1]
    layer = net.outcomes[0]
    assert isinstance(layer, nn.Linear)
    mean = context.mean(0)
    scale = context.std(0).clamp_min(0.003)
    scale[:LATENT].clamp_min_(0.045)
    x = (context - mean) / scale
    optimizer = torch.optim.AdamW(
        net.outcomes.parameters(), lr=0.002, weight_decay=0.02, fused=data.is_cuda
    )
    for i in range(steps):
        ids = torch.randint(len(x), (2048,), device=x.device)
        values = net.outcomes(x[ids]).gather(1, index[ids, None]).squeeze(1)
        loss = F.binary_cross_entropy_with_logits(values, rewards[ids])
        fraction = (i + 1) / steps
        optimizer.param_groups[0]["lr"] = 0.003 * min(
            0.05 + 20 * fraction, 0.52 + 0.48 * math.cos(math.pi * fraction)
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.outcomes.parameters(), 1.0)
        optimizer.step()
        if (i + 1) % 400 == 0 or i + 1 == steps:
            print("Expected jump scores", i + 1, round(loss.item(), 5), flush=True)
    # Fold calibration into the first layer for inference.
    with torch.no_grad():
        layer.weight.div_(scale)
        layer.bias.sub_(layer.weight @ mean)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("launch", "choice"))
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--envs", type=int, default=4096)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--batches", type=int, default=len(CONDITIONS))
    parser.add_argument("--seed", type=int, default=491901)
    parser.add_argument(
        "--preference",
        type=float,
        default=0.75,
        help="Reward harder rotations after a strict pass",
    )
    args = parser.parse_args()
    if (
        args.envs < 8
        or args.envs % 8
        or not 0 <= args.preference <= 1
        or args.batches < 1
        or (args.steps is not None and args.steps < 1)
    ):
        parser.error(
            "Use sets of eight worlds, positive counts and preference in [0, 1]"
        )
    torch.set_num_threads(1)
    policy = load_policy(args.input, args.envs, "cuda:0")
    state = torch.load(args.input, weights_only=True, map_location="cpu")
    if args.stage == "choice":
        data = outcomes(policy, args.seed, args.batches, args.preference)
    else:
        data = starts(policy, args.seed)
    torch.manual_seed(args.seed)
    net = Perception().to(policy.device)
    if args.stage == "choice":
        fit_choice(net, data, args.steps or 2500)
        part = "outcomes"
    else:
        launch(net, data, args.steps or 1750)
        part = "technique"
    for name, weight in net.state_dict().items():
        if name.startswith(part + "."):
            state["front"][name] = weight.cpu()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    torch.save(state, args.output)
    print(f"Fitted {part} from {len(data)} sensor records")


if __name__ == "__main__":
    main()
