"""Fit the recurrent runout and inertial speed readouts on the same sensor histories."""

import argparse
from pathlib import Path

import torch
from torch.nn.functional import one_hot

from skiing.control import TRICKS
from skiing.course import course_for
from skiing.policy import Policy, load_policy
from skiing.runout import INERTIAL
from skiing.sim.batch import Batch
from skiing.training.finish import Demonstrations
from skiing.training.runout import explore_walls


def regress(x: torch.Tensor, y: torch.Tensor, ridge: float = 0.001) -> torch.Tensor:
    """Fit a ridge model and fold normalization into its affine weights."""
    x, y = x.double(), y.double()
    mean = x.mean(0)
    scale = x.std(0).clamp_min(0.01)
    standardized = (x - mean) / scale
    gram = standardized.T @ standardized
    gram.diagonal().add_(len(x) * ridge)
    gains = torch.linalg.solve(gram, standardized.T @ (y - y.mean())) / scale
    return torch.cat((gains, (y.mean() - gains @ mean)[None])).float()


def examples(
    rig: Batch,
    policy: Policy,
    seed: int,
    strength: float,
    target: float,
    lessons: Demonstrations | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Observe uninterrupted glides with braking held off during collection."""
    rig.reset(seed, strength)
    ids = torch.arange(rig.num_envs, device=rig.device) % len(TRICKS)
    if rig.course.pipe:
        policy.reset(rig.rest, right=ids % 2)
        explore_walls(policy, ids // 2)
    else:
        policy.reset(rig.rest, request=one_hot(ids, len(TRICKS)).float())
    if lessons is not None:
        lessons.reset(policy)
    ctrl = policy.finish or policy.steering
    assert ctrl is not None
    retired = torch.zeros_like(ids, dtype=torch.bool)
    examples = []
    for tick in range(rig.max_episode_length):
        depth = rig.capture() if tick % 2 == 0 else None
        command = policy.step(*rig.sensors(), depth)
        if lessons is not None:
            lessons.observe(policy, retired)
        if tick % 6 == 0:
            # Only the training target uses simulator velocity. Speed changes
            # quickly as the skis flatten, before the brake can be requested.
            v = rig.sim.data.qvel[:, :2].norm(dim=1)
            valid = ~retired & (ctrl.steady > 0.60) & ((v - target).abs() < 2.35)
            examples.append(torch.cat((ctrl.impulse, v[:, None], valid[:, None]), 1))
            retired |= ctrl.gliding & (v < target - 2.35)
        rig.move(command, retired)
        retired |= rig.ended(rig.gap())
        if tick % 32 == 31 and retired.all():
            break
    if lessons is not None:
        lessons.end()
    rows = torch.cat(examples)
    rows = rows[rows[:, -1].bool() & rows.isfinite().all(1)]
    if len(rows) <= INERTIAL:
        raise RuntimeError("No steady glides near the requested brake speed")
    print("Glide samples", strength, len(rows), flush=True)
    return rows[:, :-2], rows[:, -2]


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--speed",
        type=float,
        help="Target speed in m/s. Omit to recalibrate around the selected brake speed.",
    )
    parser.add_argument("--envs", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=94701)
    parser.add_argument("--strength", type=float, default=0.6)
    parser.add_argument("--halfpipe", action="store_true", help="Fit an oblique exit")
    args = parser.parse_args()
    if args.envs < 8 or args.envs % len(TRICKS):
        parser.error("Use complete sets of eight aerials")
    if not 0 < args.strength <= 1 or (
        args.speed is not None and not 3 < args.speed < 15
    ):
        parser.error("Expected a disturbance in (0, 1] and a speed in (3, 15) m/s")
    torch.set_num_threads(1)
    dev = "cuda:0"
    actor = load_policy(args.input, args.envs, dev)
    if actor.runout is None or not {"glide", "joints"} & actor.runout.keys():
        parser.error("Train the flat glide before fitting its speed readout")
    if args.halfpipe and actor.wall_weights is None:
        parser.error("Fit the wall transitions and exit turns first")
    robot = actor.body.name
    rig = Batch(
        robot,
        course_for(robot, "halfpipe" if args.halfpipe else "big-air", complete=True),
        args.envs,
        dev,
        ls_iterations=160,
    )
    route = actor.wall_weights if args.halfpipe else actor.runout
    assert route is not None
    lessons = None if "joints" in route else Demonstrations(route, args.halfpipe)
    if args.speed is None:
        if "velocity" not in route or "threshold" not in route:
            parser.error("Set --speed for the first inertial calibration")
        args.speed = float(route["threshold"])
    if args.halfpipe:
        route.setdefault("brake", actor.runout["brake"])
    route["velocity"] = rig.rest.new_zeros(INERTIAL + 1)
    route["threshold"] = rig.rest.new_tensor(-1.0)
    inputs, targets = [], []
    for i, factor in enumerate((0.05, 0.6, 1.0, 1.5, 2.0)):
        x, y = examples(
            rig, actor, args.seed + i, args.strength * factor, args.speed, lessons
        )
        inputs.append(x)
        targets.append(y)
        # Let the student drive the last calibration launches. The speed
        # readout then sees the same joint responses as the brake optimizer.
        if i == 2 and lessons is not None:
            route.update({k: v.to(dev) for k, v in lessons.fit().items()})
            actor.attach_runout()
            lessons = None
    gains = regress(torch.cat(inputs), torch.cat(targets))
    x, y = examples(rig, actor, args.seed + 5, args.strength, args.speed)
    error = (x @ gains[:-1] + gains[-1] - y).abs()
    print(
        "Held-out absolute error (m/s), mean and p95",
        float(error.mean()),
        float(torch.quantile(error, 0.95)),
        flush=True,
    )
    weights = torch.load(args.input, weights_only=True, map_location="cpu")
    route.update(velocity=gains, threshold=gains.new_tensor(args.speed))
    weights["wall" if args.halfpipe else "runout"] = {
        k: v.cpu() for k, v in route.items()
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(weights, args.output)


if __name__ == "__main__":
    main()
