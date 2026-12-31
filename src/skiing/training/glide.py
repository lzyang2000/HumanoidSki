"""Fit the balance response and the decision to brake after carving."""

import argparse
import math
import time
from pathlib import Path

import torch

from skiing.control import TRICKS
from skiing.course import course_for
from skiing.policy import Policy, load_policy
from skiing.runout import GLIDE, Steering
from skiing.sim.batch import Batch
from skiing.training.runout import Glide, approaches, entry
from skiing.training.search import Search


def simulate(
    rig: Batch,
    policy: Policy,
    objective: Glide,
    states: dict[str, torch.Tensor],
    indices: torch.Tensor,
    gains: torch.Tensor,
    ticks: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Restore a batch at edge release and let each candidate control the glide."""
    entry(rig, policy, states, indices)
    n = rig.num_envs
    ctrl = Steering(policy.actor.base, n, policy.body.hip_pitch)
    ctrl.steady.fill_(0.24)
    ctrl.gliding.fill_(True)
    active = ctrl.gliding.clone()
    history = rig.rest.new_empty(ticks, n, 7)
    total = torch.zeros_like(ctrl.drag)
    mass = torch.zeros_like(total)
    for tick in range(ticks):
        q, _, gyro, accel = policy.body.read(*rig.sensors())
        # The mean longitudinal accelerometer signal depends on both the
        # platform and the glide posture. Fit its crossing from training runs.
        ctrl.brake(q, gyro, accel, active)
        use = ctrl.steady > 0.69
        total = torch.where(use, torch.lerp(total, -accel[:, 0], 0.035), 0.0)
        mass = torch.where(use, torch.lerp(mass, torch.ones_like(mass), 0.035), 0.0)
        cmd = ctrl.glide(gains, q, gyro, accel, active)
        cmd = policy.body.joints(cmd.clamp(*policy.actor.limits.T))
        if policy.bounds is not None:
            cmd = cmd.clamp(*policy.bounds.T)
        rig.move(cmd, ~active)
        frame = objective.frame()
        active &= ~rig.ended(frame[:, 3])
        edge, tilt, omega, speed = frame[:, [9, 10, 15, 16]].unbind(1)
        clean = (frame[:, 4] > 0.0) & (frame[:, 5] == 0) & (frame[:, 6] < 1)
        history[tick] = torch.stack(
            (edge, tilt, omega, speed, total / mass.clamp_min(0.01), mass, clean), 1
        )
    edge, tilt, omega, speed, signal, mass, clean = history.unbind(2)
    tail = slice(-ticks // 3, None)
    # Once both skis settle the policy may start braking within 15 ticks.
    # Suppress roll and angular velocity over the entire entry window.
    pivot = slice(13, 42)
    loss = (
        60 * (~active)
        + 20 * (clean.amin(0) < 1)
        + 18 * edge.mean(0)
        + 6 * tilt.mean(0)
        + omega.mean(0)
        + 65 * edge[tail].mean(0)
        + 10 * tilt[tail].mean(0)
        + 6 * omega[tail].mean(0)
        + 3 * omega[tail].amax(0)
        + 80 * edge[pivot].mean(0)
        + 24 * edge[pivot].amax(0)
        + 16 * tilt[pivot].mean(0)
        + 9 * omega[pivot].mean(0)
        + 3 * omega[pivot].amax(0)
    )
    return (
        loss.nan_to_num(100),
        edge[tail].mean(0).rad2deg(),
        torch.stack((speed, signal, mass), 2),
    )


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--envs", type=int, default=4096)
    parser.add_argument("--groups", type=int, default=256)
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--strength", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=94501)
    parser.add_argument("--speed", type=float, required=True)
    parser.add_argument("--sigma", type=float, default=0.18)
    args = parser.parse_args()
    if (
        args.groups < 16
        or args.groups % 2
        or args.envs <= 0
        or args.envs % (len(TRICKS) * args.groups)
        or not 0 <= args.strength <= 2
        or not 2 < args.speed < 18
        or args.steps < 1
        or args.sigma <= 0
    ):
        parser.error("Use whole blocks of eight approaches and a positive schedule")
    print(args, flush=True)
    torch.set_num_threads(1)
    dev = "cuda:0"
    n = args.envs
    policy = load_policy(args.input, n, dev)
    if policy.runout is None or "brake" not in policy.runout:
        parser.error("Attach the jump-ski brake calibration first")
    robot = policy.body.name
    rig = Batch(
        robot, course_for(robot, "big-air", complete=True), n, dev, ls_iterations=160
    )
    objective = Glide(rig)
    nominal = approaches(rig, policy, None, args.seed, 0, gliding=True)
    noisy = (
        approaches(rig, policy, None, args.seed + 1, args.strength, gliding=True)
        if args.strength
        else nominal
    )
    weights = torch.load(args.input, weights_only=True, map_location="cpu")
    search = Search(1, args.groups, GLIDE, args.seed, dev, 10)
    base = policy.runout.get("glide", rig.rest.new_zeros(GLIDE))
    scale = base.new_tensor([1.0, 0.15, 0.12, 0.35] * 4)
    repeat = n // args.groups
    start = time.monotonic()
    for step in range(args.steps):
        rig.strength = 0 if step % 3 == 0 else args.strength
        sigma = args.sigma * (
            0.025 + 0.975 * math.cos(0.5 * math.pi * step / args.steps) ** 2
        )
        change = search.propose(sigma)[0]
        gains = base + scale * change
        idx = torch.arange(repeat, device=dev) % len(TRICKS)
        idx += torch.randint(n // len(TRICKS), (repeat,), device=dev) * len(TRICKS)
        loss, bank, _ = simulate(
            rig,
            policy,
            objective,
            noisy if rig.strength else nominal,
            idx.repeat(args.groups),
            gains.repeat_interleave(repeat, 0),
            112,
        )
        cost = loss.view(args.groups, repeat).mean(1) + 0.012 * change.square().sum(1)
        best = cost.argmin()
        print(
            step + 1,
            "glide",
            round(time.monotonic() - start, 1),
            rig.strength,
            "cost",
            round(float(cost[best]), 5),
            "edge",
            round(float(bank.view(args.groups, repeat)[best].mean()), 5),
            flush=True,
        )
        search.update(cost[None], sigma)
        search.mean[0].lerp_(change[best], 0.48)
    args.output.mkdir(parents=True, exist_ok=True)
    rig.strength = 0
    gains = base + scale * search.mean[0]
    loss, edge, history = simulate(
        rig, policy, objective, nominal, torch.arange(n, device=dev), gains, 250
    )
    speed, signal, mass = history.unbind(2)
    index = ((speed - args.speed).abs() + 100 * (mass < 0.8)).argmin(0)
    worlds = torch.arange(n, device=dev)
    valid = (loss < 20) & (mass[index, worlds] >= 0.8)
    if not valid.any():
        raise RuntimeError("No balanced glides during brake calibration")
    threshold = signal[index, worlds][valid].median()
    print(
        "Calibration",
        int(valid.sum()),
        "edge",
        float(edge[valid].mean()),
        "threshold",
        float(threshold),
        "approach",
        speed[0, :8].tolist(),
        "end",
        speed[-1, :8].tolist(),
        flush=True,
    )
    weights["runout"].update(glide=gains.cpu(), threshold=threshold.cpu())
    torch.save(weights, args.output / "model.pt")


if __name__ == "__main__":
    main()
