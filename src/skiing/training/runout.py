"""Train post-landing transitions using the actual sensor and ski states."""

import argparse
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from mjlab.utils.lab_api.math import matrix_from_quat

from skiing.control import AERIAL, TRICKS
from skiing.course import course_for, runout
from skiing.policy import Policy, load_policy
from skiing.runout import compressed, recover, tilt_frame
from skiing.sim.batch import Batch
from skiing.training.objective import Objective
from skiing.training.search import Search, paired_cost


def detector(rig: Batch, policy: Policy, seed: int, distance: float) -> torch.Tensor:
    """Label the return of ski support, only during training, for each maneuver."""
    n = len(TRICKS)
    ids = torch.arange(rig.num_envs, device=rig.device) % n
    k = policy.actor.width + 1
    gram = torch.zeros((n, k, k), device=rig.device, dtype=torch.float64)
    cross = gram.new_zeros((n, k, 1))
    for epoch, noise in enumerate((0.0, 0.32, 0.8)):
        rig.reset(seed + epoch, noise, position=1.4 if epoch else 0.0)
        policy.reset(rig.rest, request=F.one_hot(ids, n).float())
        supported = torch.zeros_like(ids, dtype=torch.bool)
        retired = torch.zeros_like(supported)
        for tick in range(210):
            x = rig.sim.data.qpos[:, 0]
            supported |= (x > 6) & (rig.loads.sum(1) > 15)
            depth = rig.capture() if tick % 2 == 0 else None
            active = (policy.ctrl.mode == AERIAL + ids) & ~retired
            signal = F.pad(policy.ctrl.memory[0], (0, 1), value=1.0)
            expected = ((x - distance) * 0.4).clamp(-1, 1)
            expected = torch.where(supported, expected, -1.0)
            y = expected.double().view(-1, n, 1).transpose(0, 1)
            design = (signal.double() * active[:, None]).view(-1, n, k).transpose(0, 1)
            gram.baddbmm_(design.mT, design)
            cross.baddbmm_(design.mT, y)
            command = policy.step(*rig.sensors(), depth)
            rig.move(command, retired)
            retired |= rig.ended(rig.gap())
    if (gram[:, -1, -1] == 0).any():
        raise RuntimeError("Every aerial must be triggered during calibration")
    gram.diagonal(dim1=1, dim2=2)[:, :-1].add_(gram[:, -1, -1, None] * 2e-6)
    return torch.linalg.solve(gram, cross).squeeze(2).float()


def explore_walls(policy: Policy, variants: torch.Tensor) -> None:
    """Stratify training trials over all four combinations at the two gates."""
    wall = policy.wall
    if wall is None or "choice" not in wall.weights:
        return
    ids = torch.stack((variants % 2, (variants // 2) % 2), dim=1)
    wall.draw = 2.0 * F.one_hot(ids, 2).float()


def approaches(
    rig: Batch,
    policy: Policy,
    readout: torch.Tensor | None,
    seed: int,
    strength: float,
    *,
    turn: int = 0,
    gliding: bool = False,
    braking: bool = False,
) -> dict[str, torch.Tensor]:
    """Cache real transitions to compare many proposals from identical states."""
    n = len(TRICKS)
    ids = torch.arange(rig.num_envs, device=rig.device) % n
    rig.reset(seed, strength)
    if rig.course.pipe:
        policy.reset(rig.rest, right=ids % 2)
        explore_walls(policy, ids // 2)
    else:
        policy.reset(rig.rest, request=F.one_hot(ids, n).float())
    d = rig.sim.data
    selected = torch.zeros_like(ids, dtype=torch.bool)
    failed = torch.zeros_like(selected)
    fields = {
        "qpos": d.qpos,
        "qvel": d.qvel,
        "warm": d.qacc_warmstart,
        "material": rig.material,
        "bias": rig.bias,
    }
    batch = {name: torch.zeros_like(value) for name, value in fields.items()}
    batch["last"] = torch.zeros_like(policy.ctrl.last)
    steering = policy.steering if turn else None
    early = policy.runout is not None and "onset" in policy.runout
    entering = early and not (turn or gliding or braking) and readout is None
    if entering:
        batch["bank"] = torch.zeros_like(policy.ctrl.quat)
    if turn:
        if steering is None:
            raise ValueError("Train the initial turns before the exit")
        batch["bank"] = torch.zeros_like(steering.rotation)
        batch["swing"] = d.qpos.new_zeros((len(ids), 3))
    horizon = 218 if readout is not None else 324
    if turn:
        horizon = 675 if turn <= 3 else rig.max_episode_length
    if braking or gliding:
        horizon = rig.max_episode_length
    if braking:
        for key, field in (
            ("gyro", policy.ctrl.gyro),
            ("quat", policy.ctrl.quat),
            ("memory", policy.ctrl.memory[0]),
            ("code", policy.code),
            ("depth", policy.current),
        ):
            batch[key] = torch.zeros_like(field)
    for tick in range(horizon):
        depth = rig.capture() if tick % 2 == 0 else None
        last = policy.ctrl.last
        if entering:
            fields["bank"] = tilt_frame(policy.start, policy.ctrl.quat)
        if braking and tick % 2 == 0:
            fields.update(
                gyro=policy.ctrl.gyro.clone(),
                quat=policy.ctrl.quat,
                memory=policy.ctrl.memory[0],
                code=policy.code,
                depth=policy.current,
            )
        if steering is not None:
            fields["bank"] = steering.rotation
            fields["swing"] = torch.stack(
                (steering.effort, steering.tail, steering.direction), 1
            )
        if tick % 2 == 0 and readout is not None:
            event = compressed(policy.ctrl.memory[0], readout[ids])
            take = ~selected & ~failed & (policy.ctrl.mode == AERIAL + ids) & event
        action = policy.step(*rig.sensors(), depth)
        if gliding:
            assert policy.steering is not None
            take = ~selected & ~failed & policy.steering.gliding
        elif braking:
            take = ~selected & ~failed & (policy.brake_tick == tick)
        elif steering is not None:
            take = ~selected & ~failed & (steering.turn == turn)
        elif readout is None:
            take = ~selected & ~failed & (policy.carve_tick == tick)
        if (readout is None and not braking) or tick % 2 == 0:
            for key, value in fields.items():
                batch[key] = torch.where(take[:, None], value, batch[key])
            batch["last"] = torch.where(take[:, None], last, batch["last"])
            selected |= take
        rig.move(action, failed | selected)
        failed |= rig.ended(rig.gap())
        if tick % 16 == 15 and (failed | selected).all():
            break
    loc = batch["qpos"][:, 0].view(-1, n)
    lo, hi = (11.0, 30.0) if readout is not None else (43.5, 78.0)
    if entering:
        lo, hi = 21.5, 43.5
    if turn:
        lo, hi = 60.0, float(rig.course.finish)
    if braking or gliding:
        lo, hi = 75.0, float(rig.course.finish)
    good = selected.view(-1, n) & (loc > lo) & (loc < hi)
    print(
        "Handoff",
        strength,
        good.sum(0).tolist(),
        "median",
        loc.median(0).values.tolist(),
        flush=True,
    )
    idx = valid_starts(good)
    return {name: value[idx] for name, value in batch.items()}


def valid_starts(good: torch.Tensor) -> torch.Tensor:
    """Balance the training examples per trick without crossing trick columns."""
    if not good.any(0).all():
        raise RuntimeError("Missing a post-landing training state")
    index = torch.arange(good.numel(), device=good.device).view_as(good)
    # Redistribute rejected trials across every surviving example of the
    # same trick. Repeating the first survivor can dominate noisy batches.
    available = torch.where(good, index, good.numel()).sort(dim=0).values
    order = ((~good).long().cumsum(0) - 1) % good.sum(0)
    fallback = available.gather(0, order)
    return torch.where(good, index, fallback).flatten()


def paired_starts(
    rig: Batch,
    policy: Policy,
    seed: int,
    strength: float,
    repeat: int,
    *,
    readout: torch.Tensor | None = None,
    turn: int = 0,
    braking: bool = False,
) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    """Replay the same mix of nominal and disturbed transitions for every proposal."""
    examples = [
        approaches(
            rig,
            policy,
            readout,
            seed + level,
            level * strength,
            turn=turn,
            braking=braking,
        )
        for level in range(3)
    ]
    states = {key: torch.cat([a[key] for a in examples]) for key in examples[0]}
    levels = torch.tensor([0, 0, 1, 1, 1, 1, 2, 2], device=rig.device).repeat(
        repeat // 8
    )
    rig.pattern = levels[:, None] * strength
    rig.replicas = repeat
    rig.strength = strength
    return states, levels * rig.num_envs


def paired_pivots(
    offsets: torch.Tensor, envs: int, step: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Brake both ways from each sampled landing, with equal counts per trick."""
    half = len(offsets) // 2
    n = len(TRICKS)
    slots = torch.arange(half, device=offsets.device)
    # Rotate each block so a trick encounters different disturbance levels
    # within one proposal as well as across consecutive steps.
    shift = slots // n * max(1, n // (half // n))
    trick = (slots + step + shift) % n
    row = torch.randint(envs // n, (half,), device=offsets.device)
    index = (row * n + trick).repeat(2) + offsets
    side = torch.arange(2, device=offsets.device).repeat_interleave(half)
    return index, side


def brake_entry(
    rig: Batch,
    policy: Policy,
    batch: dict[str, torch.Tensor],
    index: torch.Tensor,
    direction: torch.Tensor,
) -> None:
    """Restore the full sensor history just before an observed pivot decision."""
    policy.reset(rig.rest, direction, coast=True)
    policy.tick = 2
    policy.ctrl.tick.fill_(2)
    policy.ctrl.last = entry(rig, policy, batch, index)
    policy.ctrl.memory = batch["memory"][index].unsqueeze(0)
    policy.ctrl.quat = batch["quat"][index]
    policy.ctrl.gyro = batch["gyro"][index]
    policy.code = batch["code"][index]
    policy.current = batch["depth"][index]


class Glide(Objective):
    def frame(self, *, signed_edge: bool = False) -> torch.Tensor:
        rig = self.rig
        d = rig.sim.data
        skis = matrix_from_quat(d.xquat[:, rig.ski_ids])
        torso = matrix_from_quat(d.xquat[:, rig.torso])
        _, g = rig.gap.profile(d.qpos[:, 0])
        norm = (1 + g.square()).sqrt()
        edge = (g[:, None] * skis[:, :, 0, 1] - skis[:, :, 2, 1]) / norm[:, None]
        bank = (g * torso[:, 0, 1] - torso[:, 2, 1]) / norm
        upright = (torso[:, 2, 2] - g * torso[:, 0, 2]) / norm
        head = torch.atan2(skis[:, :, 1, 0], skis[:, :, 0, 0])
        direction = torch.atan2(d.qvel[:, 1], d.qvel[:, 0])
        room, hit = self.limits()
        return torch.stack(
            (
                d.qpos[:, 0],
                d.qpos[:, 1],
                d.qvel[:, 0],
                rig.gap(),
                room,
                hit,
                (d.qvel[:, 6:].abs() / self.rate).amax(1),
                rig.loads.sum(1) / self.weight,
                rig.loads.min(1).values / self.weight,
                edge.mean(1) if signed_edge else edge.abs().amax(1),
                bank.abs(),
                upright,
                head.diff(dim=1).abs()[:, 0],
                (head - direction[:, None]).abs().mean(1),
                direction,
                d.qvel[:, 3:6].norm(dim=1),
                d.qvel[:, :3].norm(dim=1),
            ),
            1,
        )

    def score(
        self, trace: torch.Tensor, failed: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        (
            x,
            y,
            speed,
            gap,
            room,
            hit,
            rate,
            load,
            support,
            edge,
            bank,
            upright,
            spread,
            slip,
            heading,
            omega,
            v,
        ) = trace.unbind(2)
        stable = (gap > 0) & (upright > 0.44) & (speed > 9)
        clean = (hit.amax(0) == 0) & (room.amin(0) > 0) & (rate.amax(0) < 1) & ~failed
        tail = slice(-min(30, len(trace) // 3), None)
        loss = (
            12 * failed
            + 12 * (~stable).float().mean(0)
            + 6 * (~clean)
            + 85 * (0.021 - room.amin(0)).relu().clamp_max(0.1)
            + 420 * hit.amax(0).clamp_max(0.025)
            + 12 * (rate.amax(0) - 0.88).relu()
            + 24 * (0.04 - gap.amin(0)).relu()
            + 1.8 * (0.86 - upright).relu().mean(0)
            + 4.5 * (0.85 - upright[tail]).relu().mean(0)
            + 0.5 * (load.amax(0) - 3.5).relu()
            + 3 * (support < 0.04).float().mean(0)
            + 4 * spread.mean(0)
            + 2 * slip.mean(0)
            + 2 * edge.mean(0)
            + 1.5 * edge.amax(0)
            + 4 * edge[tail].mean(0)
            + 2 * bank[tail].mean(0)
            + 3 * heading[tail].abs().mean(0)
            + 0.6 * omega[tail].mean(0)
        )
        stats = torch.stack(
            (
                clean.float(),
                room.amin(0),
                hit.amax(0),
                edge[tail].mean(0),
                heading[tail].mean(0),
                v[-1],
            ),
            1,
        )
        return loss, stats


def entry(
    rig: Batch, policy: Policy, states: dict[str, torch.Tensor], index: torch.Tensor
) -> torch.Tensor:
    d = rig.sim.data
    d.qpos.copy_(states["qpos"][index])
    d.qvel.copy_(states["qvel"][index])
    d.qacc_warmstart.copy_(states["warm"][index])
    rig.material.copy_(states["material"][index])
    rig.bias = states["bias"][index]
    rig.snow.anchors.zero_()
    last = states["last"][index]
    command = policy.body.joints(last)
    if policy.bounds is not None:
        command = command.clamp(*policy.bounds.T)
    rig.set_target(command)
    rig.sim.forward()
    return last


@torch.inference_mode()
def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--envs", type=int, default=4096)
    p.add_argument("--groups", type=int, default=512)
    p.add_argument("--steps", type=int, default=88)
    p.add_argument(
        "--stop-after", type=int, help="Stop early without changing the schedule"
    )
    p.add_argument("--elites", type=int, default=10)
    p.add_argument("--sigma", type=float, default=0.19)
    p.add_argument("--seed", type=int, default=90116)
    p.add_argument("--strength", type=float, default=0.0)
    p.add_argument("--paired", action="store_true")
    p.add_argument("--retain", type=float, default=0.44)
    p.add_argument("--distance", type=float, default=19.6)
    args = p.parse_args()
    last_step = args.steps if args.stop_after is None else args.stop_after
    n = args.envs
    count = len(TRICKS)
    groups = args.groups
    if groups < 8 or groups % 2 or n <= 0 or n % (count * groups):
        p.error("Use equal blocks for all tricks and candidates")
    repeat = n // (groups * count)
    if args.paired and (repeat % 8 or not 0 < args.strength <= 1):
        p.error("--paired requires eight trials per block and a strength in (0, 1]")
    if (
        not 0 < args.elites <= groups - 2
        or not 0 <= args.strength <= 2
        or not 1 <= last_step <= args.steps
        or args.sigma <= 0
        or not 0 <= args.retain <= 1
    ):
        p.error("Expected valid elite count, disturbance level and number of steps")
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    print(args, flush=True)
    device = "cuda:0"
    world = load_policy(args.input, n, device)
    robot = world.body.name
    rig = Batch(
        robot, runout(course_for(robot, "big-air")), n, device, ls_iterations=160
    )
    weights = torch.load(args.input, weights_only=True, map_location="cpu")
    if "runout" in weights:
        head = weights["runout"]["landing"].to(device)
        base = weights["runout"]["recovery"].to(device)
    else:
        head = detector(rig, world, args.seed, args.distance)
        base = head.new_zeros((count, 32))
    weights["runout"] = {"landing": head.cpu(), "recovery": base.cpu()}
    torch.save(weights, args.output / "start.pt")
    if args.paired:
        training, offsets = paired_starts(
            rig, world, args.seed + 10, args.strength, repeat, readout=head
        )
        starts = training
    else:
        starts = approaches(rig, world, head, args.seed + 10, 0.0)
        training = (
            approaches(rig, world, head, args.seed + 11, args.strength)
            if args.strength
            else starts
        )
    candidates = Search(count, groups, base.shape[1], args.seed, device, args.elites)
    score = Glide(rig)
    ids = torch.arange(count, device=device).repeat_interleave(n // count)
    field_count = score.frame().size(1)
    trace = base.new_empty((137, n, field_count))
    start = time.monotonic()
    for step in range(last_step):
        noise = args.strength if args.paired or step % 4 else 0.0
        rig.strength = noise
        sigma = args.sigma * (
            0.06 + 0.94 * math.cos(0.5 * math.pi * step / args.steps) ** 2
        )
        change = candidates.propose(sigma)
        proposal = base[:, None] + change
        rows = proposal.flatten(0, 1).repeat_interleave(repeat, 0)
        idx = torch.randint(n // count, (repeat,), device=device) * count
        if args.paired:
            idx += offsets
        last = entry(
            rig, world, training if noise else starts, idx.repeat(count * groups) + ids
        )
        retired = torch.zeros(n, dtype=torch.bool, device=device)
        horizon = min(len(trace), int(66 + 120 * step / args.steps))
        for tick in range(horizon):
            q, dq, gyro, accel = world.body.read(*rig.sensors())
            last = recover(rows, world.actor.base, last, q, dq, gyro, accel)
            last = last.clamp(*world.actor.limits.T)
            command = world.body.joints(last)
            if world.bounds is not None:
                command = command.clamp(*world.bounds.T)
            rig.move(command, retired)
            frame = score.frame()
            if tick:
                frame = torch.where(retired[:, None], trace[tick - 1], frame)
            trace[tick] = frame
            retired |= rig.ended(frame[:, 3])
        loss, stats = score.score(trace[:horizon], retired)
        trials = loss.nan_to_num(90.0).clamp(0, 90).view(count, groups, repeat)
        costs = (
            torch.stack([paired_cost(t) for t in trials])
            if args.paired
            else trials.mean(2)
        )
        costs += 0.018 * change.square().sum(2)
        best = costs.argmin(1)
        ix = torch.arange(count, device=device)
        results = stats.view(count, groups, repeat, -1).mean(2)
        print(
            step + 1,
            "glide",
            round(time.monotonic() - start, 1),
            f"best {float(costs[ix, best].mean()):.3f}, current {float(costs[:, 0].mean()):.3f}",
            "clean",
            results[ix, best, 0].tolist(),
            "edge",
            results[ix, best, 3].rad2deg().round().tolist(),
            "direction",
            results[ix, best, 4].rad2deg().round().tolist(),
            flush=True,
        )
        if (step + 1) % 8 == 0 or step + 1 == last_step:
            for tag, params in (
                ("best", proposal[ix, best]),
                ("model", proposal[:, 0]),
            ):
                weights["runout"]["recovery"] = params.cpu()
                torch.save(weights, args.output / f"{tag}-{step + 1}.pt")
        candidates.update(costs, sigma)
        candidates.mean.lerp_(change[ix, best], args.retain)


if __name__ == "__main__":
    main()
