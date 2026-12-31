"""Learn to set the first edge during landing recovery and carve into the flat."""

import argparse
import math
import time
from pathlib import Path

import torch
from mjlab.utils.lab_api.math import matrix_from_quat

from skiing.control import TRICKS
from skiing.course import course_for, runout
from skiing.policy import load_policy
from skiing.runout import ARC, STEER, Steering
from skiing.sim.batch import Batch
from skiing.sim.model import POLE_COM
from skiing.skis import HALF_LENGTH, HALF_SHOULDER
from skiing.training.runout import Glide, approaches, entry, paired_starts
from skiing.training.search import Search, paired_cost


def segment_distance(
    offset: torch.Tensor,
    first: torch.Tensor,
    second: torch.Tensor,
    length: float,
) -> torch.Tensor:
    """Distance between a ski and a second segment, given their unit axes.

    Offset runs from the second segment's start to the ski binding. Clamp the
    ski projection, then reproject it if the other segment ends first.
    """
    along = (offset * first).sum(-1)
    across = (offset * second).sum(-1)
    cosine = (first * second).sum(-1)
    denom = (1 - cosine.square()).clamp_min(1e-6)
    s = ((cosine * across - along) / denom).clamp(-HALF_LENGTH, HALF_LENGTH)
    t = (across + s * cosine).clamp(0, length)
    s = (cosine * t - along).clamp(-HALF_LENGTH, HALF_LENGTH)
    return (offset + first * s[..., None] - second * t[..., None]).norm(dim=-1)


def clearance_cost(
    bindings: torch.Tensor,
    axes: torch.Tensor,
    tips: torch.Tensor,
    shafts: torch.Tensor,
    length: float,
) -> torch.Tensor:
    """Leave a turning margin for the ski shoulders and both pole baskets."""
    left, right = axes.unbind(1)
    offset = bindings[:, 0] - bindings[:, 1] + HALF_LENGTH * right
    skis = segment_distance(offset, left, right, 2 * HALF_LENGTH)
    poles = segment_distance(
        bindings[:, :, None] - tips[:, None],
        axes[:, :, None],
        shafts[:, None],
        length,
    ).amin((1, 2))
    return (
        36 * (2 * HALF_SHOULDER + 0.045 - skis).relu()
        + 34 * (HALF_SHOULDER + 0.065 - poles).relu()
    )


def engagement_cost(
    bank: torch.Tensor, load: torch.Tensor, switches: torch.Tensor
) -> torch.Tensor:
    """Require both skis to set an edge early and sustain it through each arc."""
    # Bank is the mean signed sine of the two edge angles. Score loaded
    # samples so a leg lifting over the transition cannot count as a turn.
    bank = bank * (load / 0.48).clamp(0, 1)
    loss = 18 * (0.20 - bank[:28].unfold(0, 6, 1).mean(2).amax(0)).relu()
    for turn, sign in enumerate((1, -1)):
        directed = torch.where(switches == turn, sign * bank, 0.0)
        sustained = directed.unfold(0, 16, 2).mean(2).amax(0)
        loss += 24 * (0.31 - sustained).relu()
    return loss


def score(
    trace: torch.Tensor,
    turns: torch.Tensor,
    retired: torch.Tensor,
    reach: torch.Tensor,
    *,
    release: bool = False,
    wide: bool = False,
    extend: bool = False,
    across: bool = False,
    exit_speed: float | None = None,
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
    peak = heading.amax(0)
    low = heading.amin(0)
    # Reward consecutive changes in measured travel direction, beginning
    # with the longer outside edge. The training target has no path or clock.
    reverse = (heading.cummax(0).values - heading).amax(0)
    linked = heading - (heading - heading.cummax(0).values).cummin(0).values
    third = (linked - peak).amax(0)
    clean = (room.amin(0) > 0) & (rate.amax(0) < 1) & (hit.amax(0) == 0) & ~retired
    shortfall = (0.58 - peak).relu() + (1.03 - reverse).relu() + (0.42 - third).relu()
    drift = heading[-10:].abs().mean(0)
    finish = turns[-1] >= 3
    skill = turns[-1].float() + 2 * finish
    end = min(1.0, max(0.0, (len(trace) - 192) / 90))
    loss = (
        13 * retired
        + 12 * (gap <= 0).float().mean(0)
        + 8 * (speed < 5).float().mean(0)
        + 5 * (~clean)
        + 55 * (0.021 - room.amin(0)).relu().clamp_max(0.15)
        + 340 * hit.amax(0).clamp_max(0.04)
        + 9 * (rate.amax(0) - 0.85).relu()
        + 25 * (0.06 - gap.amin(0)).relu()
        + 2.4 * (0.70 - upright).relu().mean(0)
        + 0.8 * (load.amax(0) - 2.5).relu()
        + 5.5 * (support < 0.04).float().mean(0)
        + 12 * (0.078 - reach.amin(0)).relu()
        + 3 * spread.mean(0)
        + 2 * spread.amax(0)
        + 3 * (slip - 0.22).relu().mean(0)
        + 0.24 * omega.mean(0)
        + 2 * (bank.amax(0) - 0.66).relu()
        + 4 * (heading.abs().amax(0) - 0.82).relu()
    )
    if release:
        # The flat has no preferred downhill direction. When releasing on
        # an edge, let the turn finish without forcing another reversal.
        if across:
            drift = (heading[-10:] - heading[-30]).abs().mean(0)
            drift += (heading[-10:].abs().mean(0) - 0.84).relu()
        loss += (
            (0 if across else 9 * (0.39 - (peak - heading[0])).relu())
            + 4 * drift
            + 3 * edge.mean(0)
            + 2 * bank.mean(0)
            + 14 * edge[-30:].mean(0)
            + 6 * bank[-30:].mean(0)
            + 0.8 * omega.mean(0)
            + 3 * omega[-30:].mean(0)
            + 6 * (0.32 - support[-30:].mean(0)).relu()
            + 0.6 * (v[-1] - 10).abs()
        )
    else:
        loss += (
            7.5 * shortfall
            - 0.55 * skill
            + 1.6 * (edge.amax(0) - 0.77).abs()
            + end * (2 * drift + 4 * edge[-15:].mean(0) + 0.8 * omega[-15:].mean(0))
            + 0.55 * (v[-1] - 9).relu()
        )
        if wide:
            # A single long skid in the second direction can cover the same
            # angular range as a pair of arcs. Score each side independently.
            loss += (
                16 * (0.47 - peak).relu()
                + 10 * (low + 0.42).relu()
                + 7 * (1.04 - reverse).relu()
                + 8 * slip.mean(0)
                + 9 * (slip.amax(0) - 0.32).relu()
                + 5 * (spread.amax(0) - 0.18).relu()
                + 1.6 * (3 - turns[-1])
            )
    stats = torch.stack(
        (
            clean.float(),
            peak,
            low,
            third,
            edge.amax(0),
            v[-1],
            heading[-1],
            turns[-1].float(),
            slip.mean(0),
        ),
        1,
    )
    if exit_speed is not None:
        # Score the speed while releasing the edge. Coasting longer after
        # the turns cannot improve this objective.
        idx = (turns >= (2 if across else 3)).float().argmax(0)
        idx = (idx + (74 if across else 30) if release else idx).clamp_max(
            len(trace) - 1
        )
        measured = v.gather(0, idx[None])[0]
        if across:
            loss += (
                8 * (measured - exit_speed).abs()
                + 18 * edge[52:74].mean(0)
                + 6 * bank[52:74].mean(0)
                + 2 * omega[52:74].mean(0)
            )
        else:
            loss += torch.where(finish, 2.8 * (measured - exit_speed).abs(), 11.0)
        if extend:
            # Keep the exit speed and attitude repeatable across all landings.
            # The exit remains under feedback control as the skis run flat.
            def at_exit(value: torch.Tensor) -> torch.Tensor:
                return value.gather(0, idx[None])[0]

            loss += torch.where(
                finish,
                8 * (measured - exit_speed).abs()
                + 4 * (at_exit(edge) - 0.36).abs()
                + 2 * (at_exit(heading) + 0.15).abs()
                + at_exit(omega),
                9.0,
            )
        elif not release:
            loss += 4 * (0.18 - edge[:24].amax(0)).relu()
    return loss.nan_to_num(90), stats


@torch.inference_mode()
def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--envs", type=int, default=4096)
    p.add_argument("--groups", type=int, default=512)
    p.add_argument("--steps", type=int, default=124)
    p.add_argument(
        "--stop-after", type=int, help="Stop early without changing the schedule"
    )
    p.add_argument("--elites", type=int, default=16)
    p.add_argument("--sigma", type=float, default=0.165)
    p.add_argument("--strength", type=float, default=0.0)
    p.add_argument("--paired", action="store_true")
    p.add_argument("--seed", type=int, default=93319)
    p.add_argument("--retain", type=float, default=0.36)
    p.add_argument("--refine", action="store_true")
    p.add_argument(
        "--halfpipe", action="store_true", help="Learn to release after the wall exit"
    )
    p.add_argument(
        "--onset", type=float, help="Filtered IMU load at turn entry in m/s²"
    )
    p.add_argument(
        "--exit-speed", type=float, help="Desired speed at edge release in m/s"
    )
    p.add_argument(
        "--clearance", action="store_true", help="Reward extra space between equipment"
    )
    p.add_argument(
        "--wide", action="store_true", help="Reward two wide, low-slip turns"
    )
    p.add_argument(
        "--engage", action="store_true", help="Reward early and sustained edge pressure"
    )
    p.add_argument(
        "--start-from", type=Path, help="Initialize steering gains from another skier"
    )
    p.add_argument(
        "--ski-heading",
        action="store_true",
        help="Learn the edge change angles in the measured boot frame",
    )
    p.add_argument(
        "--release",
        action="store_true",
        help="Learn to flatten both skis on the last arc",
    )
    p.add_argument(
        "--extend",
        action="store_true",
        help="Learn another pair of turns from the previous edge change",
    )
    p.add_argument(
        "--compact",
        action="store_true",
        help="Initialize the next pair with shorter turns at lower speed",
    )
    p.add_argument(
        "--across",
        action="store_true",
        help="Finish the last turn across the flat instead of recentering",
    )
    args = p.parse_args(argv)
    last_step = args.steps if args.stop_after is None else args.stop_after
    if args.start_from and args.release:
        p.error("Transfer steering gains at the start of turn training")
    if args.across and not args.release:
        p.error("--across applies only during edge release")
    if args.halfpipe and not (args.release and args.across):
        p.error("Use --release --across for the halfpipe exit")
    if args.engage and args.release:
        p.error("Train edge engagement before release")
    if args.extend and (args.release or args.onset is not None or args.refine):
        p.error("Extend an existing turn sequence before training the edge release")
    if args.compact and not (args.extend and args.ski_heading):
        p.error("Use --compact when extending turns with --ski-heading")
    if args.onset is not None and (args.release or not 9.81 < args.onset < 25):
        p.error("Set a turn entry load between 9.81 and 25 during steering training")
    if args.exit_speed is not None and not 5 < args.exit_speed < 18:
        p.error("Choose an exit speed between 5 and 18 m/s")
    if (
        args.groups < 8
        or args.groups % 2
        or args.envs <= 0
        or args.envs % args.groups
        or args.envs % len(TRICKS)
    ):
        p.error("Use evenly sized batches of candidates and aerials")
    if (
        not 0 < args.elites <= args.groups - 2
        or not 1 <= last_step <= args.steps
        or args.sigma <= 0
        or not 0 <= args.retain <= 1
        or not 0 <= args.strength <= 1
    ):
        p.error("Expected valid elite count, disturbance level and number of steps")
    torch.set_num_threads(1)
    print(args, flush=True)
    dev = "cuda:0"
    n = args.envs
    repeat = n // args.groups
    if args.paired and (repeat % 8 or not args.strength):
        p.error("--paired requires eight trials per block and a positive strength")
    actor = load_policy(args.input, n, dev)
    robot = actor.body.name
    hill = (
        course_for(robot, "halfpipe")
        if args.halfpipe
        else runout(course_for(robot, "big-air"))
    )
    rig = Batch(robot, hill, n, dev, ls_iterations=160)
    obj = Glide(rig)
    weights = torch.load(args.input, weights_only=True, map_location="cpu")
    base = rig.rest.new_zeros(ARC + 3 if args.ski_heading and not args.release else ARC)
    base[:6] = base.new_tensor([0.64, -0.52, 0.095, -0.33, 0.34, 0.4])
    base[STEER : STEER + 5] = base.new_tensor([0.3, 0.24, 0.06, 0.22, 0.19])
    if actor.runout is None:
        p.error("Use a model trained on landing recovery")
    route = actor.wall_weights if args.halfpipe else actor.runout
    if route is None:
        p.error("Train the halfpipe transitions before learning to release")
    turn = 0
    if args.release or args.extend:
        if "steer" not in route:
            p.error("Learn the first turns before continuing the runout")
        earlier = torch.atleast_2d(route["steer"])
        if args.extend and earlier.size(1) != ARC + 3:
            p.error("Train with --ski-heading before adding more turns")
        turn = 2 * len(earlier) + int(args.release and not args.across)
        if args.across:
            actor.runout["across"] = base.new_tensor(True, dtype=torch.bool)
            weights["runout"]["across"] = actor.runout["across"].cpu()
        if args.extend:
            base = earlier[-1].clone()
    if args.onset is not None:
        actor.runout["onset"] = base.new_tensor(args.onset)
        weights["runout"]["onset"] = actor.runout["onset"].cpu()
    key = "release" if args.release else "steer"
    if args.start_from:
        other = torch.load(args.start_from, weights_only=True, map_location="cpu")
        initial = torch.atleast_2d(other["runout"]["steer"])[-1]
        if args.refine:
            base = initial.to(dev)
        else:
            base[:ARC] = initial[:ARC]
    elif args.refine:
        base = route.get(key, actor.runout[key])
    elif args.release:
        base.zero_()
        # Initialize negative feedback from measured roll rate. Learn the
        # remaining responses on states reached during each actual exit.
        gains = base[:STEER].view(8, 6)
        gains[4, 1], gains[7, 0], gains[1, 0] = 0.6, -0.87, 0.29
        base[STEER : STEER + 5] = base.new_tensor([0.48, 0.21, 0.0, 0.1, 0.21])
    if args.compact:
        # Start the search near ±10 degrees of measured boot heading. The
        # optimizer still learns all three switch angles with the gains.
        base[ARC:] = base.new_tensor([-1.5, 1.5, 0.5])
    if not args.extend:
        route[key] = base
    if args.paired:
        disturbed, offsets = paired_starts(
            rig, actor, args.seed + 5, args.strength, repeat, turn=turn
        )
        nominal = disturbed
    else:
        nominal = approaches(rig, actor, None, args.seed + 5, 0.0, turn=turn)
        disturbed = (
            approaches(rig, actor, None, args.seed + 6, args.strength, turn=turn)
            if args.strength
            else nominal
        )
    gain = torch.ones_like(base)
    gain[:STEER].view(8, 6)[:2] *= 1.65
    if args.extend:
        gain[ARC:] *= 2.5
    search = Search(1, args.groups, base.numel(), args.seed, dev, args.elites)
    ticks = 190 if args.release else 290 if args.extend else 356
    trace = base.new_empty(ticks, n, obj.frame().size(1))
    reach = base.new_empty(ticks, n)
    proximity = base.new_empty(ticks, n)
    switches = torch.zeros(ticks, n, dtype=torch.long, device=dev)
    args.output.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    for step in range(last_step):
        sigma = args.sigma * (
            0.054 + 0.946 * math.cos(0.5 * math.pi * step / args.steps) ** 2
        )
        change = search.propose(sigma)[0]
        table = base + gain * change
        rows = table.repeat_interleave(repeat, 0)
        amp = args.strength if args.paired or step % 4 else 0.0
        rig.strength = amp
        # Compare each candidate on the same approaches. Include all eight
        # landings together when there are at least eight trials per candidate.
        ids = torch.arange(repeat, device=dev)
        select = (ids + (step if args.paired else step * repeat)) % len(TRICKS)
        select += torch.randint(n // len(TRICKS), (repeat,), device=dev) * len(TRICKS)
        if args.paired:
            select += offsets
        indices = select.repeat(args.groups)
        states = disturbed if amp else nominal
        last = entry(rig, actor, states, indices)
        side = 2.0 * (indices % 2) - 1.0 if args.halfpipe else None
        retired = torch.zeros(n, dtype=torch.bool, device=dev)
        ctrl = Steering(actor.actor.base, n, actor.body.hip_pitch)
        if "bank" in states:
            ctrl.rotation = states["bank"][indices]
        if turn:
            if args.release:
                ctrl.turn.fill_(1 if args.across else 2)
            ctrl.effort, ctrl.tail, ctrl.direction = states["swing"][indices].unbind(1)
        horizon = (
            ticks if args.refine else min(ticks, round(72 + ticks * step / args.steps))
        )
        for tick in range(horizon):
            raw = ctrl.act(
                earlier[-1:] if args.release else rows,
                last,
                *actor.body.read(*rig.sensors()),
                release=rows if args.release else None,
                across=args.across,
                side=side,
            )
            last = raw.clamp(*actor.actor.limits.T)
            cmd = actor.body.joints(last)
            if actor.bounds is not None:
                cmd = cmd.clamp(*actor.bounds.T)
            rig.move(cmd, retired)
            frame = obj.frame(signed_edge=args.engage)
            data = rig.sim.data
            shafts = matrix_from_quat(data.xquat[:, rig.pole_ids])[..., 2]
            tips = data.xipos[:, rig.pole_ids] + (POLE_COM - hill.pole_length) * shafts
            if "onset" in actor.runout and not args.release:
                surface, _ = rig.gap.profile(tips[:, :, 0])
                reach[tick] = (tips[:, :, 2] - surface).amin(1)
            else:
                reach[tick] = (tips[:, :, 2] - hill.pieces[-1][1]).amin(1)
            if args.clearance:
                proximity[tick] = clearance_cost(
                    data.xipos[:, rig.ski_ids],
                    matrix_from_quat(data.xquat[:, rig.ski_ids])[..., 0],
                    tips,
                    shafts,
                    hill.pole_length,
                )
            if tick:
                frame = torch.where(retired[:, None], trace[tick - 1], frame)
            trace[tick] = frame
            switches[tick] = ctrl.turn
            retired |= rig.ended(frame[:, 3]) | (frame[:, 11] < 0.28)
        if args.engage:
            entry_loss = engagement_cost(
                trace[:horizon, :, 9], trace[:horizon, :, 7], switches[:horizon]
            )
            trace[:horizon, :, 9].abs_()
        loss, stats = score(
            trace[:horizon],
            switches[:horizon],
            retired,
            reach[:horizon],
            release=args.release,
            wide=args.wide,
            extend=args.extend,
            across=args.across,
            exit_speed=args.exit_speed,
        )
        if args.engage:
            loss += entry_loss
        if args.clearance:
            margin = proximity[:horizon].nan_to_num(10)
            loss += margin.amax(0) + 2 * margin.mean(0)
        trials = loss.view(args.groups, repeat)
        costs = paired_cost(trials) if args.paired else trials.mean(1)
        costs += 0.03 * change.square().sum(1)
        best = costs.argmin()
        details = stats.view(args.groups, repeat, -1).mean(1)[best].cpu().tolist()
        print(
            step + 1,
            "arc",
            round(time.monotonic() - start, 1),
            round(float(costs[0]), 3),
            round(float(costs[best]), 3),
            *(round(x, 3) for x in details),
            flush=True,
        )
        if (step + 1) % 8 == 0 or step + 1 == last_step:
            snapshots = {"model": table[best]}
            if args.paired:
                snapshots["mean"] = table[0]
            for tag, params in snapshots.items():
                if args.extend:
                    params = torch.cat((earlier, params[None]), dim=0)
                weights["wall" if args.halfpipe else "runout"][key] = params.cpu()
                torch.save(weights, args.output / f"{tag}-{step + 1}.pt")
        search.update(costs[None], sigma)
        search.mean[0].lerp_(change[best], args.retain)


if __name__ == "__main__":
    main()
