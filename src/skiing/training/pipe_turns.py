"""Learn edge changes when leaving the second wall at an oblique angle."""

import argparse
import math
import time
from pathlib import Path

import torch
from mjlab.utils.lab_api.math import matrix_from_quat

from skiing.course import course_for
from skiing.policy import Policy, load_policy
from skiing.runout import ARC, STEER, Steering, ski_heading, slope_frame
from skiing.sim.audit import Audit
from skiing.sim.batch import Batch
from skiing.sim.model import POLE_COM
from skiing.training.coach import Mapping
from skiing.training.halfpipe import DIM, native_demo
from skiing.training.rider import flights
from skiing.training.runout import Glide, entry, explore_walls
from skiing.training.search import Search
from skiing.training.steer import clearance_cost


def options() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path, help="Skier with a learned big air runout")
    p.add_argument(
        "expert",
        type=Path,
        nargs="?",
        help="Omit to refine directly on the student's four combinations",
    )
    p.add_argument("out", type=Path)
    p.add_argument(
        "--alternates",
        nargs="+",
        type=Path,
        default=(),
        help="Try these wall demonstrations if either nominal landing fails",
    )
    p.add_argument("--input", type=Path, help="Optional prior wall steering gains")
    p.add_argument(
        "--wide-stance",
        action="store_true",
        help="Start with more ski separation and learn gentler waist roll feedback",
    )
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--stop-after", type=int)
    p.add_argument("--envs", type=int, default=4096)
    p.add_argument("--groups", type=int, default=512)
    p.add_argument("--elites", type=int, default=10)
    p.add_argument(
        "--begin", type=int, required=True, help="Handoff point in the teacher"
    )
    p.add_argument("--init", type=int, default=92)
    p.add_argument("--end", type=int, default=256)
    p.add_argument("--sigma", type=float, default=0.09)
    p.add_argument("--retain", type=float, default=0.34)
    p.add_argument("--noise", type=float, default=0.01)
    p.add_argument("--goal", type=float, default=11.15, help="Exit speed in m/s")
    a = p.parse_args()
    if (
        a.groups < 4
        or a.groups % 2
        or a.envs < 8
        or a.envs % (2 * a.groups)
        or a.envs % 8
    ):
        p.error("Use balanced pairs of entries in batches divisible by eight")
    if not (1 <= a.elites <= a.groups - 2 and 16 <= a.init <= a.end):
        p.error("Check the number of elites and the training horizons")
    if a.steps < 1 or (a.stop_after is not None and not 1 <= a.stop_after <= a.steps):
        p.error("Choose a positive number of steps within the schedule")
    if not (0 <= a.noise <= 1 and 0 <= a.retain <= 1 and a.sigma > 0 and a.goal > 0):
        p.error("Expected bounded noise, retention and positive scale and speed")
    if a.alternates and not a.expert:
        p.error("Alternate demonstrations require a wall expert")
    if not a.expert and (a.envs % 32 or a.envs // a.groups < 16):
        p.error(
            "Student refinement needs four blocks of paired launches and at least 16 exits per candidate"
        )
    return a


def clean_exit(robot: str, sequence: torch.Tensor, right: bool) -> bool:
    """Reject landings that fail before the native rider can take over."""
    host, commands = native_demo(robot, sequence, right)
    audit = Audit(host)
    support = []
    for action in commands:
        support.append(host.loads.sum() / host.weight)
        host.move(action, audit.record)
        if host.data.ncon or host.data.qvel[0] < 1:
            return False
    if len(flights(torch.tensor(support))) != 2:
        return False
    vx, vy = host.data.qvel[:2]
    return bool(
        vx > 6 and (vy < -6 if right else vy > 6) and audit.results()["within_limits"]
    )


def wall_exits(
    rig: Batch, actor: Policy, args: argparse.Namespace
) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    if not args.expert:
        result = collect_exits(rig, actor, args, None)
        if result is None:
            raise ValueError(
                "Both nominal wall exits must reach the transition upright"
            )
        return result
    for path in (args.expert, *args.alternates):
        sequence = torch.load(path, map_location="cpu", weights_only=True)
        if not 0 < args.begin < len(sequence) or sequence.shape[1:] != (DIM,):
            raise ValueError(
                f"Expected a full wall demonstration through the handoff in {path}"
            )
        # Distillation also consumes the sensor packet after the last expert action.
        if not all(
            clean_exit(rig.name, sequence[: args.begin + 1], right)
            for right in (False, True)
        ):
            print("Failed native wall exit", path, flush=True)
            continue
        result = collect_exits(rig, actor, args, sequence[: args.begin].to(rig.device))
        if result is None:
            print("Failed batched wall exit", path, flush=True)
            continue
        print("Wall teacher", path, flush=True)
        torch.save(sequence, args.out / "teacher.pt")
        return result
    raise ValueError(
        "No wall demonstration reached both exits in native and batched simulation"
    )


def collect_exits(
    rig: Batch, actor: Policy, args: argparse.Namespace, sequence: torch.Tensor | None
) -> tuple[dict[str, torch.Tensor], torch.Tensor] | None:
    """Collect the stance, speed and estimated orientation on both exit lines."""
    n = rig.num_envs
    ids = torch.arange(n, device=rig.device)
    sign = 1.0 - 2 * (ids % 2)
    if sequence is not None:
        motor = Mapping(actor.body, rig.bounds, rig.device)
        rig.reset(args.seed, args.noise, paired=n if args.noise else 0)
        actor.reset(rig.rest)
        mirror = torch.where((sign < 0)[:, None], motor.symmetry[:DIM], 1.0)
        for action in sequence:
            actor.ctrl.act(*actor.body.read(*rig.sensors()), actor.code, actor.current)
            raw = actor.actor.base + (action * mirror) @ motor.matrix[:DIM]
            actor.ctrl.last = raw
            rig.move(actor.body.joints(raw).clamp(motor.low, motor.high))
    else:
        rig.reset(args.seed, args.noise, paired=n // 4)
        actor.reset(rig.rest, right=ids % 2)
        if actor.wall is None or "choice" not in actor.wall.weights:
            raise ValueError("Fit the wall tricks before refining the turns")
        explore_walls(actor, ids // (n // 4))
        for tick in range(args.begin):
            frame = rig.capture() if tick % 2 == 0 else None
            rig.move(actor.step(*rig.sensors(), frame))
    orientation = slope_frame(actor.start, actor.ctrl.quat)
    heading = ski_heading(
        actor.body.read(*rig.sensors())[0], orientation, actor.body.hip_pitch
    )
    data = rig.sim.data
    actual = matrix_from_quat(data.xquat[:, rig.ski_ids])[..., 0].mean(1)
    angle = torch.atan2(actual[:, 1], actual[:, 0])
    good = (
        (rig.gap() > 0.025)
        & (data.qvel[:, 0] > 6)
        & (data.qvel[:, 1] * sign > 6)
        & (abs(heading - angle) < 0.25)
    )
    if not good[:2].all():
        return None
    if sequence is None:
        assert actor.wall is not None
        good &= (actor.wall.phase == 5) & (actor.wall.tricks >= 0).all(1)
        print("student exits", good.view(4, -1, 2).sum(1).tolist(), flush=True)
        if not good.view(4, -1)[:, :2].all():
            raise ValueError("A nominal aerial failed to reach its second landing")
    states = {
        "qpos": data.qpos.clone(),
        "qvel": data.qvel.clone(),
        "warm": data.qacc_warmstart.clone(),
        "material": rig.material.clone(),
        "bias": rig.bias.clone(),
        "last": actor.ctrl.last.clone(),
        "bank": orientation,
        "sign": -sign,
    }
    return states, torch.where(good)[0]


def score(
    trace: torch.Tensor,
    turns: torch.Tensor,
    retired: torch.Tensor,
    proximity: torch.Tensor,
    goal: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reward a pair of opposed, sustained arcs and a controllable release."""
    (
        _,
        y,
        vx,
        gap,
        room,
        hit,
        rate,
        load,
        support,
        edge,
        bank,
        up,
        split,
        slip,
        yaw,
        omega,
        speed,
    ) = trace.unbind(-1)

    def peak(value: torch.Tensor) -> torch.Tensor:
        return value.amax(0)

    def average(value: torch.Tensor) -> torch.Tensor:
        return value.mean(0) * 0.5 + value[-18:].mean(0) * 0.5

    lost = (room.amin(0) < 0.001) | (peak(rate) > 1) | (peak(hit) > 0) | retired
    safety = (
        17 * retired
        + 9 * lost
        + 35 * peak((0.048 - gap).relu())
        + 136 * peak((0.035 - room).relu()).clamp_max(0.18)
        + 290 * peak(hit).clamp_max(0.06)
        + 6 * peak((rate - 0.87).relu())
        + peak(proximity)
        + 3 * average(proximity)
        + 4.2 * average((vx < 6).float())
        + 3.3 * average((support < 0.06).float())
        + 9 * average((0.21 - support).relu())
        + 2 * average((load - 0.99).abs())
        + 6 * average((0.68 - up).relu())
        + 5.3 * peak((0.42 - up).relu())
        + 1.15 * peak((load - 3.5).relu())
        + 6 * average(split)
        + 4 * peak(split)
        + 8 * average(slip)
        + 10 * peak((slip - 0.36).relu())
        + 0.6 * average(omega)
        + 1.4 * peak((omega - 4).relu())
        + 6 * peak((bank - 0.85).relu())
        + 8 * peak((yaw.abs() - 0.98).relu())
        + 2 * peak((y.abs() - 23).relu())
    )
    first = peak(yaw)
    reversal = yaw - yaw.cummax(0).values
    second = reversal.amin(0)
    third = peak(yaw - reversal.cummin(0).values) - first
    final = speed[-10:].mean(0)
    loss = (
        safety
        + 15 * (0.48 - first).relu()
        + 12 * (second + 1.05).relu()
        + 8 * (0.39 - third).relu()
        - 1.75 * turns[-1]
    )
    loss += 5 * (first - 0.72).relu() + 6 * (0.53 - peak(edge.abs())).relu()
    for j, sign in enumerate((1.0, -1.0)):
        drive = torch.where(turns == j, sign * edge, 0.0)
        loss += 12 * (0.31 - peak(drive.unfold(0, 16, 2).mean(2))).relu()
    # Keep turning past the planned release during search, so that a
    # transient edge reversal followed by a fall does not score well.
    index = (turns >= 3).float().argmax(0)
    complete = (turns[-1] >= 3).float()

    def at_exit(value: torch.Tensor) -> torch.Tensor:
        return value.gather(0, index[None])[0]

    loss += complete * (
        5.3 * (at_exit(speed) - goal).abs()
        + 2 * (at_exit(edge) - 0.43).abs()
        + at_exit(omega)
        + 1.6 * (at_exit(yaw) + 0.1).abs()
    ) + 9 * (1.0 - complete)
    loss += 0.65 * (final - goal).relu()
    stats = torch.stack(
        [
            1.0 - lost.float(),
            first,
            second,
            third,
            final,
            yaw[-1],
            peak(edge.abs()),
            turns[-1],
            slip.mean(0),
            peak(load),
            gap.amin(0),
        ],
        1,
    )
    return loss.nan_to_num(160), stats


@torch.inference_mode()
def main() -> None:
    args = options()
    torch.set_num_threads(1)
    device = "cuda:0"
    n = args.envs
    repeat = n // args.groups
    actor = load_policy(args.source, n, device)
    if actor.runout is None or "steer" not in actor.runout:
        raise ValueError("Train the big air runout before learning wall exits")
    hill = course_for(actor.body.name, "halfpipe")
    rig = Batch(actor.body.name, hill, n, device, ls_iterations=122)
    obj = Glide(rig)
    args.out.mkdir(parents=True, exist_ok=True)
    states, good = wall_exits(rig, actor, args)
    data = rig.sim.data
    rig.pattern = None
    base = torch.atleast_2d(actor.runout["steer"])[0].clone()
    if args.input:
        base = torch.load(args.input, map_location=device, weights_only=True)
    elif not args.expert:
        assert actor.wall_weights is not None
        base = actor.wall_weights["steer"]
    gain = torch.ones_like(base)
    gain[:STEER].view(8, 6)[:2] *= 1.62
    gain[ARC:] *= 1.5
    if args.wide_stance:
        # T2's linkage can brush the other ski on the first edge change.
        # Relearn waist roll near neutral and widen the start of the search.
        base = base.clone()
        base[:STEER].view(8, 6)[:, 4] *= 0.03
        gain[:STEER].view(8, 6)[:, 4] *= 0.17
        base[STEER:ARC].view(5, 5)[0, 2] += 0.41
    search = Search(1, args.groups, base.numel(), args.seed, device, args.elites)
    trace = base.new_empty(args.end, n, 17)
    proximity = base.new_empty(args.end, n)
    turns = torch.empty((args.end, n), device=device, dtype=torch.long)
    start = time.monotonic()
    steps = args.stop_after or args.steps
    for step in range(steps):
        part = step / args.steps
        horizon = min(args.end, round(args.init + (args.end - args.init) * part * 1.25))
        sigma = args.sigma * (0.106 + 0.894 * math.cos(part * math.pi / 2) ** 2)
        noise = search.propose(sigma)[0]
        table = base + gain * noise
        rows = table.repeat_interleave(repeat, 0)
        selected = good[torch.randint(len(good), (repeat,), device=device)]
        mandatory = 2 if args.expert else 8
        selected[:mandatory] = (
            torch.arange(mandatory // 2, device=device)[:, None] * (n // 4)
            + torch.arange(2, device=device)
        ).flatten()
        index = selected.repeat(args.groups)
        last = entry(rig, actor, states, index)
        side = states["sign"][index]
        ctrl = Steering(actor.actor.base, n, actor.body.hip_pitch)
        ctrl.rotation = states["bank"][index]
        retired = torch.zeros(n, dtype=torch.bool, device=device)
        for tick in range(horizon):
            cmd = ctrl.act(rows, last, *actor.body.read(*rig.sensors()), side=side)
            last = cmd.clamp(*actor.actor.limits.T)
            target = actor.body.joints(last)
            if actor.bounds is not None:
                target = target.clamp(*actor.bounds.T)
            rig.move(target, retired)
            frame = obj.frame(signed_edge=True)
            frame[:, 9] *= side
            frame[:, 14] *= side
            shafts = matrix_from_quat(data.xquat[:, rig.pole_ids])[..., 2]
            tips = data.xipos[:, rig.pole_ids] + (POLE_COM - hill.pole_length) * shafts
            reach = (tips[:, :, 2] - rig.gap.profile(tips[:, :, 0])[0]).amin(1)
            proximity[tick] = (
                clearance_cost(
                    data.xipos[:, rig.ski_ids],
                    matrix_from_quat(data.xquat[:, rig.ski_ids])[..., 0],
                    tips,
                    shafts,
                    hill.pole_length,
                )
                + 13 * (0.045 - reach).relu()
            )
            if tick:
                frame = torch.where(retired[:, None], trace[tick - 1], frame)
            trace[tick] = frame
            turns[tick] = ctrl.turn
            retired |= (
                rig.ended(frame[:, 3]) | (frame[:, 11] < 0.21) | (frame[:, 2] < 2)
            )
        value, stats = score(
            trace[:horizon], turns[:horizon], retired, proximity[:horizon], args.goal
        )
        scores = value.view(args.groups, repeat)
        loss = (
            0.67 * scores.mean(1)
            + 0.33 * scores[:, :mandatory].mean(1)
            + 0.06 * noise.square().sum(1)
        )
        rank = loss.argmin()
        best = stats.view(args.groups, repeat, -1)[rank].mean(0).tolist()
        search.update(loss[None], sigma)
        search.mean.lerp_(noise[rank][None], args.retain)
        print(
            step + 1,
            horizon,
            round(time.monotonic() - start, 1),
            *[round(float(x), 3) for x in [loss[0], loss[rank], *best]],
            flush=True,
        )
        if (step + 1) % 8 == 0 or step + 1 == steps:
            torch.save(table[rank].cpu(), args.out / f"best-{step + 1}.pt")
            torch.save(table[0].cpu(), args.out / f"model-{step + 1}.pt")


if __name__ == "__main__":
    main()
