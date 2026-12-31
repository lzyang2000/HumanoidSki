"""Score first episodes on the GPU with independent kinematic and substep checks."""

import argparse
import gzip
import json
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import torch
from mjlab.utils.lab_api.math import matrix_from_quat

from skiing.control import AERIAL, BRAKE, CONTROL_DT, NAMES, STOP_TICK, STYLES, TRICKS
from skiing.course import COURSES, course_for
from skiing.metrics import Metrics, Track, check_wall_choices, evaluate
from skiing.policy import MODELS, Policy, load_policy
from skiing.sim.batch import Batch
from skiing.sim.model import DECIMATION, POLE_COM


@dataclass(frozen=True)
class Trials:
    rows: list[Metrics]
    context: torch.Tensor
    logits: torch.Tensor


class Checks:
    """Track actual forces and limits over the ten substeps of every action."""

    fields: tuple[str, ...] = (
        "physics_peak_normal_bw",
        "physics_min_clearance_m",
        "physics_peak_effort_pct",
        "physics_peak_speed_pct",
        "min_joint_margin_deg",
        "deepest_self_contact_mm",
        "peak_pole_load_n",
        "max_gyro_axis_rad_s",
        "max_accel_axis_m_s2",
        "saturated_time_s",
    )

    def __init__(self, rig: Batch):
        self.rig = rig
        m = rig.host.model
        self.highs = rig.rest.new_full((rig.num_envs, 9), -torch.inf)
        self.sign = rig.rest.new_tensor([1, -1, 1, 1, -1, 1, 1, 1, 1])
        self.saturated = rig.rest.new_zeros((rig.num_envs, 1))
        self.low, self.high = rig.rest.new_tensor(m.jnt_range[1:].T)
        self.effort = rig.rest.new_tensor(rig.host.effort)
        self.rate = rig.rest.new_tensor(rig.host.rates)
        self.slots = torch.arange(rig.sim.wp_data.naconmax, device=rig.device)

    def record(self) -> None:
        r = self.rig
        d = r.sim.data
        q = d.qpos[:, 7:]
        live = self.slots < d.nacon
        hit = torch.zeros_like(self.highs[:, 0])
        hit.scatter_reduce_(
            0,
            torch.where(live, d.contact.worldid, 0).long(),
            torch.where(live, -d.contact.dist, 0.0),
            reduce="amax",
        )
        effort = (d.actuator_force.abs() / self.effort).amax(1)
        values = torch.stack(
            (
                r.loads.sum(1) / r.host.weight,
                r.gap(),
                100 * effort,
                100 * (d.qvel[:, 6:].abs() / self.rate).amax(1),
                torch.rad2deg(torch.minimum(q - self.low, self.high - q).amin(1)),
                hit * 1000,
                r.poles.amax(1),
                d.sensordata[:, :3].abs().amax(1),
                d.sensordata[:, 3:].abs().amax(1),
            ),
            1,
        )
        torch.maximum(self.highs, values * self.sign, out=self.highs)
        self.saturated[:, 0] += (effort >= 0.99999) * r.physics_dt

    def read(self) -> torch.Tensor:
        fields = [self.highs * self.sign, self.saturated]
        return torch.cat(fields, 1)


def synchronized(rig: Batch, policy: Policy) -> tuple[torch.Tensor, ...]:
    d = rig.sim.data
    ski = rig.ski_ids
    pos = d.xipos[:, ski]
    vel = d.cvel[:, ski]
    com = d.subtree_com[:, rig.root]
    velocity = vel[:, :, 3:] + torch.linalg.cross(vel[:, :, :3], pos - com[:, None])
    joints, rates = rig.encoders()
    q = torch.cat((d.qpos[:, :7], policy.body.anatomical(joints)), 1)
    dq = torch.cat((d.qvel[:, :6], rates), 1)
    return (
        q,
        dq,
        com,
        matrix_from_quat(d.xquat[:, ski]),
        pos,
        velocity,
        matrix_from_quat(d.xquat[:, rig.torso]),
        rig.loads,
        d.actuator_force,
        rig.gap(),
        rig.poles,
        d.xipos[:, rig.pole_ids]
        + (POLE_COM - rig.course.pole_length)
        * matrix_from_quat(d.xquat[:, rig.pole_ids])[..., 2],
    )


@torch.inference_mode()
def trials(
    rig: Batch,
    actor: Policy,
    seed: int,
    *,
    strength: float = 1.0,
    position: float = 0.0,
    speed: float = 0.0,
    balanced: bool = False,
    sample: bool = True,
    drop_after: float | None = None,
) -> Trials:
    """Keep crashes, misclassifications and missed triggers in the denominator."""
    if actor.body.name != rig.name or rig.num_envs != actor.count:
        raise ValueError("Batch size and platform must match the policy")
    if balanced and (not rig.jump or rig.num_envs % len(TRICKS)):
        raise ValueError("Balanced requests need sets of eight jump trials")
    rig.reset(seed, strength, position, speed)
    check = Checks(rig)
    ids = torch.arange(rig.num_envs, device=rig.device)
    request = None
    if balanced:
        request = torch.eye(len(TRICKS), device=rig.device)[ids % len(TRICKS)]
    actor.reset(
        rig.rest,
        (ids // len(TRICKS) if balanced else ids) % 2,
        request,
        coast=rig.stop,
        choice_seed=seed + 331 if sample else None,
    )
    stop = torch.zeros_like(ids)
    mode = torch.zeros_like(ids)
    commit = torch.zeros_like(ids)
    transitions = torch.full((rig.num_envs, 3), -1, device=rig.device, dtype=torch.long)
    summary = rig.rest.new_empty((rig.num_envs, len(check.fields)))
    initial = synchronized(rig, actor)
    # A complete jump and runout lasts 1,200 ticks. Stage short blocks on
    # the GPU and store the full histories on the CPU for the native scorer.
    block = min(128, rig.max_episode_length)
    buffers = [v.new_empty((block, *v.shape)) for v in initial]
    history = [
        v.new_empty(
            (rig.num_envs, rig.max_episode_length + 1, *v.shape[1:]), device="cpu"
        )
        for v in initial
    ]
    for field, v in zip(history, initial, strict=True):
        field[:, 0].copy_(v)
    course = rig.course
    for tick in range(rig.max_episode_length):
        depth = rig.capture() if tick % 2 == 0 else None
        # Still draw camera noise after the cutoff. This preserves exactly
        # the same IMU and encoder noise realizations as a sighted run.
        if drop_after is not None and tick * CONTROL_DT >= drop_after:
            depth = None
        if rig.stop and tick == STOP_TICK:
            actor.request_stop()
        target = actor.step(*rig.sensors(), depth)
        rig.set_target(target, stop != 0)
        for _ in range(DECIMATION):
            rig.sim.step()
            check.record()
        rig.sim.forward()
        values = synchronized(rig, actor)
        for buf, v in zip(buffers, values, strict=True):
            buf[tick % block].copy_(v)
        done = rig.ended(values[9])
        ending = (stop == 0) & (done | (tick + 1 == rig.max_episode_length))
        stop.masked_fill_(ending, tick + 2)
        choice = torch.where(actor.jump >= 0, AERIAL + actor.jump, actor.ctrl.mode)
        if actor.wall is not None:
            choice = torch.where(
                actor.on_wall, len(NAMES) + actor.wall.right.long(), choice
            )
        mode = torch.where(ending, choice, mode)
        if course.linked:
            state = torch.stack((actor.carve_tick, actor.brake_tick, actor.right), 1)
            transitions = torch.where(ending[:, None], state, transitions)
        commit = torch.where(ending, actor.committed, commit)
        summary = torch.where(ending[:, None], check.read(), summary)
        done_all = tick + 1 == rig.max_episode_length or (
            tick % 10 == 0 and bool(stop.all())
        )
        filled = tick % block + 1
        if filled == block or done_all:
            for field, buf in zip(history, buffers, strict=True):
                field[:, tick + 2 - filled : tick + 2].copy_(
                    buf[:filled].transpose(0, 1).contiguous().cpu()
                )
        if done_all:
            break
    size = int(stop.max())
    arrays = [v[:, :size].numpy() for v in history]
    time = torch.arange(size, dtype=torch.float64).numpy() * CONTROL_DT
    events = transitions.tolist()
    labels = (*NAMES, "halfpipe-left", "halfpipe-right")
    rows = []
    for i, (count, k, decision, diagnostics) in enumerate(
        zip(
            stop.tolist(), mode.tolist(), commit.tolist(), summary.tolist(), strict=True
        )
    ):
        start, brake, right = events[i]
        track = Track(
            course,
            labels[k],
            time[:count],
            *(v[i, :count] for v in arrays),
            carve_tick=start,
            brake_tick=brake,
            brake_right=right == 1,
        )
        row = evaluate(track, rig.host.weight)
        check_data = dict(zip(check.fields, diagnostics, strict=True))
        limits = (
            check_data["physics_min_clearance_m"] > 0
            and check_data["physics_peak_effort_pct"] <= 100.001
            and check_data["physics_peak_speed_pct"] <= 100
            and check_data["min_joint_margin_deg"] >= 0
            and check_data["deepest_self_contact_mm"] == 0
        )
        if rig.jump:
            intent = TRICKS[i % len(TRICKS)] if balanced else "automatic"
            matched = labels[k] in TRICKS and (not balanced or labels[k] == intent)
        elif course.pipe:
            intent = "automatic"
            choices = actor.wall.decisions(i) if actor.wall is not None else []
            matched = check_wall_choices(track, row, choices) and (
                labels[k] == labels[len(NAMES) + i % 2]
            )
        else:
            first = BRAKE if rig.stop else 2 * STYLES.index(course.name)
            intent = NAMES[first + i % 2]
            matched = labels[k] == intent
        row.update({key: round(value, 6) for key, value in check_data.items()})
        row.update(
            seed=seed,
            world=i,
            intent=intent,
            strength=strength,
            robot=rig.name,
            decision_tick=decision,
            selected=matched,
            within_limits=limits,
            passed=bool(matched and limits and row["success"]),
        )
        if drop_after is not None:
            row["depth_cutoff_s"] = drop_after
        rows.append(row)
    return Trials(rows, actor.context.cpu(), actor.logits.cpu())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("robot", choices=("g1", "t2", "h2"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--envs", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=992375)
    parser.add_argument(
        "--courses",
        nargs="+",
        choices=tuple(COURSES),
        default=tuple(COURSES),
    )
    parser.add_argument("--noise", nargs="+", type=float, default=[1.0, 2.0])
    parser.add_argument(
        "--automatic",
        action="store_true",
        help="Test only autonomous decisions on jumps",
    )
    parser.add_argument(
        "--requests",
        action="store_true",
        help="Test only balanced trick requests on jumps",
    )
    parser.add_argument(
        "--greedy",
        action="store_true",
        help="Disable random sampling of tricks",
    )
    depth = parser.add_mutually_exclusive_group()
    depth.add_argument(
        "--blind",
        dest="drop_after",
        action="store_const",
        const=0.0,
        help="Withhold all depth images",
    )
    depth.add_argument(
        "--drop-after",
        type=float,
        metavar="SECONDS",
        help="Stop delivering camera exposures after the given time",
    )
    parser.add_argument("--speed", type=float, default=0.0)
    parser.add_argument("--position", type=float, default=0.0)
    args = parser.parse_args()
    if args.automatic and args.requests:
        parser.error("Choose either --automatic or --requests")
    if args.envs < 1 or (
        "big-air" in args.courses and not args.automatic and args.envs % len(TRICKS)
    ):
        parser.error("Use a positive world count and sets of eight for requested jumps")
    if not 0 <= args.seed < 2**63 - 331:
        parser.error(
            "The seed and its choice offset must fit nonnegative signed 64-bit integers"
        )
    if not all(0 <= level <= 2 for level in args.noise):
        parser.error("Noise levels must be between 0 and 2")
    if not 0 <= args.speed < 1 or not math.isfinite(args.position) or args.position < 0:
        parser.error(
            "Use a nonnegative position spread and a relative speed spread in [0, 1)"
        )
    if args.drop_after is not None and (
        not math.isfinite(args.drop_after) or args.drop_after < 0
    ):
        parser.error("Use a finite, nonnegative depth cutoff in seconds")
    torch.set_num_threads(1)
    args.output.mkdir(exist_ok=True, parents=True)
    actor = load_policy(args.input or MODELS / f"{args.robot}.pt", args.envs, "cuda:0")
    for name in args.courses:
        rig = Batch(
            args.robot,
            course_for(args.robot, name, complete=True),
            args.envs,
            iterations=20,
            ls_iterations=160,
        )
        tests = [False]
        if rig.jump and not args.automatic:
            tests = [True] if args.requests else [False, True]
        for balanced in tests:
            for noise in args.noise:
                result = trials(
                    rig,
                    actor,
                    args.seed,
                    strength=noise,
                    position=args.position,
                    speed=args.speed,
                    balanced=balanced,
                    sample=not args.greedy,
                    drop_after=args.drop_after,
                )
                label = f"{name}-{'requested' if balanced else 'automatic'}-{noise:g}"
                if args.drop_after is not None:
                    label += f"-cut-{args.drop_after:g}"
                rows = result.rows
                with gzip.open(args.output / f"{label}.json.gz", "wt") as file:
                    json.dump(rows, file, allow_nan=False)
                print(
                    label,
                    len(rows),
                    {
                        k: sum(bool(row[k]) for row in rows)
                        for k in (
                            "selected",
                            "finished",
                            "success",
                            "within_limits",
                            "passed",
                        )
                    },
                    flush=True,
                )
                # Count missed triggers against the requested jump or opening
                # side. Only free-choice jumps are grouped by the chosen mode.
                field = "mode" if rig.jump and not balanced else "intent"
                good = Counter(str(row[field]) for row in rows if row["passed"])
                print(
                    {
                        k: (good[k], n)
                        for k, n in Counter(str(row[field]) for row in rows).items()
                    },
                    flush=True,
                )
        del rig


if __name__ == "__main__":
    main()
