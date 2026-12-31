"""Train one policy in the selected robot's dynamics using mirrored perturbations."""

import argparse
import math
import time
from dataclasses import replace
from pathlib import Path

import torch
from torch import nn

from skiing.body import motor_names
from skiing.control import AERIAL, CONTROL_DT, NAMES, STOP_TICK, STYLES, TRICKS
from skiing.course import course_for
from skiing.motor import (
    ADAPTIVE,
    ADAPTIVE_GAINS,
    ARM_FEEDBACK,
    DECODER,
    FEEDBACK,
    INTENT,
    STANCE,
    STANCE_GAINS,
    TRACKING,
    TRACKING_GAINS,
    adaptive_width,
)
from skiing.policy import load_policy
from skiing.sim.batch import Batch
from skiing.training.calibrate import calibrate_flight, calibrate_surface
from skiing.training.merge import limit_adduction
from skiing.training.objective import Air, CrossTuck, Ground
from skiing.training.runout import approaches, brake_entry, paired_pivots, paired_starts
from skiing.training.search import Search, paired_cost
from skiing.training.stop import Stop


def initial_policy(input_path: Path, rig: Batch, output: Path) -> Path:
    weights = torch.load(input_path, map_location="cpu", weights_only=True)
    if weights["robot"] == rig.name:
        return input_path
    if weights["robot"] not in ("g1", "t2", "h2") or rig.name == "g1":
        raise ValueError("Start with G1 or transfer a G1 checkpoint to T2 or H2.")
    if rig.name == "t2":
        margin = (
            [0.04, 0.04, 0.04, 0.05, 0.075, 0.035] * 2
            + [0.04, 0.063, 0.04]
            + [0.11, 0.06, 0.06, 0.06, 0.06, 0.13, 0.06] * 2
            + [0.05] * 2
        )
    else:
        margin = (
            [0.07, 0.045, 0.04, 0.06, 0.08, 0.055] * 2
            + [0.05, 0.05, 0.07]
            + [0.07, 0.07, 0.06, 0.06, 0.06, 0.065, 0.06] * 2
        )
    weights["robot"] = rig.name
    weights["encoders"] = motor_names(rig.name)
    weights["bounds"] = rig.bounds.cpu() + torch.tensor([[x, -x] for x in margin])
    path = output / "start.pt"
    torch.save(weights, path)
    return path


def symmetric_feedback(gains: torch.Tensor) -> torch.Tensor:
    """Project a change in feedback gains onto left/right mirror symmetry."""
    # Hip roll, yaw and ankle roll change sign in the reflected pose.
    # Gyro is axial, acceleration is polar, and knee differences swap sign.
    matrix = gains.unflatten(-1, (8, 15))
    axis = gains.new_tensor([1, -1, -1, 1, 1, -1] * 2 + [-1, -1, 1])
    signal = gains.new_tensor([-1, -1, -1, 1, -1, -1, 1, -1])
    left, right, waist = matrix.split((6, 6, 3), dim=-1)
    mirror = torch.cat((right, left, waist), -1) * axis * signal[:, None]
    return (0.5 * (matrix + mirror)).flatten(-2)


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("robot", choices=("g1", "t2", "h2"))
    p.add_argument("course", choices=(*STYLES, "hockey-stop"))
    p.add_argument("output", type=Path)
    p.add_argument(
        "--input", type=Path, required=True, help="Checkpoint to refine or transfer"
    )
    p.add_argument(
        "--options", choices=tuple(n for n in NAMES if n != "glide"), nargs="+"
    )
    p.add_argument("--elites", type=int)
    p.add_argument(
        "--adduction-limit",
        type=float,
        help="Train H2 with the hip target limit planned for the merged policy (radians)",
    )
    p.add_argument(
        "--pole-length",
        type=float,
        help="Train the mogul line with a specified grip-to-tip length in metres",
    )
    p.add_argument(
        "--from-slalom",
        action="store_true",
        help="Initialize long turns from the mirrored short-turn intent",
    )
    p.add_argument(
        "--feedback",
        action="store_true",
        help="Learn feedback gains for the legs and waist, or combine with --arms to learn pole timing",
    )
    p.add_argument(
        "--adaptive",
        action="store_true",
        help="Adapt to snow conditions or jump deviations inferred from recurrent sensor history",
    )
    p.add_argument(
        "--readout-seed",
        type=int,
        help="Seed for calibrating missing adaptive readouts (default seed + steps)",
    )
    p.add_argument(
        "--stance",
        action="store_true",
        help="Learn balance corrections from the knees, hips and IMU",
    )
    p.add_argument(
        "--tracking",
        action="store_true",
        help="Learn leg and waist corrections from previous target errors and encoder velocities",
    )
    p.add_argument(
        "--pressure",
        action="store_true",
        help="Refine outside-ski load at the apex of each long turn",
    )
    p.add_argument(
        "--consistency",
        action="store_true",
        help="Keep both edges loaded in carving or sustain knee travel and pole timing over moguls",
    )
    p.add_argument(
        "--angulation",
        action="store_true",
        help="Emphasize sustained outside-ski loading and knee separation in turns",
    )
    p.add_argument(
        "--symmetric",
        action="store_true",
        help="Constrain changes in leg and waist feedback to have left/right reflection symmetry",
    )
    p.add_argument(
        "--timing",
        action="store_true",
        help="Refine pole touch and release at sustained edge switches, including shallow turns",
    )
    p.add_argument(
        "--technique",
        action="store_true",
        help="Refine load at individual apices, turn cadence and pole reach",
    )
    p.add_argument(
        "--weave",
        action="store_true",
        help="Emphasize lateral reversals between mogul crests",
    )
    p.add_argument(
        "--sustain", action="store_true", help="Reward both edges throughout the course"
    )
    p.add_argument(
        "--plants",
        action="store_true",
        help="Reward isolated pole plants outboard and level with the boot",
    )
    p.add_argument("--arms", action="store_true", help="Train only the arms")
    p.add_argument(
        "--rotation",
        action="store_true",
        help="Prioritize completing rotations when bootstrapping flips and spins",
    )
    p.add_argument(
        "--cross-tuck",
        action="store_true",
        help="Score the ski grab when training the tuck alongside other jumps",
    )
    p.add_argument(
        "--balance",
        action="store_true",
        help="Start with short survival and travel objectives before optimizing form",
    )
    p.add_argument(
        "--retain",
        type=float,
        default=0.0,
        help="Blend the mean toward the best proposal, from 0 to 1",
    )
    p.add_argument(
        "--paired",
        action="store_true",
        help="Mix nominal, standard and doubled noise in each proposal on shared random draws",
    )
    p.add_argument(
        "--refine",
        action="store_true",
        help="Compare costs within each shared launch and favor consistent carving technique",
    )
    p.add_argument("--groups", type=int, default=128)
    p.add_argument("--envs", type=int, default=4096)
    p.add_argument("--steps", type=int, default=100)
    p.add_argument(
        "--stop-after",
        type=int,
        help="Stop at an intermediate checkpoint without shortening the curriculum or decay schedule",
    )
    p.add_argument("--sigma", type=float, default=0.045)
    p.add_argument("--save-every", type=int, default=10)
    p.add_argument("--strength", type=float, default=1.0)
    p.add_argument(
        "--runout-speed",
        type=float,
        help="Adapt the hockey stop to level snow at this initial glide speed in m/s",
    )
    p.add_argument(
        "--from-speed",
        type=float,
        help="Start on the jump skis at this lower speed before increasing to --runout-speed",
    )
    p.add_argument(
        "--linked",
        action="store_true",
        help="Train on the policy's own post-carving glides",
    )
    p.add_argument(
        "--both-sides",
        action="store_true",
        help="Evaluate both pivot directions from each sampled big-air landing",
    )
    p.add_argument(
        "--halfpipe",
        action="store_true",
        help="Adapt the linked stop on the halfpipe skis",
    )
    p.add_argument(
        "--joint-margin",
        action="store_true",
        help="Prioritize extra joint travel during the linked pivot",
    )
    p.add_argument(
        "--clearance",
        action="store_true",
        help="Reward space between ski shoulders and boots through the linked pivot",
    )
    p.add_argument(
        "--snow-margin",
        type=float,
        default=0.0,
        help="Target clearance in metres between the robot and snow during the pivot",
    )
    p.add_argument(
        "--rate-margin",
        type=float,
        default=0.0,
        help="Reserve this fraction of the joint speed limit during the linked pivot",
    )
    p.add_argument(
        "--average-from",
        type=int,
        help="Average the linked brake weights across saved steps from this step onward",
    )
    p.add_argument(
        "--hold",
        nargs="?",
        const="short",
        choices=("short", "full"),
        help="Score each linked stop for six seconds or through the full runout",
    )
    p.add_argument(
        "--position",
        type=float,
        default=0.0,
        help="Vary the big-air starting point by up to this many metres",
    )
    p.add_argument("--seed", type=int, default=14201)
    p.add_argument("--floor", type=float, default=0.085)
    p.add_argument("--regularization", type=float, default=0.20)
    return p


@torch.inference_mode()
def main(argv: list[str] | None = None) -> None:
    cli = parser()
    args = cli.parse_args(argv)
    last_step = args.steps if args.stop_after is None else args.stop_after
    if not 1 <= last_step <= args.steps:
        cli.error("The stopping step must be positive and no later than --steps")
    if args.from_slalom and args.course != "carving":
        cli.error("--from-slalom requires carving")
    if args.symmetric and (not args.feedback or args.arms):
        cli.error("--symmetric requires leg feedback")
    if args.adaptive and (
        args.course not in ("carving", "big-air")
        or args.stance
        or args.tracking
        or args.feedback
        or args.arms
    ):
        cli.error("--adaptive is a separate stage for carving or big air")
    if args.readout_seed is not None and not args.adaptive:
        cli.error("--readout-seed requires --adaptive")
    if (
        args.adaptive
        and args.course == "big-air"
        and (args.envs < 2 * len(TRICKS) or args.envs % len(TRICKS))
    ):
        cli.error("Adaptive jump training requires at least two groups of eight")
    if args.stance and (args.tracking or args.feedback or args.arms):
        cli.error("--stance trains balance corrections in a separate stage")
    if args.tracking and (args.feedback or args.arms):
        cli.error("--tracking trains leg corrections in a separate stage")
    if args.timing and not (args.technique and args.plants):
        cli.error("--timing requires --technique and --plants")
    if args.pressure and not (
        args.course in ("carving", "downhill") and args.technique and args.sustain
    ):
        cli.error(
            "--pressure requires carving or downhill with --technique and --sustain"
        )
    if args.consistency and not (
        (args.course == "carving" and args.pressure)
        or (args.course == "moguls" and args.sustain and args.timing)
    ):
        cli.error(
            "--consistency requires carving with --pressure or moguls with --sustain and --timing"
        )
    if args.refine and not args.paired:
        cli.error("--refine requires --paired")
    if args.position and (args.course != "big-air" or not 0 < args.position <= 6):
        cli.error("Use a positive launch variation up to six metres on big air")
    if args.angulation and (
        args.course not in ("carving", "downhill") or not args.technique
    ):
        cli.error("--angulation requires carving or downhill with --technique")
    ground = args.course != "big-air"
    brake = args.course == "hockey-stop"
    if args.runout_speed is not None and (
        not brake or not 1.2 < args.runout_speed <= 20
    ):
        cli.error("Runout training requires hockey-stop at 1.2 to 20 m/s")
    if args.from_speed is not None and (
        args.runout_speed is None or not 1.2 < args.from_speed <= args.runout_speed
    ):
        cli.error("Use --from-speed above 1.2 and no greater than --runout-speed")
    if args.linked and (
        not brake or args.runout_speed is not None or args.envs % len(TRICKS)
    ):
        cli.error("Use --linked for hockey-stop with blocks of eight approach states")
    if args.halfpipe and not args.linked:
        cli.error("Use --halfpipe with --linked to train on real wall exits")
    if args.joint_margin and not args.linked:
        cli.error("Use --joint-margin with --linked for the high-speed pivot")
    if args.clearance and not args.linked:
        cli.error("Use --clearance with --linked for the high-speed pivot")
    if args.snow_margin and (
        not args.linked or not math.isfinite(args.snow_margin) or args.snow_margin < 0
    ):
        cli.error("Use a finite, positive --snow-margin with --linked")
    if args.rate_margin and (not args.linked or not 0 < args.rate_margin < 1):
        cli.error("Use --rate-margin between zero and one with --linked")
    if args.average_from is not None and (
        not args.linked or not 1 <= args.average_from <= last_step
    ):
        cli.error("Use --average-from within the training steps of a linked pivot")
    if args.hold and not args.linked:
        cli.error("Use --hold with --linked after training the pivot")
    if not ground:
        options = list(TRICKS)
    else:
        directions = (
            ["left"]
            if args.course in ("carving", "slalom", "hockey-stop")
            else ["left", "right"]
        )
        options = [args.course + "-" + side for side in directions]
    if args.options:
        if not set(args.options) <= set(options):
            cli.error(f"Select options from {options}")
        options = args.options
    if args.cross_tuck and "tuck" not in options:
        cli.error("--cross-tuck requires the tuck in the jump batch")
    if brake and (args.technique or args.plants or args.sustain):
        cli.error("Turn-specific objectives are unavailable on the stop")
    if args.balance and (args.linked or args.runout_speed is not None):
        cli.error("Use --balance for the standalone stop before learning the runout")
    count = len(options)
    if (
        count != len(set(options))
        or args.groups < 10
        or args.groups % 2
        or (args.elites is not None and not 1 <= args.elites <= args.groups - 2)
        or args.envs % (count * args.groups)
        or args.envs <= 0
        or args.steps < 1
        or args.save_every < 1
        or args.sigma <= 0
        or not 0 <= args.floor <= 1
        or not 0 <= args.retain <= 1
        or not 0 <= args.strength <= 1
        or args.regularization < 0
        or (
            args.course in ("carving", "slalom", "hockey-stop")
            and args.envs // args.groups < 2
        )
        or (
            (args.balance or args.plants or args.sustain or args.technique)
            and not ground
        )
        or (args.rotation and ground)
        or (args.weave and args.course != "moguls")
    ):
        cli.error(
            "Use distinct options, even groups, positive sizes and equally sized groups"
        )
    repeat = args.envs // (count * args.groups)
    if args.paired and repeat % 8:
        cli.error("--paired requires blocks of eight trials per option and proposal")
    if args.both_sides and (
        not args.linked
        or not args.paired
        or args.halfpipe
        or repeat % (2 * len(TRICKS))
    ):
        cli.error("--both-sides requires paired jump exits in blocks of 16")
    torch.set_num_threads(1)
    device = "cuda:0"
    course = course_for(args.robot, args.course)
    if args.pole_length is not None:
        if args.course != "moguls" or not 0 < args.pole_length < 2:
            cli.error("Use a pole length between zero and two metres for moguls")
        course = replace(course, pole_length=args.pole_length)
    if args.linked:
        course = course_for(
            args.robot, "halfpipe" if args.halfpipe else "big-air", complete=True
        )
    if args.runout_speed is not None:
        jump = course_for(args.robot, "big-air")
        course = replace(
            course,
            speed=args.runout_speed,
            finish=130,
            width=44,
            duration=7.0,
            pieces=((0.0, 0.0, 0.0, 0.0),),
            sidecut=jump.sidecut,
            pole_length=jump.pole_length,
        )
    # Perturbed candidates can make hard contacts during falls on moguls.
    rig = Batch(
        args.robot,
        course,
        args.envs,
        device,
        ls_iterations=160,
    )
    args.output.mkdir(parents=True, exist_ok=True)
    path = initial_policy(args.input, rig, args.output)
    weights = torch.load(path, map_location="cpu", weights_only=True)
    start, size = 0, INTENT
    if args.feedback:
        start, size = (
            (INTENT + FEEDBACK, ARM_FEEDBACK) if args.arms else (INTENT, FEEDBACK)
        )
    if args.tracking:
        start, size = TRACKING, TRACKING_GAINS
    if args.stance:
        start, size = STANCE, STANCE_GAINS
    if args.adaptive:
        start, size = ADAPTIVE, ADAPTIVE_GAINS
    table = weights["actor"]["option.weight"]
    if args.from_slalom:
        table[NAMES.index("carving-left")] = table[NAMES.index("slalom-left")]
        path = args.output / "slalom-start.pt"
        torch.save(weights, path)
    required = adaptive_width(weights["width"]) if args.adaptive else start + size
    expanded = required > table.size(1)
    if expanded:
        extra = required - table.size(1)
        table = nn.functional.pad(table, (0, extra))
        weights["actor"]["option.weight"] = table
        for route in ("runout", "wall"):
            if "brake" in weights.get(route, {}):
                weights[route]["brake"] = nn.functional.pad(
                    weights[route]["brake"], (0, extra)
                )
    # A merged model can already have a wide table but only some of the
    # selected rows may have readouts. Preserve previously fitted rows.
    missing = [
        NAMES.index(name)
        for name in options
        if args.adaptive and not table[NAMES.index(name), DECODER:].any()
    ]
    if missing:
        seed = (
            args.seed + args.steps if args.readout_seed is None else args.readout_seed
        )
        original = load_policy(path, args.envs, device)
        if rig.jump:
            decoders = calibrate_flight(rig, original, seed)
            for row in missing:
                table[row, DECODER:] = decoders[row - AERIAL].flatten()
        else:
            table[missing[0], DECODER:] = calibrate_surface(
                rig, original, seed
            ).flatten()
        del original
    if expanded or missing:
        path = args.output / "feedback-start.pt"
        torch.save(weights, path)
    actor = load_policy(path, args.envs, device)
    if args.adduction_limit is not None:
        # Only the candidate rollouts use this limit. Keep the parent bounds
        # in the row checkpoints until all skills are merged.
        limit_adduction(args.robot, actor.bounds, args.adduction_limit)
    score = (
        Stop(rig)
        if brake
        else Ground(
            rig,
            plants=args.plants,
            sustain=args.sustain,
            weave=args.weave,
            technique=args.technique,
            angulation=args.angulation,
            pressure=args.pressure,
            consistency=args.consistency,
            refine=args.refine,
            timing=args.timing,
        )
        if ground
        else CrossTuck(rig, rotation=args.rotation)
        if args.cross_tuck or (options == ["tuck"] and not args.rotation)
        else Air(rig, rotation=args.rotation)
    )
    ticks = {
        "big-air": 218 + math.ceil(args.position / (rig.course.speed * CONTROL_DT)),
        "hockey-stop": 300 if args.linked else rig.max_episode_length,
        "downhill": 530,
        "carving": 538,
        "slalom": 554,
        "moguls": 446,
    }[args.course]
    if args.hold == "full":
        # Match the time left on the flat after the typical pivot entry.
        ticks = round((10.6 if args.halfpipe else 8.4) / CONTROL_DT)
    emb = actor.actor.option
    channels = slice(start, start + size)
    search = Search(
        count,
        args.groups,
        size,
        args.seed,
        device,
        args.elites,
    )
    modes = torch.tensor([NAMES.index(k) for k in options], device=device)
    if args.linked:
        assert isinstance(score, Stop)
        if actor.runout is None or "brake" not in actor.runout:
            cli.error("Merge the runout-stop calibration before refining its entry")
        if args.halfpipe and (
            actor.wall_weights is None or "velocity" not in actor.wall_weights
        ):
            cli.error("Calibrate halfpipe speed from the on-board sensors first")
        score.approach()
        if args.paired:
            entries, offsets = paired_starts(
                rig, actor, args.seed, args.strength, repeat, braking=True
            )
        else:
            nominal = approaches(rig, actor, None, args.seed, 0, braking=True)
            noisy = (
                approaches(rig, actor, None, args.seed + 1, args.strength, braking=True)
                if args.strength
                else nominal
            )
        # The row for a regular stop stays unchanged. Only fit its additive
        # correction for the different entry speed, posture and ski response.
        prior = actor.runout["brake"]
        if args.halfpipe and actor.wall_weights is not None:
            prior = actor.wall_weights.get("brake", prior)
        emb.weight[modes] += prior
        actor.runout = None
    target = modes.repeat_interleave(args.envs // count)
    request = (
        None
        if ground
        else torch.eye(len(TRICKS), device=device)[
            [TRICKS.index(k) for k in options]
        ].repeat_interleave(args.envs // count, dim=0)
    )
    group_count = count * args.groups
    direction = target % 2 if ground else None
    mirrored = args.course in ("carving", "slalom", "hockey-stop")
    if mirrored:
        direction = (torch.arange(args.envs, device=device) % repeat) % 2
    if args.arms and not args.feedback:
        arm_slice = torch.arange(INTENT, device=device)
        mask = ((arm_slice - 32) % 29 >= 15) & (arm_slice >= 32)
    print(args, options, flush=True)
    # Keep a fixed-size recording buffer as the survival horizon grows.
    fields = score.frame().size(1)
    buffer = rig.rest.new_empty((ticks, count, args.envs // count, fields))
    start_time = time.monotonic()
    brakes: list[torch.Tensor] = []
    for step in range(last_step):
        scale = args.sigma * (
            args.floor
            + (1 - args.floor) * math.cos(0.5 * math.pi * step / args.steps) ** 2
        )
        proposals = search.propose(scale)
        if args.symmetric:
            proposals = symmetric_feedback(proposals)
            search.changes = symmetric_feedback(search.changes)
        if args.arms and not args.feedback:
            proposals *= mask
            search.changes *= mask
        deltas = proposals.new_zeros((group_count, emb.embedding_dim))
        deltas[:, channels] = proposals.flatten(0, 1)
        delta = deltas.repeat_interleave(repeat, dim=0)

        def augment(
            layer: nn.Module,
            inputs: tuple[torch.Tensor],
            output: torch.Tensor,
            delta: torch.Tensor = delta,
        ) -> torch.Tensor:
            return output + delta[:, None] * (inputs[0] == target[:, None])[:, :, None]

        strength = args.strength * (
            0.1 if step % 5 == 0 else 2.0 if step % 5 == 4 else 1.0
        )
        if args.linked:
            assert direction is not None and isinstance(score, Stop)
            strength = args.strength if args.paired or step % 3 else 0.0
            rig.strength = strength
            if args.both_sides:
                states = entries
                ids, sides = paired_pivots(offsets, args.envs, step)
                direction = sides.repeat(group_count)
            else:
                side = step // len(TRICKS) if args.paired else step
                direction = (torch.arange(args.envs, device=device) + side) % 2
                shift = step if args.paired else step * repeat
                ids = (torch.arange(repeat, device=device) + shift) % len(TRICKS)
                ids += len(TRICKS) * torch.randint(
                    args.envs // len(TRICKS), (repeat,), device=device
                )
                if args.paired:
                    states = entries
                    ids += offsets
                else:
                    states = noisy if strength else nominal
                if args.halfpipe:
                    direction = (ids % 2).repeat(group_count)
            brake_entry(
                rig,
                actor,
                states,
                ids.repeat(group_count),
                direction,
            )
            score.approach()
        elif args.paired:
            strength = args.strength
            rig.reset(args.seed + step, strength, args.position, paired=repeat)
        else:
            rig.reset(args.seed + step, strength, args.position)
            d = rig.sim.data
            # Compare every candidate on the same physical launch conditions.
            for field in (rig.rest, rig.bias, rig.material, d.qpos, d.qvel):
                field.copy_(field[:repeat].repeat(group_count, 1))
            rig.sim.forward()
        # Vary the command timing independently of the launch. The actor
        # receives just the request at that instant, with memory intact.
        stop_tick = STOP_TICK + (0, -5, 5, 0, -9, 9)[step % 6]
        if brake and args.refine:
            # Once the skier can pivot, vary the duration of the approach
            # from 0.1 to 0.9 s while retaining the same sensor history.
            stop_tick = (20, 10, 35, 5, 25, 45, 15, 30)[step % 8]
        if args.runout_speed is not None:
            # Start with a supported, low-speed pivot. Increase kinetic energy
            # only on the flat, leaving ski geometry and grip unchanged.
            start_speed = args.from_speed or args.runout_speed
            fraction = min(1.0, max(0.0, (step / args.steps - 0.08) / 0.66))
            speed = start_speed + (args.runout_speed - start_speed) * fraction
            rig.sim.data.qvel[:, 0] *= speed / args.runout_speed
            rig.sim.forward()
            stop_tick = 55 + (0, 2, -2, 5, -4, 0)[step % 6]
        if args.linked:
            stop_tick = 0
        else:
            actor.reset(rig.rest, direction, request=request, coast=brake)
        with emb.register_forward_hook(augment):
            horizon = ticks
            if args.balance and brake:
                # During transfer, learn to stay on the skis through the pivot
                # before asking for a prolonged stationary hold.
                horizon = min(ticks, stop_tick + 75 + round(360 * step / args.steps))
            elif args.balance:
                horizon = min(ticks, round(139 + ticks * step / (args.steps * 0.77)))
            if args.runout_speed is not None or (args.linked and not args.hold):
                horizon = min(
                    ticks,
                    stop_tick + 136 + int(640 * max(0.0, step / args.steps - 0.64)),
                )
            retired = torch.zeros(args.envs, dtype=torch.bool, device=device)
            selected = actor.ctrl.mode.clone()
            for tick in range(horizon):
                depth = rig.capture() if tick % 2 == 0 else None
                if brake and tick == stop_tick:
                    actor.request_stop()
                rig.move(actor.step(*rig.sensors(), depth), retired)
                frame = score.frame()
                if tick:
                    frame = torch.where(
                        retired[:, None], buffer[tick - 1].view(-1, fields), frame
                    )
                buffer[tick].copy_(frame.view(count, -1, fields))
                selected = torch.where(retired, selected, actor.ctrl.mode)
                retired |= rig.ended(frame[:, 4 if brake else 3])
                if not args.balance and tick % 16 == 15 and retired.all():
                    break
        trace = buffer[: tick + 1]
        costs = []
        for i, name in enumerate(options):
            if isinstance(score, Stop):
                assert direction is not None
                if args.runout_speed is None and not args.linked and horizon == ticks:
                    loss, stats = score.score(trace[stop_tick:, i], retired, direction)
                else:
                    loss, stats = score.flat(
                        trace[stop_tick:, i],
                        retired,
                        direction,
                        horizon - stop_tick,
                        joint_margin=args.joint_margin,
                        hold=args.hold,
                        clearance=args.clearance,
                        snow_margin=args.snow_margin,
                        rate_margin=args.rate_margin,
                    )
            else:
                loss, stats = score.score(trace[:, i], name)
            if args.balance and not brake:
                # Avoid elevating skiers that perform a single steep turn
                # then fall above those that are learning to stay upright.
                progress = trace[:, i, :, 0]
                y = trace[:, i, :, 1].abs()
                live = (
                    (trace[:, i, :, 3] > 0)
                    & (y < rig.course.width / 2 - 0.5)
                    & (trace[:, i, :, 2] > 1.2)
                )
                live = live & (progress < rig.course.finish)
                live[-1] = False
                last = (~live).long().argmax(0)
                travel = progress.gather(0, last[None])[0]
                finished = travel >= rig.course.finish
                fraction = (last + 1) / horizon
                remain = 1 - torch.minimum(travel / rig.course.finish, fraction)
                cost = (1 - fraction) * 17 + 30 * remain + 7 * (fraction < 1)
                cost = torch.where(finished, 0.0, cost)
                loss = cost + loss * (
                    0.09 + 0.91 * min(1.0, (step / args.steps) ** 2 * 1.4)
                )
                stats.update(travel=travel)
            loss = torch.where(
                (
                    selected.view(count, -1)[i]
                    - (direction if mirrored and direction is not None else 0)
                )
                == modes[i],
                loss,
                64.0,
            )
            pivot = brake and (
                args.balance or args.runout_speed is not None or args.linked
            )
            cap = 200 if pivot else 80
            trials = loss.nan_to_num(
                nan=cap if args.refine or args.runout_speed else 64.0
            ).clamp(0, cap)
            trials = trials.view(args.groups, repeat)
            cost = paired_cost(trials) if args.refine else trials.mean(1)
            cost += args.regularization * proposals[i].square().sum(1)
            costs.append(cost)
            details = {
                k: round(float(x.float().view(args.groups, repeat)[0].mean()), 3)
                for k, x in stats.items()
            }
            print(
                step + 1,
                name,
                round(time.monotonic() - start_time, 1),
                round(strength, 2),
                "mean/base/best",
                *[round(float(v), 3) for v in (cost[0], cost[1], cost[2:].min())],
                "norm",
                round(float(search.mean[i].norm()), 3),
                details,
                flush=True,
            )
        matrix = torch.stack(costs)
        search.update(matrix, scale)
        if args.retain:
            best = proposals[torch.arange(count, device=device), matrix.argmin(1)]
            search.mean.lerp_(best, args.retain)
        if (step + 1) % args.save_every == 0 or step + 1 == last_step:
            updated = emb.weight.clone()
            updated[modes, channels] += search.mean
            if args.linked:
                correction = updated[modes[0]].cpu() - table[int(modes[0])]
                if args.average_from is not None and step + 1 >= args.average_from:
                    # Smooth the exported pivot without changing the search trajectory.
                    brakes.append(correction)
                    correction = torch.stack(brakes).mean(0)
                weights["wall" if args.halfpipe else "runout"]["brake"] = correction
            else:
                weights["actor"]["option.weight"] = updated.cpu()
            torch.save(weights, args.output / f"model-{step + 1}.pt")


if __name__ == "__main__":
    main()
