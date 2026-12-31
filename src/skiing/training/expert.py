"""Optimize one or more demonstration generators directly on snow."""

import argparse
import math
import time
from pathlib import Path

import torch

from skiing.body import Body
from skiing.control import CONTROL_DT, STOP_TICK, STYLES, TRICKS
from skiing.course import course_for
from skiing.policy import STYLE_TICK
from skiing.sim.batch import Batch
from skiing.training.coach import KNOTS, TERMS, WITH_WRISTS, Mapping, bootstrap, shapes
from skiing.training.objective import Air, Ground
from skiing.training.search import Search, paired_cost
from skiing.training.stop import Stop


def args_for() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("robot", choices=("g1", "t2", "h2"))
    p.add_argument("task", choices=(*STYLES, "hockey-stop"))
    p.add_argument("out", type=Path)
    p.add_argument("--names", choices=TRICKS, nargs="+")
    p.add_argument("--input", type=Path)
    p.add_argument("--envs", type=int, default=4096)
    p.add_argument("--steps", type=int, default=100)
    p.add_argument(
        "--stop-after",
        type=int,
        help="Keep the original curriculum and stop at this checkpoint",
    )
    p.add_argument("--groups", type=int, default=512)
    p.add_argument("--elites", type=int, default=14)
    p.add_argument("--sigma", type=float, default=0.18)
    p.add_argument("--floor", type=float, default=0.06)
    p.add_argument("--noise", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=4711)
    p.add_argument("--retain", type=float, default=0.22)
    p.add_argument("--save", type=int, default=5)
    p.add_argument(
        "--phase",
        choices=["initial", "shape", "refine", "arms", "hold"],
        default="initial",
    )
    p.add_argument("--paired", action="store_true")
    p.add_argument("--symmetric", action="store_true")
    p.add_argument("--mirror", action="store_true")
    p.add_argument("--knees", action="store_true")
    p.add_argument(
        "--right",
        action="store_true",
        help="Practice the opposite entry on a staggered bump field",
    )
    args = p.parse_args()
    if args.stop_after is None:
        args.stop_after = args.steps
    if not 1 <= args.stop_after <= args.steps:
        p.error("The stopping step must be positive and no later than --steps")
    if args.names and (
        args.task != "big-air" or len(set(args.names)) != len(args.names)
    ):
        p.error("Use distinct --names for big-air")
    args.names = args.names or (list(TRICKS) if args.task == "big-air" else [args.task])
    if (
        args.groups < 4
        or args.groups % 2
        or not 1 <= args.elites <= args.groups - 2
        or min(args.steps, args.envs, args.save, args.sigma) <= 0
        or not 0 < args.floor <= 1
        or not 0 <= args.retain <= 1
        or not 0 <= args.noise <= 2
    ):
        p.error(
            "Use even groups, valid elite counts, positive step sizes and valid noise"
        )
    if args.envs % (args.groups * len(args.names)):
        p.error("Use the same number of environments per maneuver and candidate")
    repeat = args.envs // (args.groups * len(args.names))
    if args.paired and (repeat % 8 or args.noise > 1):
        p.error(
            "Paired candidates need multiples of eight trials and noise at most one"
        )
    if args.mirror and (repeat % 2 or args.right):
        p.error("Mirroring requires even trials and a free opening side")
    if args.task == "big-air" and (args.mirror or args.right):
        p.error("Jump experts use the native, unreflected joint frame")
    if args.phase == "hold" and (args.task != "hockey-stop" or not args.input):
        p.error("The hold stage continues a trained hockey stop")
    if args.phase == "arms" and args.knees:
        p.error("Select either the arm or lower-body search")
    return args


@torch.inference_mode()
def main() -> None:
    args = args_for()
    torch.set_num_threads(1)
    task = args.task
    dev = "cuda:0"
    names = args.names
    n = args.envs
    z = len(names)
    groups = args.groups
    repeat = n // (groups * z)
    rig = Batch(
        args.robot,
        course_for(args.robot, task),
        n,
        dev,
        iterations=12,
        ls_iterations=160 if task == "moguls" else 128,
    )
    motor = Mapping(Body(args.robot, dev), rig.bounds, dev)
    jump = task == "big-air"
    brake = task == "hockey-stop"
    ground = not jump and not brake
    initial = args.phase == "initial"
    holding = args.phase == "hold"
    technique = args.phase in ("arms", "refine")
    ticks = {
        "big-air": 216,
        "carving": 519,
        "slalom": 551,
        "downhill": 520,
        "moguls": 421,
        "hockey-stop": 150 if initial else rig.max_episode_length,
    }[task]
    # Nominal trigger for scoring the instructor. Demonstration collection
    # uses the actual depth trigger and a separately chosen stop request.
    onset = 27 if jump else STOP_TICK if brake else STYLE_TICK
    score = (
        Air(rig, rotation=initial)
        if jump
        else Stop(rig)
        if brake
        else Ground(
            rig,
            sustain=not initial,
            plants=technique and task != "downhill",
            weave=task == "moguls",
            technique=technique,
            pressure=technique and task == "carving",
            timing=technique and task != "downhill",
        )
    )
    base = torch.stack([bootstrap(nm, dev) for nm in names])
    if technique:
        base = torch.nn.functional.pad(base, (0, WITH_WRISTS - base.size(2)))
    width = base.size(2)
    reflection = motor.symmetry[:width]
    tempo = base.new_zeros(z, 2)
    if args.input:
        src = torch.load(args.input, weights_only=True, map_location=dev)
        for i, name in enumerate(names):
            w = src[name]["w"]
            if w.size(1) > width:
                raise ValueError("Use refine or arms to continue a reach expert")
            base[i, :, : w.size(1)].copy_(w)
            tempo[i].copy_(src[name]["tempo"])
    if holding:
        # Seed a wider, slightly staggered stance for the extended hold.
        base[:, 8:] = 0
        base[:, 8:, 1] = 0.08
        base[:, 8:, 4] = -0.26
        base[:, 8:, 5] = 0.33
    if task == "downhill" and technique:
        # Start the speed stage with longer arcs and quieter feet.
        base[:, 5:7] *= 0.40
    dims = TERMS if ground else KNOTS
    gain = base.new_ones(dims, width)
    if ground:
        gain[3:5] *= 0.53
        gain[5:7] *= 0.31
        gain[7] *= 0.9
        gain[:, 11:] *= 2.6 if args.phase == "refine" else 0.54
        gain[:, 3] *= 0.56
        gain[:, 5] *= 0.47
        gain[:, 7] *= 0.52
        if args.symmetric:
            odd = (torch.arange(dims, device=dev)[:, None] + 1) // 2 % 2 == 1
            gain *= torch.where(odd, reflection < 0, reflection > 0)
    elif jump:
        gain[0:2] *= 0.35
        gain[5:9] *= 0.83
        gain[10:] *= 0.68
        gain[:, 11:] *= 0.84
        gain[:, 5] *= 0.65
        gain[:, 7] *= 0.64
        if args.symmetric:
            gain *= reflection > 0
    if holding:
        gain[9:] = 0
        gain[8] *= 1.8
        gain[:, 11:] *= 0.55
    if args.phase == "arms":
        gain[:, :11] = 0
    if args.knees:
        gain[:, 11:] = 0
    mask = gain.expand(z, -1, -1).clone()
    if "tuck" in names:
        # Restrict the search around the in-air grasp.
        mask[names.index("tuck"), 6:9] *= 0.022
    use = torch.where(gain.flatten() != 0)[0]
    scale = mask.flatten(1)[:, None, use]
    cadence = ground and args.phase != "arms"
    search = Search(
        z, groups, len(use) + (2 if cadence else 0), args.seed, dev, args.elites
    )
    times = torch.arange(1 - onset, ticks + 1 - onset, device=dev) * CONTROL_DT
    path = args.out
    path.mkdir(exist_ok=True, parents=True)
    mirrors = (
        torch.arange(n, device=dev) % 2
        if args.mirror
        else torch.zeros(n, dtype=torch.long, device=dev)
    )
    if args.right:
        mirrors.fill_(1)
    sign = torch.where(mirrors[:, None] > 0, reflection, 1.0)
    fields = score.frame().size(1)
    trace = base.new_empty((ticks, z, n // z, fields))
    start = time.monotonic()
    for step in range(args.stop_after):
        sigma = args.sigma * (
            args.floor
            + (1 - args.floor) * math.cos(0.5 * math.pi * step / args.steps) ** 2
        )
        action = search.propose(sigma)
        change = base.new_zeros(z, groups, KNOTS * width)
        change[:, :, use] = action[:, :, : len(use)] * scale
        w = base[:, None] + change.view(z, groups, KNOTS, width)
        freq = tempo[:, None].expand(-1, groups, -1)
        if cadence:
            freq = freq + action[:, :, -2:] * 0.61
        if holding:
            w[:, :, 9:] = w[:, :, 8:9].clone()
            onset = STOP_TICK + (0, -5, 5, 0, -9, 9)[step % 6]
            times = torch.arange(1 - onset, ticks + 1 - onset, device=dev) * CONTROL_DT
        units = w[:, :, :dims].reshape(-1, dims, width)
        if ground:
            fn = shapes(task, times, freq.reshape(-1, 2))
            u = torch.bmm(fn.transpose(0, 1), units).transpose(0, 1).contiguous()
        else:
            fn = shapes(task, times, tempo)
            u = (fn @ units).transpose(0, 1).contiguous()
        horizon = ticks
        if initial and ground:
            horizon = min(ticks, int(122 + ticks * step / (args.steps * 0.74)))
        if initial and brake:
            horizon = min(ticks, int(49 + ticks * step / (args.steps * 0.74)))
        noise = (
            args.noise
            if args.paired
            else args.noise * min(1.0, 0.10 + step / args.steps * 1.38)
        )
        rig.reset(args.seed + step, noise, paired=repeat if args.paired else 0)
        retired = torch.zeros(n, dtype=torch.bool, device=dev)
        for tick in range(horizon):
            signal = u[tick].repeat_interleave(repeat, 0) * sign
            motor_command = motor.map(signal)
            rig.move(motor_command, retired)
            f = score.frame()
            if tick:
                f = torch.where(retired[:, None], trace[tick - 1].view(n, fields), f)
            trace[tick] = f.view(z, n // z, fields)
            if brake:
                retired |= (f[:, 4] <= 0) | (f[:, 3] < 0.28)
            else:
                retired |= rig.ended(f[:, 3])
                if tick % 24 == 23 and retired.all():
                    break
        costs = []
        bests = []
        for i, name in enumerate(names):
            frames = trace[: tick + 1, i]
            if isinstance(score, Stop) and holding:
                value, detail = score.score(frames[onset:], retired, mirrors)
            elif isinstance(score, Stop):
                value, values = score.cost(
                    frames[onset:],
                    retired,
                    w.flatten(0, 1).repeat_interleave(repeat, 0),
                    mirrors,
                    not initial,
                )
                detail = dict(
                    yaw=values[:, 1],
                    speed=values[:, 2],
                    margin=values[:, 6],
                    gap=values[:, 5],
                )
            else:
                value, detail = score.score(frames, name)
            if ground and initial:
                x = frames[:, :, 0]
                live = (
                    (frames[:, :, 3] > 0)
                    & (frames[:, :, 1].abs() < rig.course.width / 2 - 0.5)
                    & (frames[:, :, 2] > 1.2)
                    & (x < rig.course.finish)
                )
                live[-1] = False
                last = (~live).long().argmax(0)
                travel = x.gather(0, last[None])[0]
                fraction = (last + 1) / horizon
                survival = (
                    (1 - fraction) * 22
                    + 18 * (1 - travel / rig.course.finish)
                    + 6 * (fraction < 1)
                )
                survival.masked_fill_(travel >= rig.course.finish, 0)
                value = survival + value * (
                    0.16 + 0.84 * min(1.0, (step / args.steps) ** 2 * 1.7)
                )
                detail["x"] = travel
            trials = value.nan_to_num(120).clamp(0, 160).view(groups, repeat)
            cost = (
                paired_cost(trials) if args.paired else trials.mean(-1)
            ) + 0.018 * action[i].square().mean(1)
            costs.append(cost)
            bests.append(cost.argmin())
            idx = torch.stack([cost.new_zeros((), dtype=torch.long), cost.argmin()])
            info = {
                k: v.float()
                .view(groups, repeat)
                .mean(1)[idx]
                .cpu()
                .numpy()
                .round(3)
                .tolist()
                for k, v in detail.items()
            }
            print(
                step + 1,
                name,
                round(time.monotonic() - start, 1),
                f"{trials[0].mean():.3f}",
                f"{trials[idx[1]].mean():.3f}",
                *(f"{k}={v[0]:.3f}/{v[1]:.3f}" for k, v in info.items()),
                flush=True,
            )
        matrix = torch.stack(costs)
        best = torch.stack(bests)
        index = torch.arange(z, device=dev)
        if step % args.save == 0 or step + 1 == args.stop_after:
            for tag, which in [("mean", torch.zeros_like(best)), ("best", best)]:
                data = {
                    name: dict(w=wi.cpu(), tempo=ti.cpu())
                    for name, wi, ti in zip(
                        names,
                        w[index, which],
                        freq.expand(-1, groups, -1)[index, which],
                        strict=True,
                    )
                }
                torch.save(data, path / f"{tag}-{step + 1}.pt")
        search.update(matrix, sigma)
        search.mean.lerp_(action[index, best], args.retain)


if __name__ == "__main__":
    main()
