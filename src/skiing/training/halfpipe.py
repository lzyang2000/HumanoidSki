"""Search for two successive halfpipe aerials with a shared wall curriculum."""

import argparse
import math
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
import warp as wp
from mjlab.utils.lab_api.math import matrix_from_quat

from skiing.body import Body
from skiing.course import Course, course_for
from skiing.sim.batch import Batch
from skiing.sim.rig import Rig
from skiing.training.coach import Mapping
from skiing.training.objective import Objective
from skiing.training.search import Search

DIM = 16
SCALE = (
    1.46,
    1.1,
    0.8,
    0.61,
    0.87,
    0.7,
    0.82,
    0.5,
    1.12,
    1.0,
    0.84,
    0.78,
    1.0,
    0.73,
    0.8,
    0.6,
)


def options() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("robot", choices=("g1", "t2", "h2"))
    p.add_argument("stage", choices=("approach", "spread", "shifty"))
    p.add_argument("out", type=Path)
    p.add_argument("--input", type=Path)
    p.add_argument("--follow", type=Path, help="Mirror the approach on the second wall")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--steps", type=int, required=True)
    p.add_argument("--stop-after", type=int)
    p.add_argument("--envs", type=int, default=4096)
    p.add_argument("--groups", type=int, default=2048)
    p.add_argument("--elites", type=int, default=12)
    p.add_argument("--first", type=int, default=0)
    p.add_argument("--last", type=int, required=True)
    p.add_argument(
        "--init", type=int, required=True, help="Initial horizon in control periods"
    )
    p.add_argument("--end", type=int, required=True)
    p.add_argument("--sigma", type=float, required=True)
    p.add_argument("--retain", type=float, default=0.5)
    p.add_argument("--noise", type=float, default=0.0)
    p.add_argument(
        "--native-pair",
        action="store_true",
        help="Include both native MuJoCo entries when refining the second landing",
    )
    p.add_argument("--tip", type=float, default=0.0, help="Initial trick amplitude")
    p.add_argument(
        "--power", type=float, default=1.0, help="Reward a strong return to the flat"
    )
    p.add_argument("--gain", type=float, default=1.0, help="Weight of aerial technique")
    p.add_argument(
        "--exit", type=float, default=62.0, help="End of the constant wall section"
    )
    a = p.parse_args()
    if a.stage != "approach" and not a.input:
        p.error("Start aerial training from a learned approach")
    if a.stage == "approach" and (a.first != 0 or a.last > 23 or a.input or a.noise):
        p.error("Use up to 23 knots from rest for the initial approach")
    if a.follow and (a.stage != "shifty" or a.end <= 145):
        p.error("Transfer the first wall approach when training the second aerial")
    if a.envs <= 0 or a.groups < 4 or a.groups % 2 or a.envs % (2 * a.groups):
        p.error("Use even groups with an equal number of left and right trials")
    if (a.noise or a.native_pair) and (a.envs // a.groups) % 8:
        p.error("Train perturbed wall hits in blocks of eight")
    if a.native_pair and (a.stage != "shifty" or a.first == 0):
        p.error("Native entries require a fixed approach to the second wall")
    if not (
        0 <= a.first < a.init <= a.end
        and a.first < a.last
        and 0 < a.elites <= a.groups - 2
    ):
        p.error("Invalid curriculum windows or elite count")
    if a.steps < 1 or (a.stop_after is not None and not 1 <= a.stop_after <= a.steps):
        p.error("Choose a positive number of steps within the schedule")
    return a


def training_course(robot: str, exit_x: float, *, approach: bool = False) -> Course:
    course = course_for(robot, "halfpipe")
    assert course.pipe is not None
    if approach:
        return replace(
            course, pipe=replace(course.pipe, exit=48.0), pieces=course.pieces[:1]
        )
    x = exit_x + 5
    g = course.pieces[0][2]
    return replace(
        course,
        pipe=replace(course.pipe, exit=exit_x),
        pieces=(
            course.pieces[0],
            (x, x * g, g, -g / 16),
            (x + 16, (x + 8) * g, 0.0, 0.0),
        ),
    )


def approach_basis(t: torch.Tensor) -> torch.Tensor:
    centers = t.new_tensor(
        [
            0.095,
            0.225,
            0.37,
            0.515,
            0.656,
            0.782,
            0.906,
            1.043,
            1.218,
            1.438,
            1.648,
            1.841,
            2.0,
            2.14,
            2.274,
            2.42,
            2.57,
            2.72,
            2.87,
            3.02,
            3.17,
            3.32,
            3.47,
        ]
    )
    width = t.new_tensor(
        [
            0.09,
            0.091,
            0.10,
            0.091,
            0.084,
            0.082,
            0.077,
            0.084,
            0.125,
            0.136,
            0.128,
            0.108,
        ]
        + [0.09] * 11
    )
    b = torch.exp(-0.5 * ((t[:, None] - centers) / width).square())
    return b / b.sum(-1, keepdim=True).clamp_min(1.0)


def targets(a: argparse.Namespace, t: torch.Tensor) -> torch.Tensor:
    """Lateral and vertical COM position and velocity, bank and orientation.

    These coaching targets are used only to score simulated demonstrations.
    The values are in the frame of the wall the skier is approaching.
    """
    approach = a.stage == "approach"
    entrance = (
        [
            [0, 0, 0.65, 10.2, 0, 0, 42],
            [0.16, 1.62, 0.65, 10.05, 0, 0, 43],
            [0.4, 3.9, 1.19, 8.9, 4.0, 26, 41],
        ]
        if approach
        else [
            [0, 0, 0.65, 10.2, 0, 0, 44],
            [0.16, 1.62, 0.65, 10.0, 0, 0, 43],
            [0.4, 3.95, 1.20, 8.9, 4.0, 26, 41],
        ]
    )
    exit_knots = (
        [
            [2.29, 5.36, 2.48, -5.95, -6.24, 47, -31],
            [2.55, 3.57, 1.05, -8.3, -3.66, 22, -33],
            [2.78, 1.60, 0.65, -9.15, 0, 0, -35],
            [3.0, -0.42, 0.65, -9.2, 0, 0, -35],
            [3.5, -4.6, 1.5, -8, -6, -35, -35],
        ]
        if approach
        else [
            [2.29, 5.36, 2.48, -5.95, -6.24, 47, -37],
            [2.55, 3.57, 1.05, -8.85, -3.66, 22, -43],
            [2.75, 1.65, 0.65, -10.45, 0, 0, -46],
            [2.93, -0.20, 0.65, -10.48, 0, 0, -46],
            [3.13, -2.2, 0.72, -10.56, 0.9, -8, -46],
            [3.45, -5.0, 2, -8, 5, -39, -40],
        ]
    )
    data = np.asarray(
        [
            *entrance,
            [0.65, 5.78, 2.6, 5.36, 6.3, 52, 36],
            [0.9, 6.64, 4.23, 1.52, 5.43, 72, 28],
            [1.02, 6.74, 4.89, -0.18, 4.18, 75, 22],
            [1.23, 6.70, 5.56, -0.2, 2.14, 75, 11],
            [1.44, 6.66, 5.79, -0.22, 0, 75, 0],
            [1.65, 6.62, 5.55, -0.22, -2.1, 75, -11],
            [1.88, 6.58, 4.86, -0.37, -4.21, 74, -22],
            [2.03, 6.43, 4.10, -2.14, -5.55, 69, -28],
            *exit_knots,
        ]
    )
    u = t.cpu().numpy() - (2.9 if a.stage == "shifty" else 0.0)
    ref = np.asarray([np.interp(u, data[:, 0], col) for col in data[:, 1:].T]).T
    extra = {"g1": 0.0, "t2": 0.06, "h2": 0.19}[a.robot]
    ref[:, 0] -= extra * np.sin(np.deg2rad(ref[:, 4]))
    ref[:, 1] += extra * np.cos(np.deg2rad(ref[:, 4]))
    return t.new_tensor(np.column_stack((ref, u)))


def motion(rig: Batch, objective: Objective, sign: torch.Tensor) -> torch.Tensor:
    d = rig.sim.data
    p = d.subtree_com[:, rig.root]
    v = d.cvel[:, rig.root, 3:]
    skis = matrix_from_quat(d.xquat[:, rig.ski_ids])
    body = matrix_from_quat(d.xquat[:, rig.torso])
    room, contact = objective.limits()
    foot = d.xipos[:, rig.ski_ids]
    snow = rig.gap.distance(*foot.unbind(-1))
    lateral = skis[:, :, :, 1].mean(1)
    spread = ((foot[:, 0] - foot[:, 1]) * lateral).sum(1)
    angle = ((skis[:, 0, :, 0] - skis[:, 1, :, 0]) * lateral).sum(1)
    # The boot fixes both ankle axes, leaving four mobile joints per leg.
    q = d.qpos[:, rig.q[[3, 7, 8, 12, 19]]]
    arms = q[:, 3] - q[:, 4] + (math.pi if rig.name == "t2" else 0)
    tip = skis[:, :, :, 0].mean(1)
    grade = rig.course.pieces[0][2]
    return torch.stack(
        [
            p[:, 1] * sign,
            p[:, 2] - grade * p[:, 0],
            v[:, 1] * sign,
            v[:, 2] - grade * v[:, 0],
            v[:, 0],
            rig.loads.sum(1) / objective.weight,
            room,
            contact,
            (d.qvel[:, 6:].abs() / objective.rate).amax(1),
            rig.gap(),
            snow.amin(1),
            spread - 0.76 * angle.abs(),
            body[:, 0, 2],
            body[:, 1, 2] * sign,
            body[:, 2, 2],
            *skis[:, :, :, 2].mean(1).unbind(1),
            *tip.unbind(1),
            d.cvel[:, rig.root, :3].norm(dim=1),
            rig.loads.amin(1) / objective.weight,
            rig.poles.sum(1),
            spread,
            arms,
            q[:, 2].abs(),
            (tip * body[:, :, 0]).sum(1),
            q[:, :2].mean(1),
        ],
        1,
    )


def score(
    a: argparse.Namespace, x: torch.Tensor, ref: torch.Tensor, sign: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    (
        y,
        h,
        vy,
        vh,
        vx,
        force,
        room,
        hit,
        rate,
        gap,
        air,
        clear,
        ux,
        uy,
        uz,
        sx,
        sy,
        sz,
        fx,
        fy,
        fz,
        omega,
        both,
        pole,
        spread,
        arms,
        twist,
        heading,
        knee,
    ) = x.unbind(-1)
    py, ph, pvy, pvh, bank, yaw, t = ref.T[:, :, None]
    b = bank * math.pi / 180
    yaw = yaw * math.pi / 180
    c, s = b.cos(), b.sin()
    normal = (1 + (0.16 * c) ** 2).sqrt()
    ski = (0.16 * c * sx - s * sy * sign + c * sz) / normal
    up = (0.16 * c * ux - s * uy + c * uz) / normal
    axis = (
        fx * yaw.cos()
        + fy * sign * c * yaw.sin()
        + fz * (s * yaw.sin() - 0.15 * yaw.cos())
    )
    approach = a.stage == "approach"

    def mean(z: torch.Tensor) -> torch.Tensor:
        if approach:
            return 0.38 * z.mean(0) + 0.62 * z[-min(12, len(x)) :].mean(0)
        return 0.37 * z.mean(0) + 0.63 * z[-min(13, len(x)) :].mean(0)

    def peak(z: torch.Tensor) -> torch.Tensor:
        return z.amax(0)

    if approach:
        flight = (t > 1.08) & (t < 1.81)
        snow = (t < 0.88) | (t > 2.11)
        body = mean(1.0 - up) + 0.6 * peak((0.5 - up).relu())
        balance = mean(1.0 - ski) + 0.55 * peak((0.65 - ski).relu())
        loss = (
            5 * mean(abs(y - py))
            + 4 * mean(abs(h - ph))
            + 2.4 * mean(abs(vy - pvy))
            + 1.78 * mean(abs(vh - pvh))
            + 1.1 * mean(abs(vx - 10.15))
        )
        loss += 17 * body + 22 * balance + 14 * mean(1.0 - axis)
        loss += (
            2.7 * mean(omega)
            + 3 * peak((omega - 4).relu())
            + 6 * mean((0.52 - air).relu() * flight)
            + 0.9 * mean(force.clamp_max(2) * flight)
            + 4 * mean((0.21 - both).relu() * snow)
        )
        loss += (
            7 * mean((0.15 - clear).relu())
            + 18 * peak((0.086 - clear).relu())
            + 0.06 * peak(pole.clamp_max(100))
            + 0.49 * peak((force - 4.8).relu())
        )
        loss += (
            95 * peak((0.011 - room).relu())
            + 240 * peak(hit)
            + 100 * peak((0.015 - gap).relu())
            + 20 * peak((rate - 0.85).relu())
            + 12 * peak((vx < 1.2).float())
        )
        technique = spread
    else:
        flight = (t > 1.09) & (t < 1.81)
        trick = (t > 1.26) & (t < 1.62)
        snow = (t < 0.86) | (t > 2.13)
        # Allow large rotations around the apex and reward returning to a
        # supported, balanced stance before crossing the flat bottom.
        weight = 1.0 - 0.85 * ((t > 1.13) & (t < 1.74)).float()
        body = mean(weight * (1.0 - up)) + 0.6 * peak((0.45 - up).relu())
        balance = mean(weight * (1.0 - ski)) + 0.55 * peak((0.57 - ski).relu())
        loss = (
            5 * mean(abs(y - py))
            + 3.8 * mean(abs(h - ph))
            + 2.35 * mean(abs(vy - pvy))
            + 1.8 * mean(abs(vh - pvh))
            + 1.06 * mean(abs(vx - 10.0))
        )
        loss += 16 * body + 22 * balance + 14 * mean(weight * (1.0 - axis))
        loss += (
            2.45 * mean(omega * weight)
            + 2.4 * peak((omega - 4.4).relu())
            + 6 * mean((0.50 - air).relu() * flight)
            + 1.35 * mean(force.clamp_max(2) * flight)
            + 4 * mean((0.21 - both).relu() * snow)
        )
        loss += (
            7 * mean((0.15 - clear).relu())
            + 18 * peak((0.086 - clear).relu())
            + 0.063 * peak(pole.clamp_max(100))
            + 0.54 * peak((force - 5.0).relu())
        )
        loss += (
            110 * peak((0.015 - room).relu())
            + 430 * peak(hit)
            + 105 * peak((0.024 - gap).relu())
            + 27 * peak((rate - 0.84).relu())
            + 12 * peak((vx < 1.2).float())
        )
    loss += 7 * peak((y - 1.6 - 6.0 + 0.34).relu()) + 6 * peak((-ski).relu())
    if not approach:
        loss += a.power * mean(
            (t > 2.44)
            * (
                2.45 * (vy - pvy).relu()
                + 6 * (1 - ski)
                + 5 * (1 - up)
                + 2.3 * (1 - axis)
                + 0.94 * (0.23 - both).relu()
            )
        )
        if a.stage == "spread":
            extension = {"g1": 0.955, "t2": 1.01, "h2": 1.16}[a.robot]
            skill = (
                (extension - spread).relu()
                + 0.27 * (2.55 - arms).relu()
                + 0.18 * (knee - 0.75).relu()
            )
            technique = trick * spread
        else:
            skill = (
                (1.035 - twist).relu()
                + (0.52 + heading).sub(1.0).relu()
                + 0.19 * (2.16 - arms).relu()
            )
            technique = trick * twist
        loss += a.gain * (
            13 * (trick * skill).sum(0) / trick.sum().clamp_min(1)
            + 3.6 * peak(trick * skill)
        )
    stats = torch.stack(
        (
            y[-1],
            h[-1],
            vy[-1],
            vx[-1],
            peak(h),
            peak(air),
            peak(technique),
            gap.amin(0),
            room.amin(0),
            peak(hit),
            peak(force),
        ),
        1,
    )
    return loss.nan_to_num(500), stats


def initial(a: argparse.Namespace, t: torch.Tensor, motor: Mapping) -> torch.Tensor:
    if a.stage == "approach":
        base = t.new_zeros((23, DIM))
        base[:, 5] = 0.36
        base[:, 13] = 0.37
        base[:, 10] = -0.4
        return base

    def load(source: Path) -> torch.Tensor:
        w = torch.load(source, map_location=t.device, weights_only=True)
        if len(w) == 23:
            return approach_basis(t) @ w
        return torch.nn.functional.pad(w, (0, 0, 0, len(t) - len(w)))

    u = load(a.input)
    if a.follow:
        u[145:] = load(a.follow)[: len(t) - 145] * motor.symmetry[:DIM]
    if a.tip:
        shift = t - (2.9 if a.stage == "shifty" else 0.0) - 1.395
        k = torch.sigmoid((0.184 - shift.abs()) / 0.036) * a.tip
        u[:, 13] += 1.1 * k
        if a.stage == "spread":
            u[:, 5] += 2.55 * k
        else:
            u[:, 6] -= 0.81 * k
            u[:, 8] += 1.43 * k
        u[: a.first] = load(a.input)[: a.first]
    return u


def native_demo(
    robot: str, sequence: torch.Tensor, right: bool
) -> tuple[Rig, np.ndarray]:
    """Recreate the exact course and mirrored motor commands used in distillation."""
    course = course_for(robot, "halfpipe")
    if right:
        course = replace(course, entry_angle=-course.entry_angle)
    host = Rig(robot, course)
    motor = Mapping(host.body, torch.tensor(host.bounds, dtype=torch.float32), "cpu")
    signal = sequence.cpu()
    if right:
        signal = signal * motor.symmetry[:DIM]
    return host, motor.map(signal).numpy()


def native_entries(rig: Batch, prefix: torch.Tensor, repeat: int) -> None:
    """Keep the first GPU pair and add the native entries to every proposal."""
    anchors = wp.to_torch(rig.snow.anchors).unflatten(1, (-1, 2))
    data = rig.sim.data
    for index, right in enumerate((False, True), start=2):
        host, commands = native_demo(rig.name, prefix, right)
        for action in commands:
            host.move(action)
        rows = slice(index, None, repeat)
        for field in ("qpos", "qvel", "qacc_warmstart"):
            getattr(data, field)[rows] = torch.as_tensor(
                getattr(host.data, field), device=rig.device
            )
        rig.material[rows] = rig.material[index - 2]
        anchors[:, rows] = wp.to_torch(host.snow.anchors).to(rig.device)[:, None]


@torch.inference_mode()
def main() -> None:
    a = options()
    torch.set_num_threads(1)
    dev = "cuda:0"
    n = a.envs
    approach = a.stage == "approach"
    rig = Batch(
        a.robot,
        training_course(a.robot, a.exit, approach=approach),
        n,
        dev,
        ls_iterations=100,
    )
    obj = Objective(rig)
    motor = Mapping(Body(a.robot, dev), rig.bounds, dev)
    times = torch.arange(1, a.end + 1, device=dev) * 0.02
    ref = targets(a, times)
    base = initial(a, times, motor)
    if approach:
        basis = approach_basis(times)
        count = a.last - a.first
    else:
        centers = torch.arange(a.first, a.last + 1, 7, device=dev)
        distance = (torch.arange(a.first, a.end, device=dev)[:, None] - centers) / (
            7 * 0.68
        )
        basis = torch.exp(-0.5 * distance.square())
        basis = basis / basis.sum(1, keepdim=True).clamp_min(1.0)
        count = len(centers)
    a.out.mkdir(parents=True, exist_ok=True)
    repeat = n // a.groups
    signs = 1.0 - 2 * (torch.arange(n, device=dev) % 2)
    side = -signs if a.stage == "shifty" else signs
    mirror = torch.where((signs < 0)[:, None], motor.symmetry[:DIM], 1.0)
    search = Search(1, a.groups, count * DIM, a.seed, dev, a.elites)
    scale = times.new_tensor(SCALE)
    rig.reset(a.seed, a.noise, paired=repeat if repeat % 8 == 0 else 0)
    data = rig.sim.data
    if a.first:
        # Freeze the successful prefix. Restore the state of the snow as
        # well as the solver warm start before comparing candidate exits.
        for move in base[: a.first]:
            rig.move(motor.map(move * mirror))
        if a.native_pair:
            native_entries(rig, base[: a.first], repeat)
        fields = (
            data.qpos,
            data.qvel,
            data.qacc_warmstart,
            wp.to_torch(rig.snow.anchors),
        )
        saved = [field.clone() for field in fields]
    trace = times.new_zeros((a.end - a.first, n, 29))
    start = time.monotonic()
    steps = a.stop_after or a.steps
    floor = 0.12 if approach else 0.108
    for step in range(steps):
        part = step / a.steps
        horizon = min(a.end, round(a.init + (a.end - a.init) * min(1, part * 1.24)))
        sigma = a.sigma * (floor + (1 - floor) * math.cos(part * math.pi / 2) ** 2)
        proposal = search.propose(sigma)[0]
        change = proposal.unflatten(-1, (-1, DIM)) * scale
        if approach:
            table = base.expand(a.groups, -1, -1).clone()
            table[:, a.first : a.last] += change
            commands = motor.map(
                (basis[:horizon] @ table.repeat_interleave(repeat, 0)).transpose(0, 1)
                * mirror
            )
        else:
            table = base[a.first :][None] + basis @ change
        if a.first:
            for field, snapshot in zip(fields, saved, strict=True):
                field.copy_(snapshot)
            rig.set_target(motor.map(base[a.first - 1] * mirror))
            rig.sim.forward()
        else:
            rig.reset(a.seed + step, a.noise, paired=repeat if repeat % 8 == 0 else 0)
        killed = torch.zeros(n, dtype=torch.bool, device=dev)
        for tick in range(horizon - a.first):
            cmd = (
                commands[tick]
                if approach
                else motor.map(table[:, tick].repeat_interleave(repeat, 0) * mirror)
            )
            rig.move(cmd, killed)
            frame = motion(rig, obj, side)
            if tick:
                frame = torch.where(killed[:, None], trace[tick - 1], frame)
            trace[tick] = frame
            killed |= (frame[:, 9] < -0.05) | (frame[:, 4] < 1.0)
        values, stats = score(
            a, trace[: horizon - a.first], ref[a.first : horizon], side
        )
        scores = values.view(a.groups, repeat)
        loss = scores.mean(1) + 0.022 * proposal.square().sum(1)
        if a.native_pair:
            loss += 0.5 * scores[:, :4].amax(1)
        rank = loss.argmin()
        search.update(loss[None], sigma)
        search.mean.lerp_(proposal[rank][None], a.retain)
        status = stats[rank * repeat]
        print(
            step + 1,
            horizon,
            round(time.monotonic() - start, 1),
            *[round(float(z), 3) for z in [loss[0], loss[rank], *status]],
            flush=True,
        )
        if (step + 1) % 8 == 0 or step + 1 == steps:
            for name, row in (("best", table[rank]), ("model", table[0])):
                result = row if approach else torch.cat((base[: a.first], row))
                torch.save(result.cpu(), a.out / f"{name}-{step + 1}.pt")


if __name__ == "__main__":
    main()
