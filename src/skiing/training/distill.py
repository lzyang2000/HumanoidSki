"""Collect onboard histories in simulation and train the full recurrent motor network."""

import argparse
import gc
import math
from pathlib import Path

import torch

from skiing.control import CONTROL_DT, MOTORS, NAMES, STOP_TICK, STYLES, TRICKS, WAIT
from skiing.course import course_for
from skiing.motor import ADAPTIVE, READINGS, DirectMotor
from skiing.policy import Policy, load_policy
from skiing.sim.batch import Batch
from skiing.training.coach import Mapping, shapes

COURSES = (*STYLES, "hockey-stop")


def demonstrations(
    rig: Batch, driver: Policy, sources: dict[str, Path]
) -> torch.Tensor:
    """Sample a training-only instructor for each maneuver and opening side."""
    if rig.name != "g1":
        raise ValueError("Demonstrations use the G1 joint frame")
    motor = Mapping(driver.body, rig.bounds, rig.device)
    course = rig.course.name
    length = rig.max_episode_length
    t = torch.arange(1, length + 1, device=rig.device) * CONTROL_DT
    targets = motor.base.expand(len(NAMES), length, -1).clone()
    for k, name in enumerate(NAMES):
        if not (name in TRICKS if rig.jump else name.startswith(course + "-")):
            continue
        key = name if name in sources or rig.jump else course
        if key not in sources:
            raise ValueError(f"Missing expert for {key}")
        table = torch.load(sources[key], weights_only=True, map_location=rig.device)
        expert = table.get(key, table.get(course))
        if expert is None:
            raise ValueError(f"Invalid expert data for {key} in {sources[key]}")
        basis = shapes(course, t, expert["tempo"][None])
        if basis.ndim == 3:
            basis = basis[:, 0]
        signal = basis @ expert["w"][: basis.shape[1]]
        if name.endswith("-right"):
            signal *= motor.symmetry[: signal.size(1)]
        targets[k] = motor.map(signal)
    return targets


@torch.inference_mode()
def collect(
    rig: Batch,
    teacher: Policy,
    student: Policy | None,
    path: Path,
    seed: int,
    noise: float,
    keep: int,
    blend: float,
    sources: dict[str, Path] | None = None,
    position: float = 0.0,
    speed: float = 0.0,
    stop_tick: int = STOP_TICK,
) -> None:
    """Supervise the teacher's action on histories visited by either controller."""
    n, device = rig.num_envs, rig.device
    if rig.stop and not 0 <= stop_tick < rig.max_episode_length:
        raise ValueError("Send the stop request during the trial")
    rows = torch.arange(n, device=device)
    goals = demonstrations(rig, teacher, sources) if sources else None
    rig.reset(seed, noise, position, speed)
    request = (
        torch.eye(len(TRICKS), device=device)[rows % len(TRICKS)] if rig.jump else None
    )
    teacher.reset(rig.rest, rows % 2, request, coast=rig.stop)
    if student:
        if student.body.name != teacher.body.name:
            raise ValueError(
                "Teachers and students must use the same motor coordinates"
            )
        student.reset(rig.rest, rows % 2, request, coast=rig.stop)
    fraction = blend * torch.rand((n, 1), device=device)
    active = torch.ones(n, dtype=torch.bool, device=device)
    frames, modes, masks = [], [], []
    for tick in range(rig.max_episode_length):
        depth = rig.capture() if tick % 2 == 0 else None
        sensors = rig.sensors()
        if rig.stop and tick == stop_tick:
            teacher.request_stop()
            if student:
                student.request_stop()
        command = teacher.step(*sensors, depth)
        ctrl = teacher.ctrl
        if goals is not None:
            age = (tick - teacher.committed).clamp(0, len(goals[0]) - 1)
            ctrl.last = goals[ctrl.mode, age]
            command = ctrl.last
        frames.append(torch.cat((ctrl.packet[:keep], ctrl.last[:keep]), dim=1).half())
        modes.append(ctrl.mode[:keep].byte())
        masks.append(active[:keep].clone())
        if student:
            proposal = student.step(*sensors, depth)
            command = torch.lerp(command, proposal, fraction)
            ctrl.last = student.ctrl.last = torch.lerp(
                ctrl.last, student.ctrl.last, fraction
            )
        rig.move(command, ~active)
        active &= ~rig.ended(rig.gap())
    mode = torch.stack(modes, 1)
    mask = torch.stack(masks, 1)
    chosen = mode.gather(1, (mask.sum(1) - 1)[:, None])[:, 0].long()
    if rig.jump:
        expected = rows[:keep] % len(TRICKS) + NAMES.index(TRICKS[0])
    else:
        expected = NAMES.index(rig.course.name + "-left") + rows[:keep] % 2
    matched = chosen == expected
    mask &= matched[:, None]
    path.parent.mkdir(exist_ok=True, parents=True)
    torch.save(
        dict(
            signals=torch.stack(frames, 1).cpu(),
            mask=mask.cpu(),
            mode=mode.cpu(),
            options=NAMES,
            seed=seed,
            course=rig.course.name,
            robot=rig.name,
        ),
        path,
    )
    print(
        path,
        int(mask.sum()),
        "packets",
        int(matched.sum()),
        "matching runs",
        flush=True,
    )


def dataset(
    root: Path, device: str, robot: str, *, include_student: bool
) -> dict[str, tuple[torch.Tensor, ...]]:
    """Keep the first fit independent of later student rollouts on a rerun."""
    folders = [root / "experts"]
    if include_student:
        folders.append(root / "mixtures")
    groups = {}
    for course in COURSES:
        entries = []
        paths = [p for folder in folders for p in sorted(folder.glob(f"{course}-*.pt"))]
        for path in paths:
            batch = torch.load(path, map_location="cpu", weights_only=True)
            data, mode, mask = batch["signals"], batch["mode"], batch["mask"]
            if (
                batch["robot"] != robot
                or batch["options"] != NAMES
                or batch["course"] != course
                or data.ndim != 3
                or data.size(2) != READINGS + MOTORS
                or mode.shape != mask.shape
                or mask.shape != data.shape[:2]
                or mask.dtype != torch.bool
                or not mask.any()
                or not torch.isfinite(data[mask]).all()
                or (mode >= len(NAMES)).any()
            ):
                raise ValueError(f"Invalid sensor sequences in {path}")
            entries.append((data.nan_to_num().clamp(-200, 200), mode, mask))
        if entries:
            groups[course] = tuple(
                torch.cat(v).to(device) for v in zip(*entries, strict=True)
            )
    if not groups:
        raise ValueError("Collect demonstrations before fitting the recurrent actor")
    return groups


def imitation_loss(
    model: DirectMotor,
    signals: torch.Tensor,
    intent: torch.Tensor,
    valid: torch.Tensor,
    noise: float,
    derivative: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    x, target = signals.float().split((READINGS, MOTORS), dim=-1)
    if noise:
        x = x.clone()
        x[..., -MOTORS:] += noise * torch.randn_like(target)
    weight = (valid & (intent != WAIT)).float()
    pred, _ = model(x, intent.long())
    error = (pred - target) / model.scale
    denom = weight.sum().clamp_min(1)
    loss = (error.square().mean(-1) * weight).sum() / denom
    if derivative:
        delta = error.diff(dim=1).square().mean(-1)
        loss += derivative * (delta * weight[:, 1:] * weight[:, :-1]).sum() / denom
    mae = ((pred - target).abs().mean(-1) * weight).sum() / denom
    return loss, mae.detach()


def fit(args: argparse.Namespace) -> None:
    state = torch.load(args.teacher, map_location="cpu", weights_only=True)
    if args.resume:
        student = load_policy(args.resume)
        if student.body.name != state["robot"]:
            raise ValueError("Resume from the same platform")
        model = student.actor
    else:
        # An adaptive decoder is a readout of one particular GRU. A new
        # recurrent state (possibly of a different width) needs a fresh fit.
        model = DirectMotor(
            state["actor"]["limits"],
            args.width,
            args.reliance,
            canonical=True,
            columns=min(ADAPTIVE, state["actor"]["option.weight"].size(1)),
        )
        with torch.no_grad():
            model.option.weight[:, 32:].zero_()
    model.train().to(args.device)
    groups = dataset(
        args.data, args.device, state["robot"], include_student=args.resume is not None
    )
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=1e-5,
        fused=args.device.startswith("cuda"),
    )
    schedule = list(groups) + (["big-air"] * 4 if "big-air" in groups else [])
    args.output.mkdir(exist_ok=True, parents=True)
    for step in range(1, args.steps + 1):
        task = schedule[(step - 1) % len(schedule)]
        signals, mode, valid = groups[task]
        idx = torch.randint(len(valid), (args.batch,), device=args.device)
        lr = (
            args.lr
            * min(0.12 + step / 260, 1.0)
            * (0.035 + 0.965 * math.cos(0.5 * math.pi * step / args.steps) ** 1.5)
        )
        opt.param_groups[0]["lr"] = lr
        loss, mae = imitation_loss(
            model, signals[idx], mode[idx], valid[idx], args.noise, args.derivative
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 0.3)
        opt.step()
        if step % 200 == 0 or step == args.steps:
            print(
                step,
                task,
                "MAE mrad",
                round(mae.item() * 1000, 3),
                "loss",
                round(loss.item(), 6),
                flush=True,
            )
        if step % args.save_every == 0 or step == args.steps:
            state.update(
                width=model.width,
                reliance=model.reliance,
                canonical=model.canonical,
                actor=model.state_dict(),
            )
            torch.save(state, args.output / f"model-{step}.pt")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="stage", required=True)
    record = commands.add_parser(
        "collect", help="Generate onboard training data on CUDA"
    )
    train = commands.add_parser(
        "fit", help="Fit a new GRU using the teacher's perception stack"
    )
    for cmd in (record, train):
        cmd.add_argument("teacher", type=Path)
        cmd.add_argument("data", type=Path)
        cmd.add_argument("--seed", type=int, default=6921)
    record.add_argument("--envs", type=int, default=4096)
    record.add_argument("--keep", type=int, default=512)
    record.add_argument("--strength", type=float, default=1.0)
    record.add_argument("--courses", nargs="+", choices=COURSES, default=list(COURSES))
    record.add_argument(
        "--expert",
        nargs=2,
        action="append",
        metavar=("SKILL", "CHECKPOINT"),
        help="Use an optimized instructor, with perception from the input model",
    )
    record.add_argument("--speed", type=float, default=0.0)
    record.add_argument("--stop-tick", type=int, default=STOP_TICK)
    record.add_argument("--position", type=float, default=0.0)
    record.add_argument("--student", type=Path)
    record.add_argument("--blend", type=float, default=0.8)
    train.add_argument("output", type=Path)
    train.add_argument("--resume", type=Path)
    train.add_argument("--device", default="cuda:0")
    train.add_argument("--steps", type=int, default=20000)
    train.add_argument("--save-every", type=int, default=2000)
    train.add_argument("--batch", type=int, default=64)
    train.add_argument("--width", type=int, default=256)
    train.add_argument("--reliance", type=float, default=0.22)
    train.add_argument("--noise", type=float, default=0.012)
    train.add_argument("--lr", type=float, default=0.0018)
    train.add_argument("--derivative", type=float, default=0.15)
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = True
    if args.stage == "fit":
        if (
            min(args.batch, args.width, args.save_every, args.steps, args.lr) <= 0
            or min(args.noise, args.derivative, args.reliance) < 0
        ):
            parser.error(
                "Use positive counts and learning rate, and nonnegative weights"
            )
        fit(args)
        return
    if (
        not 0 <= args.blend <= 1
        or not 0 < args.keep <= args.envs
        or args.keep % 8
        or not 0 <= args.strength <= 2
    ):
        parser.error(
            "Use a blend in [0, 1], noise in [0, 2] and retain a multiple of eight worlds"
        )
    teacher = load_policy(args.teacher, args.envs, "cuda:0")
    student = load_policy(args.student, args.envs, "cuda:0") if args.student else None
    robot = teacher.body.name
    sources = {
        name: Path(path)
        for names, path in (args.expert or [])
        for name in names.split(",")
    }
    folder = args.data / ("mixtures" if student else "experts")
    for task in args.courses:
        rig = Batch(robot, course_for(robot, task), args.envs)
        collect(
            rig,
            teacher,
            student,
            folder / f"{task}-{args.seed}.pt",
            args.seed,
            args.strength,
            args.keep,
            args.blend,
            sources,
            args.position,
            args.speed,
            args.stop_tick,
        )
        del rig
        gc.collect()


if __name__ == "__main__":
    main()
