"""Train, evaluate and play recurrent depth-conditioned skiing policies."""

import argparse
import json
import os
import random
import secrets
import sys
from dataclasses import dataclass
from pathlib import Path

from skiing.control import STOP_TICK, TRICKS
from skiing.course import COURSES, STOP, play_noise

PLAY_COURSES = tuple(name for name in COURSES if name != STOP.name)
ROBOTS = ("g1", "t2", "h2")


@dataclass(frozen=True)
class Plan:
    robot: str
    course: str
    right: bool
    seed: int


def plan(
    seed: int,
    robot: str | None = None,
    course: str | None = None,
    side: str | None = None,
) -> Plan:
    """Sample only the environment and opening side. The actor picks the jump."""
    rng = random.Random(seed)
    platform = rng.choice(ROBOTS)
    hill = rng.choice((*PLAY_COURSES, "big-air", "big-air"))
    right = bool(rng.getrandbits(1))
    return Plan(
        robot or platform,
        course or hill,
        right if side is None else side == "right",
        seed,
    )


def play(argv: list[str]) -> None:
    from skiing.render import CAMERAS

    parser = argparse.ArgumentParser(
        prog="ski play",
        description="Sample a new skier, slope, direction and weathered snow on each run.",
    )
    parser.add_argument("robot", nargs="?", choices=ROBOTS)
    parser.add_argument("--course", choices=tuple(COURSES))
    parser.add_argument(
        "--trick", choices=TRICKS, help="Optional one-hot request on a jump"
    )
    parser.add_argument("--side", choices=("left", "right"))
    parser.add_argument("--seed", type=int, help="Repeat a specific run")
    parser.add_argument(
        "--greedy",
        action="store_true",
        help="Disable random sampling of tricks on jumps and halfpipe walls",
    )
    parser.add_argument(
        "--noise",
        type=float,
        help="Disturbance strength in [0, 2]. Defaults depend on the course.",
    )
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument(
        "--stop-tick",
        type=int,
        default=STOP_TICK,
        help="Send the hockey stop request after this many 20 ms steps on the braking course",
    )
    parser.add_argument(
        "--input", type=Path, help="Override the checkpoint for a specified robot"
    )
    parser.add_argument("--camera", choices=CAMERAS, default="drone")
    parser.add_argument(
        "--show-depth",
        action="store_true",
        help="Show the 25 Hz depth feed and the current decision",
    )
    parser.add_argument(
        "--highlights",
        action="store_true",
        help="Trim playback and video exports one second after the skis settle",
    )
    parser.add_argument(
        "--offset",
        type=float,
        default=0.0,
        help="Launch offset in metres, forward on big air or left on the ground",
    )
    parser.add_argument(
        "--speed", type=float, help="Set nominal entry speed in m/s before noise"
    )
    parser.add_argument(
        "--video", type=Path, help="Render a 50 fps MP4 instead of opening a window"
    )
    parser.add_argument(
        "--height", type=int, choices=(360, 540, 720, 1080), default=720
    )
    parser.add_argument(
        "--headless", action="store_true", help="Print results without opening a window"
    )
    parser.add_argument(
        "--log", type=Path, help="Save metrics and sensor packets in this directory"
    )
    args = parser.parse_args(argv)
    if args.trick and args.course not in (None, "big-air"):
        parser.error("--trick requires big-air")
    if args.input and not args.robot:
        parser.error("Specify a robot for --input")
    if (
        args.runs < 1
        or (args.noise is not None and not 0 <= args.noise <= 2)
        or (args.seed is not None and not 0 <= args.seed <= 2**63 - args.runs)
    ):
        parser.error(
            "Use a positive run count, a nonnegative 63-bit seed and noise from 0 to 2"
        )
    if args.video and args.video.suffix.lower() != ".mp4":
        parser.error("--video requires an MP4 path")
    import torch

    from skiing.course import course_for
    from skiing.episode import rollout
    from skiing.policy import MODELS, DepthPolicy
    from skiing.render import render, view_run
    from skiing.sim.rig import Rig

    torch.set_num_threads(1)
    seed = args.seed if args.seed is not None else secrets.randbits(62)
    for i in range(args.runs):
        pick = plan(
            seed + i, args.robot, "big-air" if args.trick else args.course, args.side
        )
        print(
            f"Run {i + 1}   {pick.robot.upper()}   {pick.course}   seed {pick.seed}",
            flush=True,
        )
        driver = DepthPolicy(args.input or MODELS / f"{pick.robot}.pt")
        rig = Rig(
            pick.robot,
            course_for(pick.robot, pick.course, complete=True),
            scenic=bool(args.video or not args.headless),
        )
        noise = play_noise(pick.course) if args.noise is None else args.noise
        episode = rollout(
            rig,
            driver,
            right=pick.right,
            trick=args.trick,
            seed=pick.seed,
            strength=noise,
            offset=args.offset,
            speed=args.speed,
            stop_tick=args.stop_tick,
            choice_seed=None if args.greedy else pick.seed,
        )
        row = episode.scores
        print(
            f"{row['mode']}   {row['duration_s']} s   {float(row['peak_speed_kmh']):.1f} km/h   "
            f"finished {row['finished']}   technique {row['success']}   limits {row['within_limits']}   pass {row['passed']}",
            flush=True,
        )
        if "first_air_s" in row:
            print(
                f"Wall 1   {row['first_choice']}   {row['first_air_s']} s airborne   "
                f"Wall 2   {row['second_choice']}   {row['second_air_s']} s airborne",
                flush=True,
            )
        if "brake_speed_m_s" in row:
            if "glide_before_brake_s" in row:
                print(
                    f"Touchdown to carve command {row['touchdown_to_carve_s']} s   "
                    f"first edge {row['first_edge_s']} s after landing   "
                    f"last edge to brake {row['glide_before_brake_s']} s",
                    flush=True,
                )
            print(
                f"{row['runout_turns']} runout turns   "
                f"{row['carve_speed_m_s']} to {row['brake_speed_m_s']} m/s   "
                f"hockey stop {row['stopped']}   "
                f"{row['settled_travel_mm']} mm movement over the final two seconds",
                flush=True,
            )
        if args.log:
            args.log.mkdir(exist_ok=True, parents=True)
            stem = args.log / f"{pick.robot}-{pick.course}-{pick.seed}"
            stem.with_suffix(".json").write_text(
                json.dumps(row, indent=2, allow_nan=False) + "\n"
            )
            episode.save(stem.with_suffix(".npz"))
        if args.video:
            path = args.video
            if args.runs > 1:
                path = path.with_name(
                    f"{path.stem}-{i + 1:03d}-{pick.robot}-{pick.course}.mp4"
                )
            render(
                rig,
                episode,
                path,
                args.camera,
                args.height,
                show_depth=args.show_depth,
                highlights=args.highlights,
            )
            print(path, flush=True)
        elif not args.headless:
            if not os.environ.get("DISPLAY") and not sys.platform.startswith(
                ("win", "darwin")
            ):
                print("No display detected. Use --video for an MP4.")
            elif not view_run(
                rig,
                episode,
                args.camera,
                show_depth=args.show_depth,
                highlights=args.highlights,
            ):
                return


def main() -> None:
    parser = argparse.ArgumentParser(prog="ski", description=__doc__)
    parser.add_argument(
        "command",
        choices=("play", "train", "evaluate", "calibrate", "distill", "verify"),
    )
    cmd = parser.parse_args(sys.argv[1:2]).command
    if cmd == "play":
        if sys.platform.startswith("linux") and any(
            arg.partition("=")[0] == "--video" for arg in sys.argv[2:]
        ):
            os.environ.setdefault("MUJOCO_GL", "egl")
        play(sys.argv[2:])
        return
    from importlib import import_module

    module = {
        "verify": "verify",
        "train": "training.optimize",
        "evaluate": "evaluation",
        "distill": "training.distill",
        "calibrate": "training.calibrate",
    }[cmd]
    sys.argv = [f"ski {cmd}", *sys.argv[2:]]
    import_module(f"skiing.{module}").main()


if __name__ == "__main__":
    main()
