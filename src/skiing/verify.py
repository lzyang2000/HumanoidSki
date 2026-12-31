"""Check complete runs in MuJoCo and replay sensor packets without a simulator."""

import argparse
import json
from collections.abc import Iterator
from itertools import product
from pathlib import Path

import numpy as np
import torch

from skiing.cli import ROBOTS
from skiing.control import CONTROL_DT, TRICKS
from skiing.course import COURSES, play_noise
from skiing.policy import MODELS, DepthPolicy


def cases(
    course: str, first_seed: int | None
) -> Iterator[tuple[bool, str | None, int | None]]:
    """Pair both starting sides under the same draws for snow, sensors and tricks."""
    sides = (False, True)
    if first_seed is None:
        requests = (*TRICKS, None) if course == "big-air" else (None,)
        choices = (None, 3, 2, 9, 0) if course == "halfpipe" else (None,)
        yield from product(sides, requests, choices)
        return
    yield from product(sides, (None,), range(first_seed, first_seed + 10))
    if course == "big-air":
        yield from product(sides, TRICKS, range(first_seed, first_seed + 5))


def replay(
    driver: DepthPolicy,
    packets: dict[str, np.ndarray],
    *,
    dark_after: float | None = None,
) -> np.ndarray:
    """Supply each camera exposure on arrival, one control period after capture."""
    seed = int(packets["choice_seed"])
    driver.reset(
        packets["stationary"],
        bool(packets["right"]),
        packets["request"],
        on_arrival=True,
        coast=int(packets.get("brake_tick", -1)) >= 0,
        choice_seed=None if seed == -1 else seed,
    )
    samples = zip(*(packets[key] for key in ("q", "dq", "gyro", "accel")), strict=True)
    targets = []
    for tick, sensors in enumerate(samples):
        if tick == int(packets.get("brake_tick", -1)):
            driver.request_stop()
        capture = tick - 1 if tick % 2 else None
        if (
            capture is not None
            and dark_after is not None
            and capture * CONTROL_DT >= dark_after
        ):
            capture = None
        depth = None if capture is None else packets["depth"][capture // 2]
        targets.append(driver.step(*sensors, depth, capture_tick=capture))
    return np.stack(targets)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("robot", choices=ROBOTS)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--output", type=Path, help="Write one JSON report")
    parser.add_argument(
        "--courses",
        nargs="+",
        choices=tuple(COURSES),
        default=tuple(COURSES),
    )
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--replay", type=Path, nargs="+", help="Only check saved NPZ packet logs"
    )
    source.add_argument(
        "--randomized",
        type=int,
        metavar="FIRST_SEED",
        help="Use play noise for ten seeds per side and five per requested jump "
        "(220 runs across all courses). Any failed run returns exit status 1.",
    )
    parser.add_argument(
        "--ablate",
        action="store_true",
        help="Also drop depth after 1.4 seconds and measure the change in commands",
    )
    args = parser.parse_args()
    if args.randomized is not None and not 0 <= args.randomized <= 2**63 - 10:
        parser.error("Use a nonnegative first seed with room for ten 63-bit seeds")
    torch.set_num_threads(1)
    driver = DepthPolicy(args.input or MODELS / f"{args.robot}.pt")
    if driver.policy.body.name != args.robot:
        parser.error("Specify a matching robot and checkpoint")
    if args.replay:
        for path in args.replay:
            with np.load(path, allow_pickle=False) as data:
                predictions = replay(driver, dict(data))
                np.testing.assert_allclose(
                    predictions, data["target"], rtol=0, atol=2e-6
                )
            print(path, driver.choice, len(predictions), "packets matched")
        return

    from skiing.course import course_for
    from skiing.episode import rollout
    from skiing.sim.rig import Rig

    rows = []
    for name in args.courses:
        rig = Rig(args.robot, course_for(args.robot, name, complete=True))
        noise = play_noise(name) if args.randomized is not None else 0.0
        for right, request, seed in cases(name, args.randomized):
            ep = rollout(
                rig,
                driver,
                right=right,
                trick=request,
                choice_seed=seed,
                seed=seed if args.randomized is not None and seed is not None else 0,
                strength=noise,
            )
            row = ep.scores
            row["right"] = right
            target = ep.packets["target"]
            predictions = replay(driver, ep.packets)
            row["replayed_packets"] = len(predictions)
            row["max_replay_error_rad"] = float(abs(predictions - target).max())
            row["replay_matched"] = (
                driver.choice == row["mode"]
                and int(driver.policy.committed[0]) == row["decision_tick"]
                and row["max_replay_error_rad"] <= 2e-6
                and (
                    not rig.course.linked
                    or (
                        ep.track.carve_tick == int(driver.policy.carve_tick[0])
                        and ep.track.brake_tick == int(driver.policy.brake_tick[0])
                    )
                )
            )
            mode = row["mode"]
            if rig.course.pipe:
                wall = driver.policy.wall
                expected = [
                    (row.get(f"{label}_choice"), row.get(f"{label}_decision_tick"))
                    for label in ("first", "second")
                ]
                row["replay_matched"] = (
                    row["replay_matched"]
                    and wall is not None
                    and wall.decisions() == expected
                )
                mode = " + ".join(str(choice) for choice, _ in expected)
            if args.ablate:
                dark = replay(driver, ep.packets, dark_after=1.4)
                row["max_depth_effect_rad"] = float(abs(predictions - dark).max())
                row["mode_after_dropout"] = driver.choice
                if rig.course.pipe and driver.policy.wall is not None:
                    row["second_after_dropout"] = driver.policy.wall.decisions()[1][0]
            rows.append(row)
            ok = row["passed"] and row["replay_matched"]
            print(
                "PASS" if ok else "FAIL",
                name,
                "right" if right else "left",
                row["intent"],
                mode,
                "greedy" if seed is None else f"seed={seed}",
                len(predictions),
                "packets",
                flush=True,
            )
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")
    n = sum(bool(row["passed"] and row["replay_matched"]) for row in rows)
    print(
        f"{n} / {len(rows)} runs passed motion, mechanical and packet checks ({n / len(rows):.1%})"
    )
    if n != len(rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
