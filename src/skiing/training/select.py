"""Select a student or its refined intent rows using independent MuJoCo runs."""

import argparse
import os
import shutil
import statistics
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import lru_cache, partial
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from skiing.control import NAMES, STOP_TICK, TRICKS, WAIT
from skiing.course import COURSES, course_for, play_noise
from skiing.episode import rollout
from skiing.finish import GLIDE, RELEASE
from skiing.metrics import Metrics
from skiing.policy import DepthPolicy
from skiing.sim.rig import Rig
from skiing.training.merge import limit_adduction, merge

type Candidate = tuple[Path, float | None]
type Recovery = tuple[int, int, float]


@lru_cache(maxsize=3)
def _rig(robot: str, course: str, complete: bool, length: float | None) -> Rig:
    # Each worker owns its simulators. rollout resets every world and policy.
    hill = course_for(robot, course, complete=complete)
    return Rig(robot, hill if length is None else replace(hill, pole_length=length))


@lru_cache(maxsize=4)
def _driver(
    candidate: Candidate, test_adduction: float | None = None, *, halfpipe: bool = False
) -> DepthPolicy:
    path, speed = candidate
    driver = DepthPolicy(path)
    if test_adduction is not None:
        limit_adduction(driver.policy.body.name, driver.policy.bounds, test_adduction)
    if speed is not None:
        runout = driver.policy.wall_weights if halfpipe else driver.policy.runout
        if runout is None or "velocity" not in runout:
            raise ValueError(f"Fit the inertial speed model for {path} first")
        runout["threshold"] = torch.tensor(speed)
    return driver


def trial(
    job: tuple[
        Candidate, str, float, int | None, int, float, bool | None, float | None
    ],
    *,
    test_adduction: float | None = None,
) -> Metrics:
    candidate, mode, strength, seed, tick, offset, brake_side, length = job
    name = "big-air" if mode in TRICKS else mode.rsplit("-", 1)[0]
    driver = _driver(candidate, test_adduction, halfpipe=name == "halfpipe")
    rig = _rig(driver.policy.body.name, name, brake_side is not None, length)
    return rollout(
        rig,
        driver,
        right=mode.endswith("-right") if brake_side is None else brake_side,
        trick=mode if mode in TRICKS else None,
        strength=strength,
        seed=seed if seed is not None else 0,
        choice_seed=seed if name == "halfpipe" else None,
        stop_tick=tick,
        offset=offset,
    ).scores


def rank(rows: list[Metrics]) -> tuple[int, int, float, float, float]:
    """Prioritize nominal passes, then consistent skiing on new disturbances."""
    clean = 0
    technique = 0
    total = 0.0
    timing_error = 0.0
    margin = 0.0
    for r in rows:
        if not r["passed"]:
            continue
        total += 2 if r["strength"] == 0.6 else 1
        margin += float(r["min_joint_margin_deg"])
        if r["strength"] or r.get("launch_offset_m", 0):
            continue
        if r["task"] == "hockey-stop" and r["decision_tick"] != STOP_TICK:
            continue
        clean += 1
        if "glide_before_brake_s" in r:
            # Favor short transitions, measured from actual contact and
            # edge release. The policy sees neither event time at inference.
            for key in ("touchdown_to_carve_s", "glide_before_brake_s"):
                error = abs(float(r[key]) - 1.0)
                technique += int(error <= 0.5)
                timing_error += error
        if r["mode"] == "tuck":
            technique += int(float(r["ski_cross_deg"]) > 85)
            technique += int(float(r["cross_at_reach_deg"]) > 80)
            technique += int(float(r["palm_gap_mm"]) < 10)
            technique += int(float(r["reach_s"]) >= 0.20)
        if r["task"] == "downhill":
            technique += int(float(r.get("outside_load_pct", 0)) >= 50)
            technique += int(float(r.get("apex_outside_load_pct", 0)) >= 55)
            technique += int(float(r.get("weakest_apex_pct", 0)) >= 40)
        if r["task"] in ("carving", "slalom", "moguls"):
            technique += int(
                r["pole_plants"] == r["edge_changes"]
                and int(r["pole_plants"])
                >= {"carving": 4, "slalom": 10, "moguls": 8}[str(r["task"])]
            )
        if r["task"] == "moguls":
            technique += int(
                r["line_changes"] == 7
                and float(r["min_crest_offset_m"]) > 0.7
                and float(r["mean_row_shift_m"]) > 0.25
            )
    return clean, technique, total, -timing_error, margin


def runout_rank(rows: list[Metrics]) -> tuple[int, float, int, float, float]:
    """Break ties on nominal landings with randomized stops before timing."""
    clean, technique, total, timing, margin = rank(rows)
    return clean, total, technique, timing, margin


@torch.inference_mode()
def _recovery_trial(job: tuple[Candidate, Recovery, int, float, bool]) -> Metrics:
    candidate, (i, source, blend), seed, noise, right = job
    driver = _driver(candidate)
    head = driver.policy.actor.runout
    if head is None or driver.policy.runout is None:
        raise ValueError("Fit the runout motor before selecting landing responses")
    rig = _rig(driver.policy.body.name, "big-air", True, None)
    # The head stacks its own copy of the checkpoint rows. Restore that copy
    # before returning the cached driver to this worker's next trial.
    learned = driver.policy.runout["joints"]
    row = head.joints[0, i]
    row.copy_(learned[i].lerp(learned[source], blend))
    try:
        return rollout(
            rig, driver, trick=TRICKS[i], strength=noise, seed=seed, right=right
        ).scores
    finally:
        row.copy_(learned[i])


def select_recoveries(
    candidate: Candidate,
    learned: torch.Tensor,
    blends: list[float],
    trials: int,
    seed: int,
    workers: int,
) -> torch.Tensor:
    """Match the learned landing rows to one shared pivot using complete runs."""
    ids = range(len(TRICKS))
    responses = [(i, i, 1.0) for i in ids]
    for i, j in product(ids, repeat=2):
        if torch.equal(learned[i], learned[j]) or any(
            torch.equal(learned[j], learned[k]) for k in range(j)
        ):
            continue
        responses.extend((i, j, value) for value in blends)
    scores: dict[Recovery, list[Metrics]] = defaultdict(list)

    def evaluate(options: list[Recovery], seeds: range, noise: float) -> None:
        jobs = [
            (candidate, option, launch, noise, right)
            for option, launch, right in product(options, seeds, (False, True))
        ]
        for (_, option, *_), row in zip(
            jobs, pool.map(_recovery_trial, jobs), strict=True
        ):
            scores[option].append(row)

    with ProcessPoolExecutor(max_workers=workers) as pool:
        evaluate(responses, range(seed, seed + 1), 0.0)
        eligible = [
            option
            for option, rows in scores.items()
            if all(
                r["passed"] and float(r["glide_before_brake_s"]) <= 2.5 for r in rows
            )
        ]
        # Keep the selection seeds independent of the earlier speed sweep.
        start = seed + 20
        noise = play_noise("big-air")
        evaluate(eligible, range(start, start + trials), noise)
        finalists = {}
        for i in ids:
            options = [k for k in eligible if k[0] == i]
            if options:
                options.sort(key=lambda k: runout_rank(scores[k]), reverse=True)
                finalists[i] = options[:trials]
        evaluate(
            [k for group in finalists.values() for k in group],
            range(start + trials, start + 3 * trials),
            noise,
        )
    result = learned.clone()
    for i, options in finalists.items():
        winner = max(options, key=lambda k: runout_rank(scores[k]))
        _, j, fraction = winner
        result[i] = learned[i].lerp(learned[j], fraction)
        rows = scores[winner]
        print(
            TRICKS[i],
            "recovery",
            TRICKS[j],
            fraction,
            sum(bool(r["passed"]) for r in rows),
            "/",
            len(rows),
            flush=True,
        )
    return result


def release_rank(rows: list[Metrics]) -> tuple[int, int, int, float]:
    """Choose a short, consistent handoff before fitting the wall brake."""
    speeds = [float(r["brake_speed_m_s"]) for r in rows if r["carved"]]
    return (
        sum(
            bool(r["carved"]) and 0 < float(r["glide_before_brake_s"]) < 2 for r in rows
        ),
        sum(bool(r["within_limits"]) for r in rows),
        sum(bool(r["passed"]) for r in rows),
        -statistics.pstdev(speeds) if speeds else -float("inf"),
    )


@torch.inference_mode()
def _release_trial(job: tuple[Path, float, float, bool, int]) -> Metrics:
    path, scale, balance, right, seed = job
    driver = _driver((path, None))
    rig = _rig(driver.policy.body.name, "halfpipe", True, None)
    head = driver.policy.actor.runout
    wall = driver.policy.wall_weights
    assert head is not None and wall is not None
    projection = head.layers[1, RELEASE]
    switch = head.switch[1, GLIDE, 1]
    projection.copy_(wall["projection"][RELEASE] * scale)
    switch.fill_(-balance)
    try:
        return rollout(rig, driver, right=right, choice_seed=seed).scores
    finally:
        projection.copy_(wall["projection"][RELEASE])
        switch.copy_(wall["switch"][GLIDE, 1])


def fit_wall_release(path: Path, output: Path, workers: int) -> None:
    """Refine the learned release strength and balance gate on both walls."""
    state = torch.load(path, weights_only=True, map_location="cpu")
    wall = state.get("wall", {})
    if not {"joints", "projection", "switch", "gestures", "velocity"} <= wall.keys():
        raise ValueError(
            "Calibrate the wall gestures and speed before refining the exit"
        )
    threshold = -float(wall["switch"][GLIDE, 1])
    scales = (1.0, 1.05, 1.10, 1.15, 1.20, 1.25, 1.30)
    readiness = (threshold, 0.60, 0.55, 0.50, 0.45)
    # Before fitting choice values the four draws cover all four aerial pairs.
    jobs = list(product((path,), scales, readiness, (False, True), (3, 2, 9, 0)))
    results: dict[tuple[float, float], list[Metrics]] = defaultdict(list)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for (_, scale, balance, *_), row in zip(
            jobs, pool.map(_release_trial, jobs), strict=True
        ):
            results[scale, balance].append(row)
    best = max(results, key=lambda k: release_rank(results[k]))
    scale, balance = best
    print("Wall exit", scale, balance, release_rank(results[best]), flush=True)
    wall["projection"][RELEASE] *= scale
    wall["switch"][GLIDE, 1] = -balance
    output.parent.mkdir(exist_ok=True, parents=True)
    torch.save(state, output)


def nearby_speeds(
    path: Path, offsets: list[float], *, halfpipe: bool = False
) -> list[float]:
    """Center the search on this student's estimated pivot speed."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    route = state.get("wall" if halfpipe else "runout", {})
    if "threshold" not in route or "velocity" not in route:
        raise ValueError(f"Fit the inertial speed model for {path} first")
    return [float(route["threshold"]) + delta for delta in offsets]


@torch.inference_mode()
def match_landings(
    candidates: list[Path], folder: Path, trials: int, seed: int
) -> list[Path]:
    """Compare the student's own landing responses before ranking its brakes."""
    driver = DepthPolicy(candidates[0])
    head = driver.policy.actor.runout
    if head is None:
        raise ValueError("Fit the runout motor before checking landing responses")
    rig = _rig(driver.policy.body.name, "big-air", True, None)
    learned = head.joints[0].clone()
    ids = range(len(TRICKS))
    noise = play_noise("big-air")

    def reaches_glide(i: int, source: int, level: float, launch: int) -> bool:
        head.joints[0, i].copy_(learned[source])
        episode = rollout(
            rig,
            driver,
            trick=TRICKS[i],
            strength=level,
            seed=launch,
            through_turn="glide",
        )
        r = episode.scores
        motion = driver.policy.finish
        assert motion is not None
        return bool(
            r["selected"] and r["landed"] and r["within_limits"] and motion.gliding[0]
        )

    # A small difference in the distilled targets can grow over several
    # turns. Keep each clean response and retest only missed handoffs.
    chosen = learned.clone()
    for i in ids:
        if reaches_glide(i, i, 0.0, seed):
            continue
        scores = {
            j: sum(
                reaches_glide(i, j, level, seed + k)
                for k, level in product(range(trials), (noise, 2 * noise))
            )
            for j in ids
            if j != i and reaches_glide(i, j, 0.0, seed)
        }
        if not scores:
            raise RuntimeError(f"No clean transition to glide after {TRICKS[i]}")
        winner = max(scores, key=scores.__getitem__)
        chosen[i] = learned[winner]
        print(
            TRICKS[i],
            "recovery",
            TRICKS[winner],
            scores[winner],
            "/",
            2 * trials,
            flush=True,
        )
    if torch.equal(chosen, learned):
        return candidates
    paths = []
    for i, path in enumerate(candidates):
        state = torch.load(path, weights_only=True, map_location="cpu")
        if not torch.equal(state["runout"]["joints"], learned):
            raise ValueError("Brake candidates must share the same runout motor")
        state["runout"]["joints"] = chosen
        paths.append(folder / f"{i}-{path.parent.name}-{path.name}")
        torch.save(state, paths[-1])
    return paths


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("course", choices=("student", "runout", "wall-release", *COURSES))
    p.add_argument("output", type=Path)
    p.add_argument("candidates", type=Path, nargs="+")
    p.add_argument("--seed", type=int, default=64011)
    p.add_argument("--pole-length", type=float)
    p.add_argument(
        "--blend",
        type=float,
        help="Also validate this fraction of each refinement against the first candidate",
    )
    p.add_argument(
        "--test-adduction",
        type=float,
        help="Test H2 candidates with the hip target limit planned for the merged policy",
    )
    p.add_argument("--trials", type=int, default=3, help="Trials per disturbance level")
    p.add_argument(
        "--landing-trials",
        type=int,
        default=0,
        help="Retest missed glides with the other learned landing responses",
    )
    p.add_argument(
        "--play-trials",
        type=int,
        default=0,
        help="Retest tied turning or runout candidates with fresh play seeds on both sides",
    )
    p.add_argument(
        "--recovery-blends",
        type=float,
        nargs="+",
        help="Compare fractions of other learned landing responses after speed selection",
    )
    speed = p.add_mutually_exclusive_group()
    speed.add_argument(
        "--speeds",
        nargs="+",
        type=float,
        help="Select one estimated brake speed (m/s) across all aerials and directions",
    )
    speed.add_argument(
        "--speed-offsets",
        nargs="+",
        type=float,
        help="Search relative to the first candidate's brake threshold, in m/s",
    )
    p.add_argument(
        "--options", nargs="+", choices=TRICKS, help="Evaluate only these jumps"
    )
    p.add_argument(
        "--position",
        type=float,
        default=0.0,
        help="Also validate shorter and longer jump approaches, in metres",
    )
    p.add_argument("--workers", type=int, default=min(12, os.cpu_count() or 1))
    args = p.parse_args()
    if args.pole_length is not None and (
        args.course != "moguls" or not 0 < args.pole_length < 2
    ):
        p.error("Use a pole length between zero and two metres for moguls")
    if args.trials < 0 or args.workers <= 0:
        p.error("Use a positive worker count and nonnegative trial count")
    linked = args.course in ("runout", "halfpipe")
    if args.landing_trials < 0 or (
        args.landing_trials and (args.course != "runout" or args.blend is not None)
    ):
        p.error("Use nonnegative --landing-trials on unblended runout candidates")
    if args.play_trials < 0 or (
        args.play_trials and not linked and args.course not in ("carving", "slalom")
    ):
        p.error("Use nonnegative --play-trials for carving, slalom or the runout")
    if (args.options or args.position) and args.course not in ("big-air", "runout"):
        p.error("Jump options and approach variations require big-air")
    if args.speed_offsets:
        if not linked:
            p.error("Use --speed-offsets on the runout")
        args.speeds = nearby_speeds(
            args.candidates[0], args.speed_offsets, halfpipe=args.course == "halfpipe"
        )
    if args.speeds and (not linked or not all(3 < v < 15 for v in args.speeds)):
        p.error("Use speeds between 3 and 15 m/s on the runout")
    if args.recovery_blends and (
        args.course != "runout"
        or not args.speeds
        or not args.play_trials
        or args.options
        or not all(0 < v <= 1 for v in args.recovery_blends)
    ):
        p.error(
            "Use recovery fractions in (0, 1] with a full runout speed search and --play-trials"
        )
    if not 0 <= args.position <= 6:
        p.error("Use a launch variation between zero and six metres")
    torch.set_num_threads(1)
    if args.course == "wall-release":
        if len(args.candidates) != 1 or args.blend is not None:
            p.error("Fit a wall release on a single calibrated halfpipe rider")
        fit_wall_release(args.candidates[0], args.output, args.workers)
        return
    if args.landing_trials:
        with TemporaryDirectory(prefix="ski-landings-") as folder:
            args.candidates = match_landings(
                args.candidates, Path(folder), args.landing_trials, args.seed
            )
            select(args)
        return
    if args.blend is None:
        select(args)
        return
    if (
        linked
        or args.course == "student"
        or len(args.candidates) < 2
        or not 0 < args.blend < 1
    ):
        p.error(
            "Blend a base intent with its refinements using a fraction between zero and one"
        )
    # Keep the original candidates too. A stronger pivot can destabilize
    # the stationary hold, even when it improves the training score.
    base, *refinements = args.candidates
    with TemporaryDirectory(prefix="ski-selection-") as folder:
        for i, path in enumerate(refinements):
            mixed = Path(folder) / f"{i}-{path.stem}-mix-{args.blend}.pt"
            merge(base, mixed, [(args.course, path)], intent_mix=args.blend)
            args.candidates.append(mixed)
        select(args)


def select(args: argparse.Namespace) -> None:
    """Validate each intent in native simulation and export the winning weights."""
    modes = args.options or [
        name
        for i, name in enumerate(NAMES)
        if i != WAIT
        and (
            args.course == "student"
            or name.startswith(args.course + "-")
            or (args.course in ("big-air", "runout") and name in TRICKS)
        )
    ]
    wall = args.course == "halfpipe"
    conditions: list[tuple[float, int | None, int, float]] = [
        (0.0, args.seed, STOP_TICK, 0.0)
    ]
    levels = (0.6, 1.0, 2.0)
    if wall:
        # Check the greedy choice and four independent draws covering the
        # wall pairs. The skier still makes each decision from sensor data.
        modes = ["halfpipe"]
        conditions = [(0.0, seed, STOP_TICK, 0.0) for seed in (None, 64, 51, 97, 78)]
        noise = play_noise("halfpipe")
        levels = (noise, 2 * noise)
    if args.course == "hockey-stop":
        conditions.extend((0.0, args.seed, tick, 0.0) for tick in (5, 10, 30, 35, 45))
    for i, level in product(range(args.trials), levels):
        tick = (STOP_TICK, 10, 30, 15, 25, 5, 35)[i % 7]
        conditions.append((level, args.seed + i, tick, 0.0))
    if args.course == "moguls" or args.test_adduction is not None:
        # The final grip or hip limit can shift a ski onto a bump, or
        # change the landing. Include play conditions in the transfer test.
        play = play_noise(args.course)
        for i, level in product(range(2 * args.trials), (play, 2 * play)):
            conditions.append((level, args.seed + args.trials + i, STOP_TICK, 0.0))
    if args.position:
        for i, fraction in enumerate((-1, -2 / 3, -1 / 3, 1 / 3, 2 / 3, 1)):
            for level in (0.0, 0.6, 1.0):
                conditions.append(
                    (
                        level,
                        args.seed + args.trials + i,
                        STOP_TICK,
                        args.position * fraction,
                    )
                )
    # A shared post-landing controller must handle both pivot directions and
    # every legal approach. Select one intact checkpoint for the whole set.
    sides = (False, True) if wall or args.course == "runout" else (None,)
    candidates = list(product(args.candidates, args.speeds or [None]))
    jobs = [
        (candidate, name, *condition, side, args.pole_length)
        for candidate, name, condition, side in product(
            candidates, modes, conditions, sides
        )
    ]
    # Left and right use the same learned row on mirrored courses.
    scores: dict[str, dict[Candidate, list[Metrics]]] = defaultdict(
        lambda: defaultdict(list)
    )
    with ProcessPoolExecutor(max_workers=min(len(jobs), args.workers)) as pool:
        evaluate = partial(trial, test_adduction=args.test_adduction)
        for (candidate, name, *_), row in zip(
            jobs, pool.map(evaluate, jobs), strict=True
        ):
            group = (
                name
                if args.course in ("big-air", "moguls", "downhill")
                else args.course
            )
            scores[group][candidate].append(row)
        if args.play_trials:
            # Only candidates tied for the most nominal passes can win.
            results = scores[args.course]
            best = max(rank(rows)[0] for rows in results.values())
            finalists = [c for c in results if rank(results[c])[0] == best]
            noise = play_noise("big-air" if args.course == "runout" else args.course)
            seeds = range(
                args.seed + args.trials + 1,
                args.seed + args.trials + 1 + args.play_trials,
            )
            repeats = [
                (c, name, noise, seed, STOP_TICK, 0.0, side, None)
                for c, name, seed, side in product(finalists, modes, seeds, sides)
            ]
            for (candidate, *_), row in zip(
                repeats, pool.map(evaluate, repeats), strict=True
            ):
                results[candidate].append(row)
    score = runout_rank if args.play_trials else rank
    winners = []
    for key, results in scores.items():
        path, speed = max(results, key=lambda k: score(results[k]))
        rows = results[path, speed]
        print(
            key, path, sum(bool(r["passed"]) for r in rows), "/", len(rows), flush=True
        )
        if speed is not None:
            print("Brake threshold (m/s)", speed, flush=True)
            state = torch.load(path, weights_only=True, map_location="cpu")
            state["wall" if wall else "runout"]["threshold"] = torch.tensor(speed)
            if args.recovery_blends:
                state["runout"]["joints"] = select_recoveries(
                    (path, speed),
                    state["runout"]["joints"],
                    args.recovery_blends,
                    args.play_trials,
                    args.seed,
                    args.workers,
                )
            args.output.parent.mkdir(exist_ok=True, parents=True)
            torch.save(state, args.output)
            return
        winners.append((key, path))
    args.output.parent.mkdir(exist_ok=True, parents=True)
    if args.course in ("student", "runout", "halfpipe"):
        shutil.copyfile(winners[0][1], args.output)
    else:
        merge(args.candidates[0], args.output, winners)


if __name__ == "__main__":
    main()
