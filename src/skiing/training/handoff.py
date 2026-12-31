"""Check transitions from each landing to the next pair of turns in native MuJoCo."""

import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache, partial
from itertools import product
from pathlib import Path
from typing import Literal

import torch

from skiing.control import TRICKS
from skiing.course import course_for, play_noise
from skiing.episode import rollout
from skiing.policy import DepthPolicy
from skiing.sim.rig import Rig

type Response = int | tuple[Path, float]


@lru_cache(maxsize=12)
def _recovery(path: Path) -> tuple[torch.Tensor, torch.Tensor]:
    state = torch.load(path, weights_only=True, map_location="cpu")
    return state["runout"]["landing"], state["runout"]["recovery"]


def response(
    landing: torch.Tensor, gains: torch.Tensor, trick: int, source: Response
) -> torch.Tensor:
    """Use another learned damping response without changing the contact detector."""
    if isinstance(source, int):
        return gains[source]
    path, blend = source
    detector, other = _recovery(path)
    if not torch.equal(detector, landing) or other.shape != gains.shape:
        raise ValueError(
            f"Expected the same landing detector and gain layout in {path}"
        )
    return torch.lerp(gains[trick], other[trick], blend)


@lru_cache(maxsize=2)
def _setup(path: Path) -> tuple[DepthPolicy, Rig, torch.Tensor]:
    driver = DepthPolicy(path)
    route = driver.policy.runout
    if route is None or "steer" not in route or "recovery" not in route:
        raise ValueError("Train landing recovery and the first turns before selection")
    rig = Rig(
        driver.policy.body.name,
        course_for(driver.policy.body.name, "big-air", complete=True),
    )
    return driver, rig, route["recovery"].clone()


@torch.inference_mode()
def trial(
    job: tuple[Path, int, Response, float, int], *, turn: int | Literal["glide"] = 2
) -> tuple[bool, float, float]:
    path, trick, source, noise, seed = job
    driver, rig, gains = _setup(path)
    route = driver.policy.runout
    assert route is not None
    if turn == "glide":
        if "release" not in route:
            raise ValueError("Train the edge release before selecting the glide")
        # Enable the normal balance detector before the brake has been fit.
        # The trial ends on the first glide sample, before a pivot is possible.
        if "brake" not in route:
            route["brake"] = torch.zeros_like(driver.policy.actor.option.weight[0])
    # Each trick keeps its own flight and landing detector. Only the damping
    # response after that detector fires can be shared across landings.
    route["recovery"][trick] = response(route["landing"], gains, trick, source)
    ep = rollout(
        rig, driver, trick=TRICKS[trick], strength=noise, seed=seed, through_turn=turn
    )
    r = ep.scores
    steering = driver.policy.steering
    assert steering is not None
    reached = steering.gliding[0] if turn == "glide" else steering.turn[0] == turn
    clean = bool(
        r["selected"]
        and r["landed"]
        and r["within_limits"]
        and reached
        and float(r["end_x_m"]) > 60
    )
    return clean, float(r["min_joint_margin_deg"]), float(r["exit_speed_kmh"]) / 3.6


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--alternates", nargs="+", type=Path, default=[])
    p.add_argument(
        "--recoveries",
        nargs="+",
        type=Path,
        default=[],
        help="Retest missed turns with earlier landing recovery checkpoints",
    )
    p.add_argument("--blend", nargs="+", type=float, default=[1.0])
    handoff = p.add_mutually_exclusive_group()
    handoff.add_argument("--turn", type=int, default=2)
    handoff.add_argument(
        "--glide",
        dest="turn",
        action="store_const",
        const="glide",
        help="Check the first balanced glide after the last turn",
    )
    p.add_argument(
        "--exit-speed",
        type=float,
        help="Preferred speed at the last edge change in m/s",
    )
    p.add_argument("--workers", type=int, default=min(12, os.cpu_count() or 1))
    p.add_argument("--trials", type=int, default=3)
    p.add_argument("--seed", type=int, default=94803)
    args = p.parse_args()
    if (
        args.workers <= 0
        or args.trials < 0
        or (args.turn != "glide" and (args.turn < 2 or args.turn % 2))
    ):
        p.error(
            "Use a positive worker count, nonnegative trial count and complete pairs of turns"
        )
    if args.exit_speed is not None and not 5 < args.exit_speed < 18:
        p.error("Use an exit speed between 5 and 18 m/s")
    if not all(0 < weight <= 1 for weight in args.blend):
        p.error("Blend recovery gains with weights in (0, 1]")
    torch.set_num_threads(1)
    ids = range(len(TRICKS))
    noise = play_noise("big-air")
    conditions = [(0.0, args.seed)] + [
        (level, args.seed + i)
        for i, level in product(range(args.trials), (noise, 2 * noise))
    ]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:

        def evaluate(
            path: Path, pairs: list[tuple[int, Response]]
        ) -> dict[tuple[int, Response], tuple[bool, int, float, float]]:
            jobs = [
                (path, i, j, s, seed)
                for (i, j), (s, seed) in product(pairs, conditions)
            ]
            results = pool.map(partial(trial, turn=args.turn), jobs)
            scores = {}
            for pair in pairs:
                rows = [next(results) for _ in conditions]
                scores[pair] = (
                    rows[0][0],
                    sum(ok for ok, _, _ in rows),
                    -max(abs(v - args.exit_speed) for _, _, v in rows)
                    if args.exit_speed
                    else 0.0,
                    min(m for _, m, _ in rows),
                )
            return scores

        # The same steering must work for every landing. Break ties on the
        # worst speed error so one fast approach cannot spoil the pivot.
        candidates = {}
        for path in [args.input, *args.alternates]:
            values = evaluate(path, [(i, i) for i in ids])
            clean, passes, speed, margin = zip(*values.values(), strict=True)
            key = sum(clean), sum(passes), min(speed), min(margin)
            print("Steering", path, *key, flush=True)
            candidates[path] = key, values
        winner = max(candidates, key=lambda path: candidates[path][0])
        print("Selected", winner, flush=True)
        scores = candidates[winner][1]
        missing = [i for i in ids if scores[i, i][1] < len(conditions)]
        if missing:
            responses: list[Response] = [*ids, *product(args.recoveries, args.blend)]
            scores.update(
                evaluate(winner, [(i, j) for i in missing for j in responses if j != i])
            )
    state = torch.load(winner, weights_only=True, map_location="cpu")
    gains = state["runout"]["recovery"].clone()
    for i, trick in enumerate(TRICKS):
        _, source = max(
            (pair for pair in scores if pair[0] == i), key=scores.__getitem__
        )
        nominal, passed, _, _ = scores[i, source]
        name = (
            TRICKS[source] if isinstance(source, int) else f"{source[0]} x {source[1]}"
        )
        print(trick, "recovery", name, passed, "/", len(conditions), flush=True)
        if not nominal:
            raise RuntimeError(f"No clean transition to the next turns after {trick}")
        state["runout"]["recovery"][i] = response(
            state["runout"]["landing"], gains, i, source
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, args.output)


if __name__ == "__main__":
    main()
