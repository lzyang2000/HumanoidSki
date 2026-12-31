"""Refine pole placement on the measured turns of the native MuJoCo model."""

import argparse
import math
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from skiing.control import NAMES
from skiing.course import course_for
from skiing.episode import rollout
from skiing.metrics import pole_plants, turns
from skiing.motor import FEEDBACK, INTENT, TRACKING
from skiing.policy import DepthPolicy
from skiing.sim.rig import Rig
from skiing.training.search import Search


@lru_cache(maxsize=1)
def setup(path: Path, length: float) -> tuple[DepthPolicy, Rig]:
    driver = DepthPolicy(path)
    name = driver.policy.body.name
    return driver, Rig(name, replace(course_for(name, "moguls"), pole_length=length))


@torch.inference_mode()
def trial(
    job: tuple[Path, str, np.ndarray, int, float, float, str],
) -> tuple[float, ...]:
    path, option, gains, seed, strength, length, phase = job
    driver, rig = setup(path, length)
    row = driver.policy.actor.option.weight[NAMES.index(option)]
    row[INTENT + FEEDBACK : TRACKING].copy_(torch.from_numpy(gains))
    ep = rollout(
        rig, driver, right=option.endswith("-right"), strength=strength, seed=seed
    )
    r = ep.track
    score = ep.scores
    if not score["finished"]:
        return 140.0 - r.time[-1], 0, 0, 0, 0
    changes, hits = pole_plants(r, turns(r).mean_edge)
    # Score near misses too. The tip must touch outboard of the ski and
    # release in time for the next turn.
    axis = r.skis[:, :, :, 0]
    diff = r.tips - r.bindings
    forward = (axis * diff).sum(2)
    out = (np.cross([0.0, 0.0, 1.0], axis) * diff).sum(2) * [1, -1]
    gap = r.tips[:, :, 2] - r.course.snow(r.tips[:, :, 0], r.tips[:, :, 1])[0]
    start = phase == "reach"
    proximity = (
        np.maximum(0.08 - out, 0)
        + np.maximum(-0.31 - forward, 0)
        + np.maximum(gap + (0.018 if start else 0.010), 0)
    )
    miss = []
    radius = 11 if start else 12
    for i, side in changes:
        window = np.arange(max(0, i - radius), min(i + radius + 1, len(r.time)))
        miss.append(
            (
                proximity[window, side]
                + abs(window - i) * (0.0015 if start else 0.0026)
            ).min()
        )
    left, right = int(score["left_plants"]), int(score["right_plants"])
    penalty = sum(max(0, 4 - k) for k in (left, right))
    lost = len(changes) - len(hits)
    extra = int(score["pole_contacts"]) - len(hits)
    # Once the pole reaches the snow, optimize contact timing while
    # retaining knee travel and clearance on the new grip length.
    if phase == "finish":
        balance = (
            4.0 * (not score["passed"])
            + 0.54 * min(15.0, float(score["deepest_self_contact_mm"]))
            + 1.55 * max(0, 12.4 - float(score["knee_travel_deg"]))
            + 0.87 * max(0, 6.0 - float(score["crest_knee_flexion_deg"]))
        )
    else:
        balance = 12 * (not score["passed"])
    loss = (
        balance
        + 4 * (int(score["line_changes"]) != 7)
        + 15 * max(0, 0.76 - float(score["min_crest_offset_m"]))
        + 12 * max(0, 0.3 - float(score["mean_row_shift_m"]))
        + 0.4 * max(0, 1.15 - float(score["min_joint_margin_deg"]))
        + 0.48 * max(0, 8 - int(score["linked_turns"]))
        + {"reach": 1.2, "timing": 0.98, "finish": 0.68}[phase] * penalty
        + 0.65 * lost
        + 0.17 * extra
        + {"reach": 8, "timing": 22, "finish": 32}[phase] * sum(miss)
        + {"reach": 10, "timing": 24, "finish": 46}[phase] * max(miss, default=0.65)
        + 4 * float(score["plant_timing_mae_s"])
    )
    return loss, left, right, len(changes), int(score["passed"])


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument(
        "--option", choices=["moguls-left", "moguls-right"], default="moguls-right"
    )
    p.add_argument("--phase", choices=("reach", "timing", "finish"), required=True)
    p.add_argument("--pole-length", type=float, required=True)
    p.add_argument("--seed", type=int, default=82217)
    p.add_argument("--groups", type=int, default=36)
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--steps", type=int, default=48)
    p.add_argument("--sigma", type=float, default=0.054)
    p.add_argument("--strength", type=float, default=0.0)
    p.add_argument("--arm", choices=["left", "right", "both"], default="left")
    args = p.parse_args()
    if (
        args.groups < 16
        or args.groups % 2
        or args.steps <= 0
        or args.workers <= 0
        or not 0 < args.pole_length < 2
        or args.sigma <= 0
        or not 0 <= args.strength <= 2
    ):
        p.error("Use an even group count of at least 16 and a positive search schedule")
    torch.set_num_threads(1)
    state = torch.load(args.input, map_location="cpu", weights_only=True)
    row = state["actor"]["option.weight"][NAMES.index(args.option)]
    if row.numel() < TRACKING:
        p.error("Train arm feedback before refining pole placement")
    base = row[INTENT + FEEDBACK : TRACKING].clone()
    channels = torch.arange(base.numel())
    if args.arm != "both":
        channels = channels[(channels % 14 < 7) == (args.arm == "left")]
    search = Search(1, args.groups, len(channels), args.seed, "cpu", 6)
    args.output.mkdir(exist_ok=True, parents=True)
    best = math.inf
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for step in range(args.steps):
            sigma = args.sigma * (
                0.12 + 0.88 * math.cos(0.5 * math.pi * step / args.steps) ** 2
            )
            changes = search.propose(sigma)[0]
            table = base.repeat(args.groups, 1)
            table[:, channels] += changes
            noise = 0.0 if step % 2 == 0 or step + 1 == args.steps else args.strength
            rows = list(
                pool.map(
                    trial,
                    [
                        (
                            args.input,
                            args.option,
                            z,
                            args.seed + step,
                            noise,
                            args.pole_length,
                            args.phase,
                        )
                        for z in table.numpy()
                    ],
                )
            )
            loss = torch.tensor([x[0] for x in rows]) + 0.25 * changes.square().sum(1)
            win = int(loss.argmin())
            print(
                step + 1,
                noise,
                tuple(round(float(v), 3) for v in rows[win]),
                round(float(loss[win]), 4),
                flush=True,
            )
            if not noise and loss[win] < best:
                best = float(loss[win])
                row[INTENT + FEEDBACK : TRACKING] = table[win]
                torch.save(state, args.output / "best.pt")
            if (step + 1) % 8 == 0 or step + 1 == args.steps:
                row[INTENT + FEEDBACK : TRACKING] = table[win]
                torch.save(state, args.output / f"model-{step + 1}.pt")
            search.update(loss[None], sigma)
            search.mean[0].lerp_(
                changes[win],
                {"reach": 0.61, "timing": 0.42, "finish": 0.48}[args.phase],
            )


if __name__ == "__main__":
    main()
