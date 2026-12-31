"""Distill independently selectable wall tricks into the same recurrent state."""

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from skiing.control import MOTORS
from skiing.course import course_for
from skiing.policy import load_policy
from skiing.sim.rig import Rig
from skiing.training.aerials import alternatives
from skiing.training.rider import (
    collect,
    demonstrate,
    detectors,
    events,
    observe,
    ridge,
)
from skiing.wall import WallRide


def record_variants(
    path: Path, poses: torch.Tensor, seed: int, noise: float = 0.0
) -> tuple[torch.Tensor, torch.Tensor] | None:
    actor = load_policy(path, 2 * len(poses))
    w = actor.wall_weights
    if w is None:
        raise ValueError("Train the two wall transitions first")
    body = actor.body
    course = course_for(body.name, "halfpipe")
    rigs = (
        Rig(body.name, course),
        Rig(body.name, replace(course, entry_angle=-course.entry_angle)),
    )
    rest = torch.tensor(np.stack([r.rest for r in rigs]), dtype=torch.float32).repeat(
        len(poses), 1
    )
    right = torch.arange(actor.count) % 2 == 1
    motor = actor.actor
    target = poses - motor.base
    other = (
        target.index_select(-1, motor.flip_index[:MOTORS]) * motor.flip_sign[:MOTORS]
    )
    raw = motor.base + torch.stack((target, other), 1).flatten(0, 1)
    commands = body.joints(raw).clamp(*w["limits"].T)
    samples = [
        demonstrate(rigs[i % 2], command, seed, noise)
        for i, command in enumerate(commands)
    ]
    if any(len(sample[0]) != len(poses[0]) for sample in samples):
        if noise:
            return None
        raise ValueError("A trick did not complete the crossing and second landing")
    x, _ = observe(actor, samples, raw.transpose(0, 1), rest, right)
    return x, target.transpose(0, 1)


def center_events(
    weights: dict[str, torch.Tensor], x: torch.Tensor, transitions: list[int]
) -> None:
    """Separate the first positive observation from every earlier one on both walls."""
    detect = weights["detect"]
    scores = (x @ weights["project"]).tanh() @ detect[:-1] + detect[-1]
    start = 0
    for i, tick in enumerate(transitions):
        # A contact detector fires once. Scores after it fires cannot
        # compensate for a missed or premature transition.
        early = scores[start:tick, :, i].max()
        contact = scores[tick, :, i].min()
        if early < contact:
            detect[-1, i] -= (contact + early) / 2
        start = tick + 1


def train_options(
    w: dict[str, torch.Tensor],
    x: torch.Tensor,
    target: torch.Tensor,
    history: torch.Tensor,
    transitions: list[int],
    seed: int,
    *,
    paired: bool = False,
) -> None:
    """Fit two gated corrections to the base motor readout, sharing the detectors."""
    labels = torch.cat((x, history), 1)
    w.update(detectors(labels, transitions, seed))
    if paired:
        center_events(w, labels, transitions)
    # Teach the skier to assess each wall while the lip is still visible.
    decision = [transitions[0] - 19, transitions[3] - 24]
    w["approach"] = detectors(labels, decision, seed)["detect"]
    student = WallRide(w, torch.arange(x.size(1)) % 2 == 1)
    states, phases = [], []
    for packet in x:
        states.append(student.update(packet))
        phases.append(student.phase)
    features = torch.stack(states)
    stages = torch.stack(phases)
    gestures = []
    # The motor reflection is exact. Fit on separate left-side variations
    # so the second action does not require any particular first action.
    width = 2 * w["drive"].size(1)
    for i, (start, end) in enumerate(((1, 4), (4, 6))):
        variant = 1 << i
        phase = stages[:, 2 * variant]
        mask = (phase >= start) & (phase < end)
        h = features[mask, 2 * variant]
        residual = target[mask, variant] - (h @ w["readout"]) @ w["motor"]
        design = h.clone()
        design[:, width:] *= 0.0005
        delta = ridge(design, residual, 1.0e-7)
        delta[width:] *= 0.0005
        error = (residual - h @ delta).abs().max()
        print("motor error", i, float(error), flush=True)
        if not torch.isfinite(error) or error > 0.001:
            raise ValueError("The recurrent motor could not reproduce an aerial")
        gestures.append(delta)
    w["gestures"] = torch.stack(gestures)
    w["mean"] = x.new_zeros(2, x.size(-1))
    w["scale"] = torch.ones_like(w["mean"])
    w["choice"] = x.new_zeros(2, x.size(-1) + 1, 2)


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("expert", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--transition", type=int, default=293)
    parser.add_argument("--noise", type=float, default=0.025)
    parser.add_argument("--seed", type=int, default=112937)
    parser.add_argument(
        "--paired",
        choices=("crossing", "both"),
        help="Match both entry directions on the crossing or on both flights",
    )
    parser.add_argument(
        "--refit-landings",
        action="store_true",
        help="Calibrate the second landing and release detectors on disturbed aerials",
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    src = torch.load(args.expert, weights_only=True, map_location="cpu")
    checkpoint = torch.load(args.input, weights_only=True, map_location="cpu")
    robot = checkpoint["robot"]
    if "wall" not in checkpoint or not 0 < args.transition < len(src):
        parser.error("Choose a wall expert with both landings and a trained rider")
    if not 0 <= args.noise <= 1 or args.workers < 1:
        parser.error("Use a positive worker count and noise from 0 to 1")
    teacher = src[: args.transition + 1]
    history, metrics, _ = collect(args.input, teacher, args.seed, args.noise)
    times = events(metrics)
    rig = Rig(robot, course_for(robot, "halfpipe"))
    poses = alternatives(rig, teacher, times, args.workers, paired=args.paired)
    nominal = record_variants(args.input, poses, args.seed)
    assert nominal is not None
    x, target = nominal
    wall = checkpoint["wall"]
    if args.refit_landings:
        if "gestures" not in wall:
            parser.error("Fit the aerials before refining the landings")
        # A single late transition can load the wrong edge on re-entry.
        # Preserve both approach decisions and the earlier contact detectors.
        samples = [x]
        levels = (0.0003, 0.0007, 0.001, 0.0015, 0.002, 0.0025, 0.003, 0.0035, 0.004)
        for i, level in enumerate(levels, 1):
            pair = record_variants(args.input, poses, args.seed + i, level)
            if pair is not None:
                samples.append(pair[0])
        if len(samples) == 1:
            raise ValueError("No disturbed demonstrations reached the exit")
        print("Re-entry batches", len(samples), flush=True)
        observations = torch.cat([*samples, history], 1)
        refined = detectors(observations, times, args.seed)
        if args.paired:
            center_events(refined, observations, times)
        if not torch.equal(refined["project"], wall["project"]):
            raise ValueError("Use the same seed as the original wall detectors")
        wall["detect"][:, 4:] = refined["detect"][:, 4:]
    else:
        train_options(
            wall, x, target, history, times, args.seed, paired=bool(args.paired)
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, args.output)


if __name__ == "__main__":
    main()
