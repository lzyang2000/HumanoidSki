"""Fit a sensor-driven recurrent readout on halfpipe demonstrations."""

import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import partial
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from skiing.course import course_for, play_noise
from skiing.episode import rollout
from skiing.policy import DepthPolicy, Policy, load_policy
from skiing.sim.depth import DepthCamera, corrupt
from skiing.sim.rig import Rig
from skiing.training.coach import Mapping
from skiing.vision import FEATURES, image_features
from skiing.wall import WallRide, wall_features


def demonstrate(
    rig: Rig, command: torch.Tensor, seed: int, strength: float
) -> tuple[torch.Tensor, ...]:
    rig.reset()
    camera = DepthCamera(rig.model, rig.course)
    random = np.random.default_rng(seed)
    torch.manual_seed(seed)
    noise = random.uniform(-strength, strength, 10)
    rig.snow.material.numpy()[0] = rig.material + noise[:4] * [0.004, 0.12, 0.1, 0.012]
    data = rig.data
    data.qpos[1] = 0.1 * noise[7]
    data.qvel[:3] *= 1 + 0.008 * noise[8]
    data.qvel[1] += 0.02 * noise[9]
    rig.forward()
    readings = []
    images = []
    metrics = []
    for step, action in enumerate(command.numpy()):
        q, dq = rig.encoders()
        gyro, accel = np.split(data.sensordata.copy(), 2)
        if strength:
            gyro += 0.005 * noise[4:7] + 0.012 * strength * random.normal(size=3)
            accel += 0.2 * strength * random.normal(size=3)
            q += 0.002 * strength * random.normal(size=q.shape)
            dq += 0.08 * strength * random.normal(size=dq.shape)
        if step % 2 == 0:
            images.append(corrupt(camera.capture(data), strength)[0])
        readings.append((q, dq, gyro, accel))
        metrics.append(
            (rig.loads.sum() / rig.weight, data.subtree_com[rig.root, 1], data.qvel[0])
        )
        rig.move(action)
        if data.ncon or data.qvel[0] < 1.0:
            break
    return (
        *(
            torch.tensor(np.stack(values), dtype=torch.float32)
            for values in zip(*readings, strict=True)
        ),
        torch.stack(images),
        torch.tensor(metrics, dtype=torch.float32),
    )


def collect(
    path: Path, teacher: torch.Tensor, seed: int, noise: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    robot = load_policy(path).body.name
    course = course_for(robot, "halfpipe")
    rigs = (
        Rig(robot, course),
        Rig(robot, replace(course, entry_angle=-course.entry_angle)),
    )
    motor = Mapping(
        rigs[0].body, torch.tensor(rigs[0].bounds, dtype=torch.float32), "cpu"
    )
    commands = (motor.map(teacher), motor.map(teacher * motor.symmetry[:16]))
    samples = []
    for i, factor in enumerate(
        (0.0, 0.01, 0.05, 0.1, 0.2, 0.35, 0.5, 0.66, 0.78, 0.9, 1.0, 1.2)
    ):
        pair = [
            demonstrate(r, u, seed + i, factor * noise)
            for r, u in zip(rigs, commands, strict=True)
        ]
        if all(len(o[0]) == len(teacher) for o in pair):
            samples.extend(pair)
        elif i == 0:
            raise ValueError(
                "Nominal demonstration ended before the transition to carving"
            )
    actor = load_policy(path, len(samples))
    right = torch.arange(actor.count) % 2 == 1
    rest = torch.tensor(np.stack([r.rest for r in rigs]), dtype=torch.float32).repeat(
        actor.count // 2, 1
    )
    mirror = torch.where(right[:, None], motor.symmetry[:16], 1.0)
    actions = motor.base + (teacher[:, None] * mirror) @ motor.matrix[:16]
    x, metrics = observe(actor, samples, actions, rest, right)
    return x, metrics, torch.stack((motor.low, motor.high), 1)


def observe(
    actor: Policy,
    samples: list[tuple[torch.Tensor, ...]],
    actions: torch.Tensor,
    rest: torch.Tensor,
    right: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Replay delivered frames and sensor packets with the teacher's motor history."""
    actor.reset(rest, right)
    q, dq, gyro, accel, images, metrics = [
        torch.stack(columns, 1) for columns in zip(*samples, strict=True)
    ]
    scale = {"g1": 1.0, "t2": 1.12, "h2": 1.36}[actor.body.name]
    frames = image_features(images.flatten(0, 1) / scale).view(
        -1, actor.count, FEATURES
    )
    features = []
    for k, u in enumerate(actions):
        if k % 2:
            actor.code, _ = actor.net.vision(
                torch.cat((actor.current, frames[k // 2]), dim=1)
            )
            visible = (images[k // 2, :, :12] >= 0.28) & (images[k // 2, :, :12] <= 6)
            actor.code *= (visible.float().mean((1, 2)) > 0.65)[:, None]
            actor.current = frames[k // 2]
        pose, rate, omega, force = actor.body.read(q[k], dq[k], gyro[k], accel[k])
        features.append(
            wall_features(actor.ctrl, pose, omega, force, actor.current, right)
        )
        actor.ctrl.act(pose, rate, omega, force, actor.code, actor.current)
        actor.ctrl.last = u
    return torch.stack(features), metrics


def ridge(x: torch.Tensor, y: torch.Tensor, reg: float) -> torch.Tensor:
    x, y = x.double(), y.double()
    gram = x.T @ x
    gram.diagonal().add_(reg)
    return torch.linalg.solve(gram, x.T @ y).float()


def flights(force: torch.Tensor) -> list[tuple[int, int]]:
    """Sustained loss and recovery of ski support on each wall."""
    support = force > 0.05
    falls = torch.where(support[:-1] & ~support[1:])[0] + 1
    rises = torch.where(~support[:-1] & support[1:])[0] + 1
    return [
        (a, b)
        for a in falls.tolist()
        if (after := rises[rises > a]).numel() and (b := int(after[0])) - a > 18
    ]


def events(metrics: torch.Tensor) -> list[int]:
    force, y, _ = metrics[:, 0].unbind(1)
    gaps = flights(force)
    if len(gaps) != 2:
        raise ValueError("Expected two distinct aerials")
    (a, b), (c, d) = gaps
    crossing = int(y[b:c].abs().argmin()) + b
    return [a, b, crossing, c, d, len(metrics) - 1]


def detectors(
    x: torch.Tensor, transitions: list[int], seed: int
) -> dict[str, torch.Tensor]:
    torch.manual_seed(seed)
    size = 224
    projection = torch.randn(x.size(-1), size)
    projection[18:21] *= 0.34
    projection[21:33] *= 0.35
    projection[33:] *= 0.75
    projection *= 2.4 / projection.norm(dim=0, keepdim=True)
    features = torch.nn.functional.pad(
        torch.tanh(x.flatten(0, 1) @ projection), (0, 1), value=1.0
    )
    steps = torch.arange(len(x)).repeat_interleave(x.size(1))
    scores = []
    for j, point in enumerate(transitions):
        start = transitions[j - 1] - 4 if j else 0
        end = transitions[j + 1] if j + 1 < len(transitions) else len(x)
        use = (steps >= start) & (steps < end)
        t = steps[use]
        label = (t[:, None] >= point).float() * 2 - 1
        h = features[use]
        weight = torch.where((t - point).abs() <= 2, 3.0, 1.0)[:, None]
        for _ in range(3):
            v = ridge(h * weight, label * weight, 3.0e-3)
            weight = 1.0 + 4 * ((h @ v) * label < 0.5)
        scores.append(v)
    return {
        "events": torch.arange(len(transitions)),
        "project": projection,
        "detect": torch.cat(scores, 1),
    }


def fit(
    weights: dict[str, torch.Tensor],
    observations: torch.Tensor,
    teacher: torch.Tensor,
    seed: int,
    width: int,
    coupling: float,
) -> dict[str, torch.Tensor]:
    torch.manual_seed(seed)
    n = len(teacher)
    radius = 0.992 - 0.035 * torch.rand(width)
    theta = (torch.arange(width) + 0.5) * torch.pi / width
    drive = torch.randn(len(weights["events"]) + 1, width)
    force = torch.randn(observations.size(-1), width)
    force[18:33] *= 0.25
    force *= coupling / force.norm(dim=0, keepdim=True)
    config = {
        **weights,
        "rotate": torch.stack((radius * theta.cos(), radius * theta.sin())),
        "drive": drive,
        "input": force,
    }
    student = WallRide(config, torch.zeros(observations.size(1), dtype=torch.bool))
    states = []
    phase = []
    for x in observations:
        states.append(student.update(x))
        phase.append(student.phase)
    block = torch.stack(states)
    stages = torch.stack(phase)
    print(
        "events",
        torch.where(stages[:, 0].diff() != 0)[0].add(1).tolist(),
        "aligned",
        int((stages == stages[:, :1]).all(0).sum()),
        flush=True,
    )
    # Both nominal wall entries share anatomical targets, but their sensor
    # histories differ even after mirroring.
    x = block[:, :2].flatten(0, 1).clone()
    x[:, 2 * width :] *= coupling
    readout = ridge(x, teacher.repeat_interleave(2, 0), n * 2.0e-10)
    readout[2 * width :] *= coupling
    config["readout"] = readout
    error = (block @ readout - teacher[:, None]).abs()
    print(
        "action error",
        float(error[:, 0].max()),
        float(error[:, 1].max()),
        float(error.mean()),
        flush=True,
    )
    return config


def rank_turns(
    steer: Path, *, rider: Path, seed: int
) -> tuple[bool, int, float, float]:
    """Test the fitted motor through the second edge change on both exit lines."""
    driver = DepthPolicy(rider)
    wall = driver.policy.wall_weights
    if wall is None:
        raise ValueError("Fit the wall rider before testing its steering")
    wall["steer"] = torch.load(steer, weights_only=True, map_location="cpu")
    robot = driver.policy.body.name
    rig = Rig(robot, course_for(robot, "halfpipe"))
    noise = play_noise("halfpipe")
    passes = 0
    margin = float("inf")
    speeds = []
    for level, right in product(range(3), (False, True)):
        ep = rollout(
            rig,
            driver,
            right=right,
            through_turn=2,
            strength=level * noise,
            seed=seed + level,
        )
        steering = driver.policy.steering
        assert steering is not None
        # Trick choices and the final brake are trained after this handoff.
        if not (
            ep.scores["landed"]
            and ep.scores["within_limits"]
            and ep.track.carve_tick >= 0
            and steering.turn[0] == 2
        ):
            if level == 0:
                return False, 0, 0.0, 0.0
            continue
        passes += 1
        margin = min(margin, float(ep.scores["min_joint_margin_deg"]))
        speeds.append(float(ep.scores["exit_speed_kmh"]) / 3.6)
    # A single release controller must handle exits from either wall.
    return True, passes, min(margin, 1.0), -(max(speeds) - min(speeds))


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("expert", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--transition", type=int, required=True)
    parser.add_argument("--seed", type=int, default=112937)
    parser.add_argument("--width", type=int, default=192)
    parser.add_argument("--noise", type=float, default=0.02)
    parser.add_argument("--coupling", type=float, default=0.02)
    parser.add_argument("--steer", type=Path, required=True)
    parser.add_argument(
        "--alternates",
        nargs="+",
        type=Path,
        help="Compare wall steering on both approaches",
    )
    parser.add_argument(
        "--release", type=Path, help="Transfer the edge release from another wall exit"
    )
    a = parser.parse_args()
    torch.set_num_threads(1)
    source = torch.load(a.expert, weights_only=True, map_location="cpu")
    if not 1 < a.transition < len(source):
        parser.error("Choose a supported transition in the demonstration")
    if a.width <= 0 or not 0 < a.coupling <= 1 or not 0 <= a.noise <= 1:
        parser.error("Choose a positive width, sensor coupling and bounded noise")
    x, metrics, limits = collect(a.input, source[: a.transition + 1], a.seed, a.noise)
    times = events(metrics)
    print("samples", x.shape, "labels", times, flush=True)
    classifier = detectors(x, times, a.seed)
    result = fit(
        classifier, x[:-1], source[: a.transition], a.seed, a.width, a.coupling
    )
    motor = Mapping(load_policy(a.input).body, limits, "cpu")
    result.update(mirror=motor.symmetry[:16], motor=motor.matrix[:16], limits=limits)
    result["steer"] = torch.load(a.steer, weights_only=True, map_location="cpu")
    if a.release:
        previous = torch.load(a.release, weights_only=True, map_location="cpu")
        result["release"] = previous["wall"]["release"]
    weights = torch.load(a.input, map_location="cpu", weights_only=True)
    weights["wall"] = result
    if a.alternates:
        candidates = [a.steer, *a.alternates]
        with TemporaryDirectory(prefix="ski-wall-") as folder:
            rider = Path(folder) / "rider.pt"
            torch.save(weights, rider)
            check = partial(rank_turns, rider=rider, seed=a.seed)
            with ProcessPoolExecutor(min(len(candidates), os.cpu_count() or 1)) as pool:
                scores = dict(zip(candidates, pool.map(check, candidates), strict=True))
        for path, score in scores.items():
            print("Wall steering", path, *score, flush=True)
        winner = max(scores, key=scores.__getitem__)
        if not scores[winner][0]:
            raise RuntimeError("No steering reached the second turn from both walls")
        print("Selected", winner, flush=True)
        result["steer"] = torch.load(winner, weights_only=True, map_location="cpu")
    a.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(weights, a.output)


if __name__ == "__main__":
    main()
