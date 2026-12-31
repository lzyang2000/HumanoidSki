"""Seed pole timing from the edge transitions of a trained skier."""

import argparse
from pathlib import Path

import mujoco
import numpy as np
import torch

from skiing.control import CONTROL_DT
from skiing.course import course_for
from skiing.metrics import edge_changes
from skiing.policy import STYLE_TICK
from skiing.sim.audit import Audit
from skiing.sim.rig import Rig
from skiing.training.coach import TERMS, WITH_WRISTS, Mapping, shapes


def _commands(
    rig: Rig, motor: Mapping, weights: torch.Tensor, tempo: torch.Tensor, right: bool
) -> np.ndarray:
    course = rig.course
    time = torch.arange(
        1 - STYLE_TICK, round(course.duration / CONTROL_DT) + 1 - STYLE_TICK
    )
    basis = shapes(course.name, time * CONTROL_DT, tempo[None])[:, 0]
    signal = basis @ weights[:TERMS]
    if right:
        signal *= motor.symmetry
    return motor.map(signal).numpy()


def approach(
    rig: Rig, motor: Mapping, weights: torch.Tensor, tempo: torch.Tensor, right: bool
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Measure the switches in a native trial before fitting the first reach."""
    rig.reset()
    d = rig.data
    course = rig.course
    samples = []
    for target in _commands(rig, motor, weights, tempo, right):
        samples.append((d.time, d.qpos.copy(), d.xipos[rig.skis], d.xmat[rig.skis]))
        if d.qpos[0] >= course.finish:
            break
        rig.move(target)
    time_s, poses, binding, skis = (np.asarray(v) for v in zip(*samples, strict=True))
    _, gx, gy = course.snow(binding[..., 0], binding[..., 1])
    normal = np.stack((-gx, -gy, np.ones_like(gx)), axis=-1)
    rotation = skis.reshape(len(poses), 2, 3, 3)
    tilt = np.arctan2(
        -(rotation[..., 1] * normal).sum(2), (rotation[..., 2] * normal).sum(2)
    )
    events = edge_changes(time_s, np.degrees(tilt).mean(1))
    if len(events) < 2:
        raise ValueError("Practice linked turns before fitting pole reach")
    i = np.arange(3, len(poses) - 1, 3)
    offset = time_s[i, None, None] - time_s[events[:, 0]][None, :, None]
    same = events[None, :, 1, None] == np.arange(2)[None, None, :]
    delay = np.where(same, abs(offset + 0.05), np.inf).min(1)
    return i, poses[i], binding[i], rotation[i, :, :, 0], delay


def reach(
    rig: Rig, expert: dict[str, torch.Tensor], blend: float, spread: float, right: bool
) -> dict[str, torch.Tensor]:
    """Gauss-Newton fit of the bilateral arm basis using MuJoCo tip Jacobians."""
    motor = Mapping(rig.body, torch.tensor(rig.bounds, dtype=torch.float32), "cpu")
    tempo, original = expert["tempo"], expert["w"]
    weights = torch.nn.functional.pad(original, (0, WITH_WRISTS - original.size(1)))
    i, poses, origin, forward, delay = approach(rig, motor, weights, tempo, right)
    signs = motor.symmetry.numpy()
    odd = (np.arange(TERMS) + 1) // 2 % 2 == 1
    term, axis = np.where(
        np.where(odd[:, None], signs < 0, signs > 0) & (np.arange(WITH_WRISTS) >= 11)
    )
    time = (torch.tensor(i, dtype=torch.float32) - STYLE_TICK) * CONTROL_DT
    basis = shapes(rig.course.name, time, tempo[None])[:, 0].numpy()
    joint = basis[:, term, None] * motor.matrix.numpy()[None, axis, :]
    if right:
        joint *= signs[None, axis, None]
    joint = joint[:, :, rig.active]
    change = fit_tips(rig, poses, origin, forward, delay, joint)
    # A good pole-tip fit can swing the shaft through a knee. Back off the
    # arm adjustment until the entire motion passes the native physics checks.
    sides = (right,) if rig.course.name == "moguls" else (False, True)
    for fraction in (1.0, 0.75, 0.5, 0.25):
        candidate = weights.clone()
        candidate[term, axis] += torch.tensor(
            fraction * blend * change, dtype=torch.float32
        )
        candidate[0, 13] += spread / motor.matrix[13, 16]
        if all(
            _clear_run(rig, _commands(rig, motor, candidate, tempo, side))
            for side in sides
        ):
            print("Pole reach fraction", fraction)
            return dict(w=candidate, tempo=tempo)
    print("Keeping the original arm motion for refinement")
    return dict(w=weights, tempo=tempo)


def _clear_run(rig: Rig, commands: np.ndarray) -> bool:
    rig.reset()
    audit = Audit(rig)
    for target in commands:
        rig.move(target, audit.record)
        if rig.data.qpos[0] >= rig.course.finish:
            return bool(audit.results()["within_limits"])
        if rig.data.qvel[0] < 1.2:
            return False
    return False


def fit_tips(
    rig: Rig,
    poses: np.ndarray,
    origin: np.ndarray,
    forward: np.ndarray,
    delay: np.ndarray,
    joint: np.ndarray,
) -> np.ndarray:
    """Map joint sensitivities to a brief contact near each edge change."""
    regularization = 0.31
    width = joint.shape[1]
    outward = np.cross([0.0, 0.0, 1.0], forward) * np.array([1.0, -1.0])[None, :, None]
    reach = np.exp(-0.5 * (delay / 0.235) ** 2)
    # The tip follows through the surface briefly. The dynamic search that
    # follows scores actual contact force, release and leg clearance.
    target = 0.135 - 0.187 * np.exp(-0.5 * (delay / 0.109) ** 2)
    model = rig.model
    data = mujoco.MjData(model)
    change = np.zeros(width)
    tips = np.empty_like(origin)
    diff = np.empty((*tips.shape, width))
    jac = np.empty((3, model.nv))
    for _ in range(20):
        for k, pose in enumerate(poses):
            data.qpos[:] = pose
            data.qpos[rig.q] += change @ joint[k]
            mujoco.mj_kinematics(model, data)
            mujoco.mj_comPos(model, data)
            for side, pole in enumerate(rig.poles):
                tips[k, side] = (
                    data.xpos[pole] - data.xmat[pole, 2::3] * rig.course.pole_length
                )
                mujoco.mj_jac(model, data, jac, None, tips[k, side], pole)
                diff[k, side] = jac[:, rig.v] @ joint[k].T
        z, gx, gy = rig.course.snow(tips[:, :, 0], tips[:, :, 1])
        normal = np.stack([-gx, -gy, np.ones_like(gx)], 2)
        along = np.sum((tips - origin) * forward, axis=-1)
        out = np.sum((tips - origin) * outward, axis=-1)
        height = tips[:, :, 2] - z
        residual, gradient = [], []
        for direction, error, scale in (
            (
                normal,
                height - target,
                np.where((height > target) & (delay > 0.17), 0.10, 2.2),
            ),
            (forward, along + 0.46 - 0.435 * reach, 0.22 + 0.26 * reach),
            (outward, out - 0.30, 0.3 + 2 * (out < 0.23)),
        ):
            residual.append((scale * error).ravel())
            projected = np.einsum("nsi,nsik->nsk", direction * scale[..., None], diff)
            gradient.append(projected.reshape(-1, width))
        gradient.append(np.eye(width) * regularization)
        residual.append(change * regularization)
        change -= (
            0.6
            * np.linalg.lstsq(
                np.vstack(gradient), np.concatenate(residual), rcond=None
            )[0]
        )
    return change


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("slalom", "carving", "moguls"))
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--blend", type=float, default=0.9)
    parser.add_argument("--spread", type=float, default=0.13)
    parser.add_argument("--right", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    rig = Rig("g1", course_for("g1", args.task))
    original = torch.load(args.input, map_location="cpu", weights_only=True)
    result = reach(rig, original[args.task], args.blend, args.spread, args.right)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({args.task: result}, args.output)


if __name__ == "__main__":
    main()
