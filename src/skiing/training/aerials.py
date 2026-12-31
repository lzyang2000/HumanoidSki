"""Optimize new free-flight poses while preserving each landing.

The teacher can use full state and a bounded flight interval. Only the fitted
sensor readouts are exported. The finite-difference rollouts use the drag
measured at the current iterate. A full snow and actuator rollout refreshes
those forces and checks the actual terminal state.
"""

from __future__ import annotations

from dataclasses import replace

import mujoco
import numpy as np
import torch
from mujoco.rollout import Rollout  # ty: ignore[import-not-found]  # Missing from mjlab's stubs.

from skiing.control import MIRROR_JOINTS, MIRROR_SIGNS, MOTORS
from skiing.sim.model import DECIMATION
from skiing.sim.rig import Rig
from skiing.skis import HALF_LENGTH
from skiing.training.coach import Mapping
from skiing.training.steer import segment_distance

# Hips, knees, torso, shoulders and elbows in common anatomical coordinates.
CHANNELS = (0, 1, 2, 3, 6, 7, 8, 9, 12, 13, 14, 15, 16, 17, 18, 22, 23, 24, 25)
KNOTS = 10
DAFFY = {
    0: -0.98,
    1: 0.21,
    3: 0.24,
    6: 0.58,
    7: -0.24,
    9: 0.16,
    13: 0.0,
    16: 1.38,
    23: -1.38,
}
TUCK = {
    0: -1.4,
    1: 0.17,
    2: -0.06,
    3: 1.88,
    6: -1.4,
    7: -0.17,
    8: -0.06,
    9: 1.88,
    12: 0.25,
    13: 0.0,
    14: 0.24,
    15: -0.8,
    16: 0.8,
    22: -0.8,
    23: -0.8,
}


class Aerial:
    """Damped least squares on smooth joint perturbations between takeoff and touchdown."""

    def __init__(
        self,
        rig: Rig,
        actions: torch.Tensor,
        motor: Mapping,
        begin: int,
        end: int,
        pose: dict[int, float],
        workers: int,
    ):
        self.rig = rig
        self.motor = motor
        self.approach = (
            motor.body.joints(actions[:begin]).clamp(motor.low, motor.high).numpy()
        )
        self.baseline = actions[begin:end].numpy().astype(float)
        frames = end - begin
        t = np.linspace(0, 1, frames)
        centers = np.linspace(0, 1, KNOTS)
        kernels = np.exp(-0.5 * ((t[:, None] - centers) * KNOTS / 0.73) ** 2)
        self.basis = kernels / kernels.sum(1, keepdims=True)
        self.mid = np.flatnonzero((t >= 0.35) & (t <= 0.59))
        self.focus = np.array(list(pose))
        self.target = np.array(list(pose.values()))
        self.importance = np.where(
            np.isin(self.focus, [0, 1, 3, 6, 7, 9, 12]), 1.0, 0.43
        )
        goal = self.baseline.copy()
        goal[:, self.focus] = self.target
        seed = (goal - self.baseline) * np.exp(-(((t[:, None] - 0.406) / 0.212) ** 2))
        self.initial = (np.linalg.pinv(self.basis) @ seed)[:, CHANNELS].reshape(1, -1)

        model = rig.model
        self.data = [mujoco.MjData(model) for _ in range(workers)]
        self.state = mujoco.mjtState.mjSTATE_FULLPHYSICS
        self.control = (
            mujoco.mjtState.mjSTATE_CTRL | mujoco.mjtState.mjSTATE_XFRC_APPLIED
        )
        steps = frames * DECIMATION
        self.x0 = np.empty(mujoco.mj_stateSize(model, self.state))
        self.forces = np.empty((steps, mujoco.mj_stateSize(model, self.control)))
        self.low, self.high = rig.bounds[rig.active].T
        self.goal = self.record(np.zeros_like(self.initial))

    def commands(self, parameters: np.ndarray) -> np.ndarray:
        controls = np.broadcast_to(
            self.baseline, (len(parameters), *self.baseline.shape)
        ).copy()
        controls[:, :, CHANNELS] += self.basis @ parameters.reshape(
            len(parameters), KNOTS, -1
        )
        targets = self.motor.body.joints(torch.tensor(controls, dtype=torch.float32))
        return targets.clamp(self.motor.low, self.motor.high).numpy()

    def record(self, parameters: np.ndarray) -> np.ndarray:
        rig = self.rig
        model, data = rig.model, rig.data
        rig.reset()
        for command in self.approach:
            rig.move(command)
        self.warm = data.qacc_warmstart.copy()
        mujoco.mj_getState(model, data, self.x0, self.state)
        self.contacts = 0
        self.support = 0.0
        for i, command in enumerate(self.commands(parameters)[0]):
            rig.target[:] = command
            for k in range(DECIMATION):
                rig.prepare()
                mujoco.mj_getState(
                    model, data, self.forces[i * DECIMATION + k], self.control
                )
                self.contacts += data.ncon
                self.support = max(
                    self.support, float(rig.loads.sum() + rig.pole_loads.sum())
                )
                mujoco.mj_step2(model, data)
            rig.forward()
        state = np.empty_like(self.x0)
        mujoco.mj_getState(model, data, state, self.state)
        return state

    def separation(self, poses: np.ndarray) -> np.ndarray:
        """Closest points on both finite ski centre lines, including the ends."""
        model = self.rig.model
        data = self.data[0]
        states = poses.reshape(-1, model.nq)
        xyz = np.empty((len(states), 2, 3))
        along = np.empty_like(xyz)
        for i, q in enumerate(states):
            data.qpos[:] = q
            mujoco.mj_kinematics(model, data)
            xyz[i] = data.xpos[self.rig.skis]
            along[i] = data.xmat[self.rig.skis, ::3]
        u, v = torch.from_numpy(along).unbind(1)
        offset = torch.from_numpy(xyz[:, 0] - xyz[:, 1])
        gap = segment_distance(offset + HALF_LENGTH * v, u, v, 2 * HALF_LENGTH)
        return gap.view(*poses.shape[:2]).numpy()

    def residual(
        self, simulator: Rollout, parameters: np.ndarray, weight: float
    ) -> np.ndarray:
        n = len(parameters)
        rig = self.rig
        model = rig.model
        controls = np.broadcast_to(self.forces, (n, *self.forces.shape)).copy()
        u = self.commands(parameters)[:, :, rig.order]
        controls[:, :, : model.nu] = u.repeat(DECIMATION, axis=1)
        trajectory, _ = simulator.rollout(
            model,
            self.data,
            self.x0,
            controls,
            initial_warmstart=self.warm,
            control_spec=int(self.control),
        )
        # The first state entry is simulation time. Match position,
        # orientation, joint pose and velocity in the final substep.
        ending = trajectory[:, -1, 1:] - self.goal[1:]
        ending[:, 3:7] *= 2
        ending[:, model.nq :] *= 0.05
        ending[:, :3] *= 5
        frames = trajectory[:, DECIMATION - 1 :: DECIMATION]
        q = np.broadcast_to(rig.pose, (*frames.shape[:2], len(rig.pose))).copy()
        q[..., rig.active] = frames[..., 1 + rig.q]
        pose = (
            rig.body.anatomical(torch.tensor(q, dtype=torch.float32))
            .numpy()
            .astype(float)
        )
        fit = (pose[:, self.mid].mean(1)[:, self.focus] - self.target) * self.importance
        gap = self.separation(frames[:, :, 1 : 1 + model.nq])
        probes = trajectory[:, DECIMATION // 2 - 1 :: DECIMATION // 2]
        pos = probes[:, :, 1 + rig.q]
        room = np.minimum(self.high - pos, pos - self.low).min(1)
        rate = abs(probes[:, :, 1 + model.nq + 6 :] / rig.rates).max(1)
        smooth = np.diff(parameters.reshape(n, KNOTS, -1), axis=1).reshape(n, -1)
        return np.concatenate(
            (
                ending * weight,
                fit,
                0.018 * parameters,
                0.025 * smooth,
                3 * np.maximum(rate - 0.83, 0),
                6 * np.maximum(0.023 - room, 0),
                12 * np.maximum(0.143 - gap, 0),
            ),
            1,
        )

    def solve(self, scale: float, opposite: Aerial | None = None) -> torch.Tensor:
        """Fit one movement, optionally constraining its landing on both entries."""

        def errors(parameters: np.ndarray, weight: float) -> np.ndarray:
            loss = self.residual(simulator, parameters, weight)
            if opposite is None:
                return loss
            other = opposite.residual(simulator, reflect(parameters), weight)
            return np.concatenate((loss, other), axis=1)

        current = self.initial * scale
        eye = np.eye(current.size)
        # Start with the pose objective. Tighten the terminal constraint as
        # the optimizer finds an attitude from which it can recover.
        schedule = [
            0.5,
            1.0,
            1.0,
            1.5,
            2.0,
            3.0,
            5.0,
            10.0,
            20.0,
            40.0,
            80.0,
            160.0,
            260.0,
            500.0,
            900.0,
            1700.0,
            3000.0,
            6000.0,
            9000.0,
            15000.0,
        ] + [10000.0] * 12
        with Rollout(nthread=len(self.data)) as simulator:
            for step, weight in enumerate(schedule):
                eps = 3.0e-4 if step < 8 else 1.0e-4
                samples = np.concatenate([current, current + eps * eye])
                cost = errors(samples, weight)
                jac = (cost[1:] - cost[:1]) / eps
                hessian = jac @ jac.T
                grad = jac @ cost[0]
                options = [current]
                for damping in (0.005, 0.06, 0.7, 6.0, 100.0):
                    delta = np.linalg.solve(hessian + eye * damping, grad)
                    options.extend(
                        current - alpha * delta for alpha in (1.0, 0.5, 0.22)
                    )
                trials = np.concatenate(options)
                loss = errors(trials, weight)
                best = np.sum(loss**2, axis=1).argmin()
                current = trials[best : best + 1]
                if step in (0, 2, 6, 9, 12, 16, 18, 19) or step >= 21 and step % 2:
                    self.record(current)
                    if opposite is not None:
                        opposite.record(reflect(current))
        self.check_landing(current)
        if opposite is not None:
            opposite.check_landing(reflect(current))
        delta = torch.zeros((len(self.baseline), MOTORS))
        delta[:, CHANNELS] = torch.from_numpy(
            self.basis @ current.reshape(KNOTS, -1)
        ).float()
        return delta

    def check_landing(self, parameters: np.ndarray) -> None:
        error = np.abs(self.record(parameters) - self.goal)
        print("terminal errors", error[1:8].max(), error[8:].max(), flush=True)
        if (
            self.contacts
            or self.support > 1
            or not np.isfinite(error).all()
            or error[1:8].max() > 0.001
        ):
            raise ValueError("Failed to recover a clear landing from the new aerial")


def reflect(parameters: np.ndarray) -> np.ndarray:
    """Reflect the optimized joints in every free-flight spline knot."""
    indices = [CHANNELS.index(MIRROR_JOINTS[i]) for i in CHANNELS]
    signs = np.asarray([MIRROR_SIGNS[i] for i in CHANNELS])
    knots = parameters.reshape(len(parameters), KNOTS, -1)
    return (knots[:, :, indices] * signs).reshape(parameters.shape)


def flight_window(
    takeoff: int, touchdown: int, *, landing_margin: int = 2
) -> tuple[int, int]:
    """Centre the pose within free flight, clear of loading at both ends."""
    frames = min(40, touchdown - takeoff - 4)
    begin = (takeoff + touchdown - frames + 1) // 2
    end = min(begin + frames, touchdown - landing_margin)
    if end - begin < KNOTS:
        raise ValueError("Flight too short to fit an aerial between contacts")
    return begin, end


def alternatives(
    rig: Rig,
    teacher: torch.Tensor,
    events: list[int],
    workers: int,
    *,
    paired: str | None = None,
) -> torch.Tensor:
    """Create the four combinations of two independently trained airborne poses."""
    motor = Mapping(rig.body, torch.tensor(rig.bounds, dtype=torch.float32), "cpu")
    actions = motor.base + teacher @ motor.matrix[:16]
    variants = actions.repeat(4, 1, 1)
    for j, (pose, scale) in enumerate(((DAFFY, 0.5), (TUCK, 0.05))):
        # On the second wall one approach can load the tips before the
        # other. Leave 100 ms to return both to the teacher's landing pose.
        begin, end = flight_window(
            events[3 * j],
            events[3 * j + 1],
            landing_margin=5 if j == 1 and paired == "both" else 2,
        )
        opposite = None
        if paired == "both" or (j == 0 and paired == "crossing"):
            other = Rig(
                rig.name, replace(rig.course, entry_angle=-rig.course.entry_angle)
            )
            reflected = motor.base + (actions - motor.base)[
                :, MIRROR_JOINTS
            ] * actions.new_tensor(MIRROR_SIGNS)
            goal = {MIRROR_JOINTS[i]: MIRROR_SIGNS[i] * v for i, v in pose.items()}
            opposite = Aerial(other, reflected, motor, begin, end, goal, workers)
        delta = Aerial(rig, actions, motor, begin, end, pose, workers).solve(
            scale, opposite
        )
        for i in range(4):
            if i & (1 << j):
                variants[i, begin:end] += delta
    return variants
