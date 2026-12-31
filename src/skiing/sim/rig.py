"""One native MuJoCo skier. The same compiled model is batched in mjlab."""

import math
from collections.abc import Callable

import mujoco
import numpy as np
from mjlab.scene import Scene

from skiing.body import Body
from skiing.control import BASE, WAIST
from skiing.course import Course
from skiing.sim.ankle import ANKLES, add_cranks, boot_shells, brace
from skiing.sim.clearance import speed_limits
from skiing.sim.model import (
    DECIMATION,
    SIDES,
    limits,
    robot_geoms,
    scene_cfg,
    serial_model,
)
from skiing.sim.snow import MATERIAL, NativeSnow


class Rig:
    """Model metadata, starting stance, passive snow, sensors and motor servos."""

    def __init__(self, robot: str, course: Course, *, scenic: bool = False):
        import torch

        self.name = robot
        self.course = course
        self.body = body = Body(robot, "cpu")
        if robot == "g1":
            scene = Scene(scene_cfg(course, scenic=scenic), device="cpu")
            m = scene.compile()
            serial_data = mujoco.MjData(m)
            mujoco.mj_resetDataKeyframe(m, serial_data, 0)
            spec = scene.spec
            pose = np.array(BASE)
            root = serial_data.qpos[:7].copy()
            self.order = m.actuator_trnid[:, 0] - 1
            rates = speed_limits()
        else:
            spec, m = serial_model(robot, course, scenic=scenic)
            self.order = np.arange(m.nu)
            _, _, rates, self.knee = limits(robot)
            _, grade = course.surface(course.start)
            pitch = -math.atan(grade) + (WAIST if robot == "t2" else 0.0)
            root = np.array(
                [course.start, 0, 0, math.cos(pitch / 2), 0, math.sin(pitch / 2), 0]
            )
            pose = body.joints(torch.tensor(BASE)).numpy().astype(float)
        self.pose = pose
        joints = np.array([m.joint("robot/" + s).id for s in body.names])
        self.bounds = m.jnt_range[joints]
        initial = m.qpos0.copy()
        initial[m.jnt_qposadr[joints]] = pose
        if robot == "g1":
            add_cranks(spec, pose)
        if scenic:
            boot_shells(spec, robot)
        m = brace(spec, m, initial)
        self.active = np.delete(np.arange(len(pose)), ANKLES)
        self.order = self.order[~np.isin(self.order, ANKLES)]
        if robot == "t2":
            self.knee = self.knee[self.active]
        if scenic:
            from skiing.scenery import lighting

            lighting(m, robot)
        self.model = m
        self.data = d = mujoco.MjData(m)
        self.root = int(m.body_rootid[1])
        self.torso = m.body("robot/trunk" if robot == "t2" else "robot/torso_link").id
        self.skis, self.poles = (
            np.array([m.body(f"robot/{s}_{part}").id for s in SIDES])
            for part in ("ski", "pole")
        )
        # The upper ankle pivot is the first fixed body below each knee.
        self.pivots = m.body_parentid[m.body_parentid[self.skis]]
        self.geoms = robot_geoms(m)
        self.weight = float(m.body_mass.sum() * np.linalg.norm(m.opt.gravity))
        self.snow = NativeSnow(m, course)
        self.loads = self.snow.loads.numpy()[0]
        self.pole_loads = self.snow.poles.numpy()[0]
        self.joint = np.array(
            [m.joint("robot/" + body.names[i]).id for i in self.active]
        )
        self.q = m.jnt_qposadr[self.joint]
        self.v = m.jnt_dofadr[self.joint]
        entry = math.radians(course.entry_angle)
        if entry:
            # Turn about the normal to the starting lane, keeping both skis
            # tangent to the snow. T2's floating body is above its waist.
            tilt = -math.atan(course.profile(course.start)[1])
            half = tilt / 2
            rotation = np.array([math.cos(half), 0, math.sin(half), 0])
            yaw = np.array([math.cos(entry / 2), 0, 0, math.sin(entry / 2)])
            mujoco.mju_mulQuat(root[3:], rotation, yaw)
            if robot == "t2":
                waist = np.array([math.cos(WAIST / 2), 0, math.sin(WAIST / 2), 0])
                mujoco.mju_mulQuat(root[3:], root[3:], waist)
        d.qpos[:7] = root
        d.qpos[self.q] = pose[self.active]
        self.effort = m.actuator_forcerange[:, 1].copy()
        self.kp = m.actuator_gainprm[:, 0]
        self.kd = -m.actuator_biasprm[:, 2]
        self.rates = np.zeros(m.nv - 6)
        self.target = pose.copy()
        self.requested = np.zeros(m.nu)
        self.rates[self.v - 6] = rates[self.active]
        self.material = np.asarray(MATERIAL) * np.array(
            [1.0, 1.0, self.weight / 356 if robot != "g1" else 1.0, 1.0]
        )
        self.snow.material.numpy()[0] = self.material
        mujoco.mj_forward(m, d)
        binding = d.xpos[self.skis].mean(0)
        height, grade = course.surface(binding[0])
        d.qpos[2] += height - binding[2]
        self.initial = d.qpos.copy()
        # Stationary accelerometer is a supported, pre-release measurement.
        mujoco.mj_forward(m, d)
        d.qacc[:] = 0.0
        mujoco.mj_rnePostConstraint(m, d)
        mujoco.mj_sensorAcc(m, d)
        self.rest = d.sensordata[3:].astype(np.float32)
        self.velocity = np.zeros(m.nv)
        self.velocity[:3] = (
            np.array([1.0, 0.0, grade]) * course.speed / math.hypot(1.0, grade)
        )
        if entry:
            self.velocity[:3] *= math.cos(entry)
            self.velocity[1] = course.speed * math.sin(entry)
        self.reset()

    def reset(self) -> None:
        mujoco.mj_resetData(self.model, self.data)
        self.snow.anchors.zero_()
        self.snow.material.numpy()[0] = self.material
        self.data.qpos[:] = self.initial
        self.data.qvel[:] = self.velocity
        self.target[:] = self.pose
        self.forward()

    def encoders(self) -> tuple[np.ndarray, np.ndarray]:
        """Keep the hardware packet layout with constant channels for the brace."""
        q = self.pose.copy()
        dq = np.zeros_like(q)
        q[self.active] = self.data.qpos[self.q]
        dq[self.active] = self.data.qvel[self.v]
        return q, dq

    def prepare(self) -> None:
        m, d = self.model, self.data
        mujoco.mj_step1(m, d)
        self.snow.apply(d)
        d.ctrl[:] = self.target[self.order]
        if self.name == "t2":
            # Match the two-sided torque/speed bound on Booster drives.
            rate = self.rates[self.v - 6]
            v = d.qvel[self.v]
            q = d.qpos[self.q]
            cap = self.effort * ((rate - abs(v)) / (rate - self.knee)).clip(0.0, 1.0)
            raw = self.kp * (d.ctrl - q) - self.kd * v
            self.requested[:] = raw
            d.ctrl[:] += (raw.clip(-cap, cap) - raw) / self.kp

    def forward(self) -> None:
        self.prepare()
        mujoco.mj_forward(self.model, self.data)

    def move(
        self, target: np.ndarray, record: Callable[[], None] | None = None
    ) -> None:
        self.target[:] = target
        for _ in range(DECIMATION):
            self.prepare()
            mujoco.mj_step2(self.model, self.data)
            if record is not None:
                record()
        self.forward()
