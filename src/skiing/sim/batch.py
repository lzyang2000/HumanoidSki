"""Batch the same passive snow, actuators and onboard sensors in mjlab."""

from typing import TYPE_CHECKING, Literal

import mujoco
import numpy as np
import torch
import warp as wp
from mjlab.sim import MujocoCfg, Simulation, SimulationCfg

from skiing.control import CONTROL_DT
from skiing.course import BIG_AIR, Course
from skiing.sim.clearance import SnowClearance
from skiing.sim.depth import DepthCamera, corrupt
from skiing.sim.model import DECIMATION
from skiing.sim.rig import Rig
from skiing.sim.snow import Snow

if TYPE_CHECKING:
    import mujoco_warp as mjw


class Discrete(MujocoCfg):
    def apply(self, model: mujoco.MjModel) -> None:
        super().apply(model)
        model.opt.integrator = mujoco.mjtIntegrator.mjINT_DISCRETE


@wp.kernel
def _booster(
    index: wp.array[int],
    spec: wp.array[float, Literal[2]],
    targets: wp.array[float, Literal[2]],
    q: wp.array[float, Literal[2]],
    dq: wp.array[float, Literal[2]],
    ctrl: wp.array[float, Literal[2]],
):
    i, j = wp.tid()  # ty: ignore[not-iterable, invalid-assignment]
    addr = index[j]
    vel = dq[i, addr - 1]
    kp = spec[j, 0]
    kd = spec[j, 1]
    maximum = spec[j, 2]
    speed = spec[j, 3]
    knee = spec[j, 4]
    limit = maximum * wp.clamp((speed - wp.abs(vel)) / (speed - knee), 0.0, 1.0)
    raw = kp * (targets[i, j] - q[i, addr]) - kd * vel
    ctrl[i, j] = targets[i, j] + (wp.clamp(raw, -limit, limit) - raw) / kp  # ty: ignore[invalid-assignment]


class Booster(Snow):
    def __init__(self, host: Rig, count: int, device: str):
        super().__init__(host.model, host.course, count, device)
        self.index = wp.array(host.q, dtype=wp.int32, device=device)
        self.drive = wp.array(
            np.column_stack(
                (host.kp, host.kd, host.effort, host.rates[host.v - 6], host.knee)
            ),
            dtype=wp.float32,
            device=device,
        )
        self.targets = wp.zeros((count, len(host.q)), dtype=wp.float32, device=device)

    def __call__(self, model: "mjw.Model", data: "mjw.Data") -> None:
        super().__call__(model, data)
        wp.launch(
            _booster,
            dim=self.targets.shape,
            inputs=[
                self.index,
                self.drive,
                self.targets,
                data.qpos,
                data.qvel,
                data.ctrl,
            ],
            device=self.ids.device,
        )


class Batch:
    """A batch of independent floating-base skiers on one terrain."""

    def __init__(
        self,
        robot: str,
        course: Course,
        count: int = 4096,
        device: str = "cuda:0",
        iterations: int = 12,
        *,
        ls_iterations: int = 80,
    ):
        self.host = host = Rig(robot, course)
        self.course = course
        self.num_envs = count
        self.device = device
        self.max_episode_length = round(course.duration / CONTROL_DT)
        self.physics_dt = host.model.opt.timestep
        self.torso = host.torso
        self.root = host.root
        self.name = robot
        self.ski_ids = torch.as_tensor(host.skis, device=device)
        self.pole_ids = torch.as_tensor(host.poles, device=device)
        self.q = torch.as_tensor(host.q, dtype=torch.long, device=device)
        self.v = self.q - 1
        self.order = torch.as_tensor(host.order, dtype=torch.long, device=device)
        self.bounds = torch.as_tensor(host.bounds, dtype=torch.float32, device=device)
        cfg = SimulationCfg(
            nconmax=96,
            njmax=224,
            mujoco=Discrete(
                timestep=self.physics_dt,
                iterations=iterations,
                ls_iterations=ls_iterations,
                jacobian="dense",
            ),
        )
        self.sim = sim = Simulation(count, cfg, model=host.model, device=device)
        if robot == "t2":
            self.snow: Snow = Booster(host, count, device)
            self.targets = wp.to_torch(self.snow.targets)
        else:
            self.snow = Snow(host.model, course, count, device)
        wp.load_module(module=__name__, device=device)
        sim.wp_model.callback.control = self.snow
        sim.create_graph()
        self.material, self.loads = self.snow.tensors()
        self.poles = wp.to_torch(self.snow.poles)
        self.camera = DepthCamera(host.model, course, count, device)
        self.start = torch.as_tensor(host.rest, device=device).expand(count, 3)
        self.launch = self.start.new_tensor(host.initial)
        self.rest_target = self.launch.new_tensor(host.pose)
        self.active = torch.as_tensor(host.active, dtype=torch.long, device=device)
        self.stop = course.name == "hockey-stop"
        self.gap = SnowClearance(sim, course)
        self.jump = course.name == BIG_AIR.name
        self.reset(0, 0.0)

    def reset(
        self,
        seed: int,
        strength: float,
        position: float = 0.0,
        speed: float = 0.0,
        *,
        paired: int = 0,
    ) -> None:
        """Paired blocks expose each training proposal to the same disturbances."""
        if paired and (paired < 8 or paired % 8 or self.num_envs % paired):
            raise ValueError("Use equal blocks with a multiple of eight replicates")
        torch.manual_seed(seed)
        sim, host = self.sim, self.host
        sim.reset()
        self.snow.anchors.zero_()
        self.strength = strength
        self.replicas = paired or self.num_envs
        self.pattern = None
        amplitude: float | torch.Tensor = strength
        if paired:
            self.pattern = (
                self.start.new_tensor([0, 0, 1, 1, 1, 1, 2, 2]).repeat(paired // 8)[
                    :, None
                ]
                * strength
            )
            amplitude = self.pattern.repeat(self.num_envs // paired, 1)
        d = sim.data
        d.qpos[:] = self.launch
        d.qvel[:] = torch.as_tensor(
            host.velocity, device=self.device, dtype=torch.float32
        )
        self.set_target(self.rest_target.expand(self.num_envs, -1))
        noise = (torch.rand(self.num_envs, 10, device=self.device) * 2 - 1) * amplitude
        launch = self.jump or self.course.pipe is not None
        spread = noise.new_tensor([0.004 if launch else 0.008, 0.12, 0.1, 0.012])
        self.material[:] = noise.new_tensor(host.material) + noise[:, :4] * spread
        self.bias = noise[:, 4:7] * 0.005
        self.rest = self.start + torch.randn_like(self.start) * (0.025 * amplitude)
        d.qpos[:, 1] = 0.1 * noise[:, 7]
        d.qvel[:, :3] *= 1 + (0.008 if launch else 0.05) * noise[:, 8:9]
        if self.course.pipe:
            direction = 1 - 2 * (torch.arange(self.num_envs, device=self.device) % 2)
            d.qpos[:, 4] *= direction
            d.qpos[:, 6] *= direction
            d.qvel[:, 1] *= direction
            self.rest[:, 1] *= direction
        d.qvel[:, 1] += noise[:, 9] * (0.02 if launch else 0.1)
        if position or speed:
            delta = torch.rand(self.num_envs, 2, device=self.device) * 2 - 1
            if paired:
                # Keep the nominal launches and half the noisy ones at the
                # standard start while varying the other in-runs.
                delta.view(-1, 8, 2)[:, [0, 1, 2, 3, 6]] = 0
            if self.jump:
                d.qpos[:, 0] += position * delta[:, 0]
                d.qpos[:, 2] += position * delta[:, 0] * self.course.pieces[0][2]
            else:
                d.qpos[:, 1] += position * delta[:, 0]
            d.qvel[:, :3] *= 1 + speed * delta[:, 1:]
        if paired:
            for field in (self.rest, self.bias, self.material, d.qpos, d.qvel):
                field.copy_(field[:paired].repeat(self.num_envs // paired, 1))
        sim.forward()

    def encoders(self) -> tuple[torch.Tensor, torch.Tensor]:
        d = self.sim.data
        q, dq = d.qpos[:, self.q], d.qvel[:, self.v]
        pose = self.rest_target.expand(self.num_envs, -1).clone()
        rate = torch.zeros_like(pose)
        pose[:, self.active] = q
        rate[:, self.active] = dq
        return pose, rate

    def sensors(self) -> tuple[torch.Tensor, ...]:
        d = self.sim.data
        q, dq = self.encoders()
        gyro, accel = d.sensordata[:, :3], d.sensordata[:, 3:]
        s = self.strength
        if not s:
            return q, dq, gyro, accel

        def noise(value: torch.Tensor, scale: float) -> torch.Tensor:
            if self.pattern is None:
                return scale * s * torch.randn_like(value)
            draw = torch.randn_like(value[: self.replicas])
            return (scale * self.pattern * draw).repeat(
                self.num_envs // self.replicas, 1
            )

        return (
            q + noise(q, 0.002),
            dq + noise(dq, 0.08),
            gyro + self.bias + noise(gyro, 0.012),
            accel + noise(accel, 0.20),
        )

    def capture(self) -> torch.Tensor:
        return corrupt(
            self.camera.capture(self.sim.wp_data), self.strength, self.pattern
        )

    def ended(self, clearance: torch.Tensor) -> torch.Tensor:
        """First finish or fall ends scoring for that world."""
        d = self.sim.data
        return (
            (clearance <= 0)
            | ((d.qvel[:, 0] < 1.2) & (not self.stop and not self.course.linked))
            | (d.qpos[:, 1].abs() > self.course.width / 2 - 0.5)
            | (d.qpos[:, 0] >= self.course.finish)
        )

    def set_target(
        self, target: torch.Tensor, retired: torch.Tensor | None = None
    ) -> None:
        if retired is not None:
            # The batch runs until the last skier finishes. Avoid simulating
            # long falls after termination. Callers keep the terminal sample
            # and exclude all following ticks from scores and training data.
            d = self.sim.data
            mask = retired[:, None]
            torch.where(mask, self.launch, d.qpos, out=d.qpos)
            d.qvel.masked_fill_(mask, 0)
            d.qacc_warmstart.masked_fill_(mask, 0)
            target = torch.where(mask, self.rest_target, target)
        if isinstance(self.snow, Booster):
            self.targets.copy_(target[:, self.order])
            return
        self.sim.data.ctrl[:] = target[:, self.order]

    def move(self, target: torch.Tensor, retired: torch.Tensor | None = None) -> None:
        self.set_target(target, retired)
        for _ in range(DECIMATION):
            self.sim.step()
        self.sim.forward()
