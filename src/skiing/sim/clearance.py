"""Meet the snow only through the skis and pole tips."""

import math

import mujoco
import numpy as np
import torch
from mjlab.asset_zoo.robots.unitree_g1 import g1_constants as g1
from mjlab.sim import Simulation
from mjlab.utils.lab_api.math import matrix_from_quat

from skiing.course import BIG_AIR, Course
from skiing.sim.model import robot_geoms


def speed_limits() -> np.ndarray:
    """Nominal rates in stock G1 encoder order, before removing the ankles."""
    leg = [g1.ACTUATOR_7520_14, g1.ACTUATOR_7520_22] * 2 + [g1.ACTUATOR_5020] * 2
    waist = [g1.ACTUATOR_7520_14] + [g1.ACTUATOR_5020] * 2
    arm = [g1.ACTUATOR_5020] * 5 + [g1.ACTUATOR_4010] * 2
    return np.array([a.velocity_limit for a in leg * 2 + waist + arm * 2])


def body_clearance(
    model: mujoco.MjModel, geoms: np.ndarray, course: Course
) -> np.ndarray:
    """Test each robot collision sphere and both ends/center of each capsule."""
    ids = robot_geoms(model)
    half_length = model.geom_size[ids, 1]
    radius = model.geom_size[ids, 0]
    # The last column is the local z axis, along a MuJoCo capsule.
    centers = geoms[:, :, :3]
    axis = geoms[:, :, 3:] * half_length[None, :, None]
    points = (
        centers[:, :, None, :] + axis[:, :, None, :] * np.array([-1, 0, 1])[:, None]
    )
    x, y, z = np.moveaxis(points, -1, 0)
    height, gx, gy = course.snow(x, y)
    gap = (z - height) / np.sqrt(1 + gx * gx + gy * gy)
    return (gap - radius[:, None]).min(axis=(1, 2))


class SnowClearance:
    """Collision samples shared across robot platforms."""

    def __init__(self, sim: Simulation, course: Course):
        self.sim = sim
        self.course = course
        self.jump = course.name == BIG_AIR.name
        model = sim.mj_model
        ids = robot_geoms(model)
        self.geom_ids = torch.as_tensor(ids, device=sim.device)
        sizes = torch.as_tensor(
            model.geom_size[ids], dtype=torch.float32, device=sim.device
        )
        self.radius = sizes[:, 0, None]
        self.axis = sizes[:, 1, None] * sizes.new_tensor([-1, 0, 1])
        self.pieces = torch.tensor(self.course.pieces, device=sim.device)

    def profile(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Batched profile for scoring. This function is outside the actor path."""
        if not self.jump and not self.course.pipe:
            grade = self.course.pieces[0][2]
            return x * grade, torch.full_like(x, grade)
        indices = torch.bucketize(
            x.contiguous(), self.pieces[1:, 0].contiguous(), right=True
        )
        x0, z, g, k = self.pieces[indices].unbind(-1)
        dx = x - x0
        return z + dx * (g + 0.5 * k * dx), g + k * dx

    def __call__(self) -> torch.Tensor:
        """Minimum distance to the snow across body spheres and capsule samples."""
        data = self.sim.data
        centers = data.geom_xpos[:, self.geom_ids]
        axis = matrix_from_quat(data.geom_xquat[:, self.geom_ids])[..., 2]
        x = centers[:, :, 0, None] + axis[:, :, 0, None] * self.axis
        z = centers[:, :, 2, None] + axis[:, :, 2, None] * self.axis
        y = centers[:, :, 1, None] + axis[:, :, 1, None] * self.axis
        gap = self.distance(x, y, z) - self.radius
        return gap.amin(dim=(1, 2))

    def distance(
        self, x: torch.Tensor, y: torch.Tensor, z: torch.Tensor
    ) -> torch.Tensor:
        """Signed distance to the local tangent plane, including the bump field."""
        if self.course.pipe:
            wall = self.course.pipe
            height, grade = self.profile(x)
            dx = (x - wall.exit).relu()
            s = y.abs() - wall.half_flat - 0.05 * dx.square()
            offset = s.clamp(0, wall.span)
            dz = (wall.radius**2 - offset.square()).sqrt()
            slope = torch.where(s < wall.span, offset / dz, 0.0)
            height = height + (wall.radius - dz)
            grade = grade - 0.1 * dx * slope
            normal = (1 + grade.square() + slope.square()).sqrt()
        elif self.course.bumps[0]:
            height, grade, gy = self.bump_surface(x, y)
            normal = (1 + grade.square() + gy.square()).sqrt()
        else:
            height, grade = self.profile(x)
            normal = (1 + grade.square()).sqrt()
        return (z - height) / normal

    def bump_surface(
        self, x: torch.Tensor, y: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Snow height and local derivatives at each point in the bump field."""
        height, grade = self.profile(x)
        h, length, width, onset = self.course.bumps
        a = (math.pi / length) * (x - onset).relu()
        s = a.sin()
        b = (2 * math.pi / width) * y - (math.pi / 2) * s
        row = 0.58 + 0.42 * b.cos()
        height += h * s.square() * row
        grade += (
            h
            * (math.pi / length)
            * a.cos()
            * s
            * (2 * row + 0.21 * math.pi * s * b.sin())
        )
        gy = -h * (0.84 * math.pi / width) * s.square() * b.sin()
        return height, grade, gy
