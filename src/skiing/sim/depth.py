"""Head-mounted stereo depth simulation on the same snow surface as the skis.

Only an H x W optical-axis depth image leaves the sensor. Both CPU and GPU
trace the same rays and account for the moving robot, poles and ski tips.
"""

import math
from typing import TYPE_CHECKING, Literal

import mujoco
import numpy as np
import torch
import warp as wp

from skiing.camera import FAR, HEIGHT, NEAR, WIDTH
from skiing.course import Course
from skiing.sim.model import SIDES
from skiing.sim.optics import pinhole
from skiing.sim.snow import _surface, pipe_parameters
from skiing.skis import SKI_HALF_THICKNESS, ski_layer

if TYPE_CHECKING:
    import mujoco_warp as mjw


@wp.func
def _piste(o: wp.vec3, d: wp.vec3, pieces: wp.array[wp.vec4]) -> float:
    """First positive intersection with the piecewise quadratic profile."""
    hit = float(7.0)  # noqa: UP018 - Warp mutable scalar inside the dynamic loop
    for i in range(pieces.shape[0]):
        p = pieces[i]
        dx = o[0] - p[0]
        a = 0.5 * p[3] * d[0] * d[0]
        b = (p[2] + p[3] * dx) * d[0] - d[2]
        c = p[1] + dx * (p[2] + 0.5 * p[3] * dx) - o[2]
        det = b * b - 4.0 * a * c
        if det >= 0.0:
            # The second root by Vieta's formula avoids cancellation on
            # nearly straight segments. Also handles a linear equation.
            q = -0.5 * (b + wp.copysign(wp.sqrt(det), b))
            lo, hi = float(-1.0e8), float(1.0e8)  # noqa: UP018
            if i > 0:
                lo = p[0]
            if i + 1 < pieces.shape[0]:
                hi = pieces[i + 1][0]
            if wp.abs(q) > 1.0e-9:
                t = c / q
                x = o[0] + t * d[0]
                if t > 0.0 and t < hit and x >= lo and x < hi:
                    hit = t
            if wp.abs(a) > 1.0e-9:
                t = q / a
                x = o[0] + t * d[0]
                if t > 0.0 and t < hit and x >= lo and x < hi:
                    hit = t
    return hit


@wp.func
def _bumps(o: wp.vec3, d: wp.vec3, pieces: wp.array[wp.vec4], bumps: wp.vec4) -> float:
    # Conservative sphere tracing. The bounds follow from the derivatives
    # of the staggered cosine field in _surface, including the lateral shift.
    p = pieces[0]
    closing = p[2] * d[0] - d[2]
    max_rate = closing + math.pi * bumps[0] * (
        (1.0 + 0.21 * math.pi) * wp.abs(d[0]) / bumps[1]
        + 0.84 * wp.abs(d[1]) / bumps[2]
    )
    if max_rate <= 0.0:
        return 7.0
    gap = o[2] - p[1] - p[2] * (o[0] - p[0]) - bumps[0]
    t = float(0.0)  # noqa: UP018
    if gap > 0.0:
        if closing <= 0.0:
            return 7.0
        t = gap / closing
    for _ in range(48):
        if t > FAR:
            break
        point = o + d * t
        gap = point[2] - _surface(point[0], point[1], pieces, bumps, wp.vec4())[0]
        if gap < 0.00002:
            return t
        t = t + gap / max_rate
    return 7.0


@wp.func
def _pipe(o: wp.vec3, d: wp.vec3, pieces: wp.array[wp.vec4], pipe: wp.vec4) -> float:
    # March from the camera to the first face, including the far wall.
    lo = float(0.0)  # noqa: UP018
    for i in range(48):
        hi = FAR * float(i + 1) / 48.0
        p = o + hi * d
        if _surface(p[0], p[1], pieces, wp.vec4(), pipe)[0] >= p[2]:
            for _ in range(12):
                mid = 0.5 * (lo + hi)
                q = o + mid * d
                if _surface(q[0], q[1], pieces, wp.vec4(), pipe)[0] < q[2]:
                    lo = mid
                else:
                    hi = mid
            return hi
        lo = hi
    return 7.0


@wp.func
def _rot(q: wp.quat) -> wp.quat:
    return wp.quat(q[1], q[2], q[3], q[0])


@wp.kernel
def _capsules(
    ids: wp.array[int],
    centers: wp.array[wp.vec3],
    axes: wp.array[wp.vec3],
    xpos: wp.array[wp.vec3, Literal[2]],
    xquat: wp.array[wp.quat, Literal[2]],
    points: wp.array[wp.vec3, Literal[2]],
    directions: wp.array[wp.vec3, Literal[2]],
):
    world, i = wp.tid()  # ty: ignore[not-iterable, invalid-assignment]
    body = ids[i]
    q = _rot(xquat[world, body])
    points[world, i] = xpos[world, body] + wp.quat_rotate(q, centers[i])  # ty: ignore[invalid-assignment]
    directions[world, i] = wp.quat_rotate(q, axes[i])  # ty: ignore[invalid-assignment]


@wp.func
def _capsule(
    center: wp.vec3, axis: wp.vec3, size: wp.vec2, ray: wp.vec3, hit: float
) -> float:
    """First hit on a finite cylinder with rounded ends. Ray has unit length."""
    r, h = size[0], size[1]
    b = wp.dot(center, ray)
    dist2 = wp.dot(center, center)
    if b + h + r < 0.0 or dist2 - b * b > (r + h) * (r + h):
        return hit
    u = wp.dot(axis, ray)
    v = wp.dot(axis, center)
    a = 1.0 - u * u
    along = b - u * v
    disc = along * along - a * (dist2 - v * v - r * r)
    if a > 1.0e-7 and disc >= 0.0:
        t = (along - wp.sqrt(disc)) / a
        if t > 0.0 and wp.abs(t * u - v) <= h:
            return wp.min(hit, t)
    nearest = hit
    for end in range(2):
        point = center + axis * (float(2 * end - 1) * h)
        projection = wp.dot(ray, point)
        delta = projection * projection - wp.dot(point, point) + r * r
        if delta >= 0.0:
            t = projection - wp.sqrt(delta)
            if t > 0.0:
                nearest = wp.min(nearest, t)
    return nearest


@wp.kernel
def _image(
    pieces: wp.array[wp.vec4],
    bumps: wp.vec4,
    pipe: wp.vec4,
    torso: int,
    offset: wp.vec3,
    rays: wp.array[wp.vec3],
    xpos: wp.array[wp.vec3, Literal[2]],
    xquat: wp.array[wp.quat, Literal[2]],
    centers: wp.array[wp.vec3, Literal[2]],
    axes: wp.array[wp.vec3, Literal[2]],
    sizes: wp.array[wp.vec2],
    ski_ids: wp.array[int],
    ski_mesh: wp.uint64,
    depth: wp.array[float, Literal[2]],
):
    world, pixel = wp.tid()  # ty: ignore[not-iterable, invalid-assignment]
    q = _rot(xquat[world, torso])
    o = xpos[world, torso] + wp.quat_rotate(q, offset)
    d = wp.quat_rotate(q, rays[pixel])
    if pipe[1] > 0.0:
        z = _pipe(o, d, pieces, pipe)  # ty: ignore[invalid-argument-type]
    elif bumps[0] > 0.0:
        z = _bumps(o, d, pieces, bumps)  # ty: ignore[invalid-argument-type]
    else:
        z = _piste(o, d, pieces)  # ty: ignore[invalid-argument-type]
    length = wp.length(d)
    ray = d / length
    hit = z * length
    for i in range(sizes.shape[0]):
        hit = _capsule(centers[world, i] - o, axes[world, i], sizes[i], ray, hit)
    for i in range(ski_ids.shape[0]):
        ski = ski_ids[i]
        rot = _rot(xquat[world, ski])
        local_o = wp.quat_rotate_inv(rot, o - xpos[world, ski])
        local_d = wp.quat_rotate_inv(rot, ray)
        query = wp.mesh_query_ray(ski_mesh, local_o, local_d, hit)  # ty: ignore[invalid-argument-type]
        if query.result:  # ty: ignore[missing-attribute]
            hit = query.t  # ty: ignore[missing-attribute]
    value = hit / length
    if value < NEAR or value > FAR:
        value = 0.0
    depth[world, pixel] = value  # ty: ignore[invalid-assignment]


class DepthCamera:
    """Raycast head depth into a reusable buffer. Call after a forward pass."""

    def __init__(
        self,
        model: mujoco.MjModel,
        course: Course,
        count: int = 1,
        device: str = "cpu",
        occlusion: bool = True,
    ):
        self.device = device
        camera_id = model.camera("robot/depth").id
        self.torso = int(model.cam_bodyid[camera_id])
        self.rays = wp.array(
            pinhole(model, camera_id).reshape(-1, 3), dtype=wp.vec3, device=device
        )
        self.offset = wp.vec3(*model.cam_pos[camera_id])
        self.pieces = wp.array(course.pieces, dtype=wp.vec4, device=device)
        self.bumps = wp.vec4(*course.bumps)
        self.pipe = pipe_parameters(course)
        # Both skis share one local-space mesh, including the upturned ends.
        # Robot links and poles continue to use their collision capsules.
        skis = [model.body(f"robot/{side}_ski").id for side in SIDES]
        self.ski_ids = wp.array(
            skis if occlusion else [], dtype=wp.int32, device=device
        )
        vertices, faces = ski_layer(-SKI_HALF_THICKNESS, SKI_HALF_THICKNESS)
        self.ski_mesh = wp.Mesh(
            points=wp.array(vertices, dtype=wp.vec3, device=device),
            indices=wp.array(
                faces[:, [0, 1, 2, 0, 2, 3]].ravel(), dtype=wp.int32, device=device
            ),
        )
        ids, centers, axes, sizes = [], [], [], []
        if occlusion:
            for i in np.flatnonzero(model.geom_contype):
                if model.geom_bodyid[i] == self.torso or model.geom_bodyid[i] in skis:
                    continue
                rotation = np.empty(9)
                mujoco.mju_quat2Mat(rotation, model.geom_quat[i])
                ids.append(model.geom_bodyid[i])
                centers.append(model.geom_pos[i])
                axes.append(rotation[2::3])
                sizes.append(model.geom_size[i, :2])
        self.ids = wp.array(ids, dtype=wp.int32, device=device)
        self.centers = wp.array(centers, dtype=wp.vec3, device=device)
        self.axes = wp.array(axes, dtype=wp.vec3, device=device)
        self.sizes = wp.array(sizes, dtype=wp.vec2, device=device)
        self.points = wp.empty((count, len(ids)), dtype=wp.vec3, device=device)
        self.directions = wp.empty_like(self.points)
        self.depth = wp.empty((count, WIDTH * HEIGHT), dtype=wp.float32, device=device)
        self.image = wp.to_torch(self.depth).view(count, HEIGHT, WIDTH)
        if device == "cpu":
            self.pos = wp.empty((count, model.nbody), dtype=wp.vec3, device=device)
            self.quat = wp.empty((count, model.nbody), dtype=wp.quat, device=device)
            self.pos_view = self.pos.numpy()
            self.quat_view = self.quat.numpy()

    def capture(self, data: "mjw.Data | mujoco.MjData") -> torch.Tensor:
        if isinstance(data, mujoco.MjData):
            self.pos_view[0] = data.xpos
            self.quat_view[0] = data.xquat
            pos, quat = self.pos, self.quat
        else:
            pos, quat = data.xpos, data.xquat
        if self.ids.size:
            wp.launch(
                _capsules,
                dim=self.points.shape,
                inputs=[
                    self.ids,
                    self.centers,
                    self.axes,
                    pos,
                    quat,
                    self.points,
                    self.directions,
                ],
                device=self.device,
            )
        wp.launch(
            _image,
            dim=self.depth.shape,
            inputs=[
                self.pieces,
                self.bumps,
                self.pipe,
                self.torso,
                self.offset,
                self.rays,
                pos,
                quat,
                self.points,
                self.directions,
                self.sizes,
                self.ski_ids,
                self.ski_mesh.id,
                self.depth,
            ],
            device=self.device,
        )
        return self.image


def corrupt(
    z: torch.Tensor, strength: float, pattern: torch.Tensor | None = None
) -> torch.Tensor:
    """Approximate stereo quantization, distance-dependent noise and pixel loss."""
    if not strength:
        return z.clone()
    if pattern is None:
        levels: float | torch.Tensor = strength
        sample = z
    else:
        # Share the noise draws, preserving each proposal's actual optical Z.
        z = z.unflatten(0, (-1, len(pattern)))
        levels = pattern[:, :, None]
        sample = z[0]
    depth = z + torch.randn_like(sample) * levels * (0.001 + 0.0015 * z.square())
    mask = (depth >= NEAR) & (depth <= FAR) & (torch.rand_like(sample) >= 0.04 * levels)
    noisy = torch.where(mask, (1000 * depth).round() * 0.001, 0.0)
    if pattern is None:
        return noisy
    return torch.where(pattern[:, :, None] == 0, z, noisy).flatten(0, 1)
