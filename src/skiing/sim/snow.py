"""Passive, ski-local snow forces, shared by native MuJoCo and mjlab.

This callback owns xfrc_applied on the skis, poles and pelvis (aerodynamic
drag). Nothing here is a control input. All forces are functions of physical
state and fixed or episode-randomized material properties.
"""

import math
from typing import TYPE_CHECKING, Literal

import mujoco
import numpy as np
import torch
import warp as wp

from skiing.course import Course
from skiing.sim.model import POLE_COM, SIDES
from skiing.skis import running_edge

if TYPE_CHECKING:
    import mujoco_warp as mjw

# Sliding coefficient, transverse grip multiplier, spring multiplier, drag kg/m.
MATERIAL = (0.035, 1.0, 1.0, 0.105)


@wp.func
def _surface(
    x: float, y: float, pieces: wp.array[wp.vec4], bumps: wp.vec4, pipe: wp.vec4
) -> wp.vec3:
    p = pieces[0]
    for i in range(1, pieces.shape[0]):
        if x >= pieces[i][0]:
            p = pieces[i]
    dx = x - p[0]
    z = p[1] + dx * (p[2] + 0.5 * dx * p[3])
    gx = p[2] + dx * p[3]
    if pipe[1] > 0.0:
        w, radius, lip, end = pipe[0], pipe[1], pipe[2], pipe[3]
        u = wp.max(x - end, 0.0)
        s = wp.abs(y) - w - 0.05 * u * u
        if s > 0.0:
            if s >= wp.sqrt(lip * (2.0 * radius - lip)):
                return wp.vec3(z + lip, gx, 0.0)
            dz = wp.sqrt(radius * radius - s * s)
            return wp.vec3(
                z + (radius - dz), gx - 0.1 * u * s / dz, wp.copysign(s / dz, y)
            )
    h = bumps[0]
    if h > 0.0 and x > bumps[3]:
        a = math.pi * (x - bumps[3]) / bumps[1]
        s = wp.sin(a)
        b = (2.0 * math.pi / bumps[2]) * y - (math.pi / 2.0) * s
        row = 0.58 + 0.42 * wp.cos(b)
        ds = (math.pi / bumps[1]) * wp.cos(a)
        gx = gx + h * ds * s * (2.0 * row + 0.21 * math.pi * s * wp.sin(b))
        gy = -h * (0.84 * math.pi / bumps[2]) * s * s * wp.sin(b)
        return wp.vec3(z + h * s * s * row, gx, gy)
    return wp.vec3(z, gx, 0.0)


# Force density per metre of immersed edge. Rounded to match the original
# total spring and damper response at 12 mm normal sink on a flat piste.
EDGE_STIFFNESS = 5626.0  # N/m²
EDGE_DAMPING = 220.44  # N s/m²
# Tangential stiffness per unit normal force (1/m), along and across the edge.
BASE_SHEAR = 32.0
EDGE_SHEAR = 80.0


@wp.func
def _immersed(start: float, middle: float, end: float) -> wp.vec4:
    """Intervals of positive snow height minus edge height, in [0, 1].

    A quadratic can cut both ends off a crest or leave two wet ends over
    a hollow. Clamping its roots also handles crossings outside the span.
    """
    a = 2.0 * (end + start - 2.0 * middle)
    b = end - start - a
    if wp.abs(a) < 1.0e-9:
        if start <= 0.0 and end <= 0.0:
            return wp.vec4()
        if start > 0.0 and end > 0.0:
            return wp.vec4(0.0, 1.0, 0.0, 0.0)
        cut = start / (start - end)
        if start > 0.0:
            return wp.vec4(0.0, cut, 0.0, 0.0)
        return wp.vec4(cut, 1.0, 0.0, 0.0)
    disc = b * b - 4.0 * a * start
    if disc <= 0.0:
        if a > 0.0:
            return wp.vec4(0.0, 1.0, 0.0, 0.0)
        return wp.vec4()
    q = -0.5 * (b + wp.copysign(wp.sqrt(disc), b))
    v = wp.clamp(q / a, 0.0, 1.0)
    w = wp.clamp(start / q, 0.0, 1.0)
    left = wp.min(v, w)
    right = wp.max(v, w)
    if a < 0.0:
        return wp.vec4(left, right, 0.0, 0.0)
    return wp.vec4(0.0, left, right, 1.0)


@wp.func
def _gap(
    point: wp.vec3, pieces: wp.array[wp.vec4], bumps: wp.vec4, pipe: wp.vec4
) -> float:
    return _surface(point[0], point[1], pieces, bumps, pipe)[0] - point[2]


@wp.func
def _shear(
    point: wp.vec3,
    velocity: wp.vec3,
    forward: wp.vec3,
    up: wp.vec3,
    surface: wp.vec3,
    params: wp.vec4,
    previous: wp.vec4,
) -> tuple[wp.vec4, wp.vec3]:
    """Elastic shear of a loaded strip of snow, with Coulomb yielding."""
    normal = wp.normalize(wp.vec3(-surface[1], -surface[2], 1.0))
    side = wp.normalize(wp.cross(normal, forward))
    along = wp.cross(side, normal)
    vt = velocity - normal * wp.dot(normal, velocity)
    blend = wp.clamp((0.42 - wp.length(vt)) / 0.29, 0.0, 1.0)
    if blend <= 0.0:
        return wp.vec4(), wp.vec3()
    # The stored point moves with the snow until yield. Measuring deformation
    # from positions keeps repeated forward() calls at one instant idempotent.
    delta = (point - wp.vec3(previous[0], previous[1], previous[2])) * previous[3]
    dx = params[0] / BASE_SHEAR
    dy = params[1] * (0.48 + 1.35 * wp.abs(wp.dot(up, side))) / EDGE_SHEAR
    x = wp.clamp(wp.dot(delta, along), -dx, dx)
    y = wp.clamp(wp.dot(delta, side), -dy, dy)
    anchor = point - x * along - y * side
    return wp.vec4(anchor[0], anchor[1], anchor[2], 1.0), wp.vec3(
        BASE_SHEAR * x, EDGE_SHEAR * y, blend
    )


@wp.func
def _traction(
    x: float,
    point: wp.vec3,
    velocity: wp.vec3,
    forward: wp.vec3,
    up: wp.vec3,
    surface: wp.vec3,
    sidecut: float,
    params: wp.vec4,
    shear: wp.vec3,
) -> tuple[wp.vec3, float]:
    """Unilateral normal pressure and friction per metre of loaded edge."""
    normal = wp.normalize(wp.vec3(-surface[1], -surface[2], 1.0))
    depth = wp.max(0.0, (surface[0] - point[2]) * normal[2])  # ty: ignore[not-subscriptable]
    spring = EDGE_STIFFNESS * params[2] * depth * (1.0 + 5.0 * depth)
    damping = EDGE_DAMPING * wp.min(1.0, 85.0 * depth)
    pressure = wp.max(0.0, spring - damping * wp.dot(velocity, normal))
    # Effective steering approximates ski flex. At rest a loaded edge can
    # sustain shear. Both forces vanish with the normal pressure.
    side = wp.normalize(wp.cross(normal, forward))
    edge = wp.dot(up, side)
    along = wp.normalize(wp.cross(side, normal) + sidecut * edge * x * side)
    across = wp.cross(normal, along)
    glide = params[0] * wp.tanh(wp.dot(velocity, along) / 0.2)
    grip = params[1] * (0.48 + 1.35 * wp.abs(edge))
    skid = grip * wp.tanh(wp.dot(velocity, across) / 0.42)
    if shear[2] > 0.0:
        sx = wp.clamp(shear[0] + 1.8 * wp.dot(velocity, along), -params[0], params[0])
        sy = wp.clamp(shear[1] + 3.8 * wp.dot(velocity, across), -grip, grip)
        glide = wp.lerp(glide, sx, shear[2])
        skid = wp.lerp(skid, sy, shear[2])
    return pressure * (normal - glide * along - skid * across), pressure


@wp.func
def _edge_wrench(
    rail: wp.array[wp.vec3],
    pieces: wp.array[wp.vec4],
    bumps: wp.vec4,
    pipe: wp.vec4,
    sidecut: float,
    params: wp.vec4,
    origin: wp.vec3,
    rot: wp.quat,
    linear: wp.vec3,
    omega: wp.vec3,
    anchors: wp.array[wp.vec4, Literal[2]],
    ski: int,
) -> tuple[wp.vec3, wp.vec3, float]:
    forward = wp.vec3(wp.quat_rotate(rot, wp.vec3(1.0, 0.0, 0.0)))
    up = wp.vec3(wp.quat_rotate(rot, wp.vec3(0.0, 0.0, 1.0)))
    force = wp.vec3()
    torque = wp.vec3()
    load = float(0.0)  # noqa: UP018 - Warp dynamic loop accumulator
    for sign in range(2):
        mirror = wp.vec3(1.0, float(2 * sign - 1), 1.0)
        for j in range(1, rail.shape[0]):
            local = wp.cw_mul(rail[j - 1], mirror)
            delta = wp.cw_mul(rail[j] - rail[j - 1], mirror)
            r0 = wp.vec3(wp.quat_rotate(rot, local))
            dr = wp.vec3(wp.quat_rotate(rot, delta))
            point = origin + r0
            slot = sign * (rail.shape[0] - 1) + j - 1
            centre_arm = r0 + 0.5 * dr
            velocity = linear + wp.cross(omega, centre_arm)
            anchor = wp.vec4()
            shear = wp.vec3()
            if wp.length_sq(velocity) < 1.0:
                p_mid = origin + centre_arm
                anchor, shear = _shear(
                    p_mid,
                    velocity,
                    forward,
                    up,
                    _surface(p_mid[0], p_mid[1], pieces, bumps, pipe),
                    params,
                    anchors[slot, ski],
                )
            prior_load = load
            # Split at every terrain join in travel order. In particular the
            # corner of the jump lip can support the interior of a dry-ended span.
            lo = float(0.0)  # noqa: UP018
            for k in range(1, pieces.shape[0] + 1):
                hi = float(1.0)  # noqa: UP018
                if k < pieces.shape[0]:
                    boundary = k if dr[0] >= 0.0 else pieces.shape[0] - k
                    if dr[0] == 0.0:
                        continue
                    hi = (pieces[boundary][0] - point[0]) / dr[0]
                    if hi <= lo or hi >= 1.0:
                        continue
                # Exact quadratic on piste sections, a local quadratic
                # approximation on moguls (<=24 mm running, <=42 mm tips).
                wet = _immersed(
                    _gap(point + lo * dr, pieces, bumps, pipe),
                    _gap(point + (0.5 * (lo + hi)) * dr, pieces, bumps, pipe),
                    _gap(point + hi * dr, pieces, bumps, pipe),
                )
                for part in range(2):
                    a = wet[2 * part]
                    b = wet[2 * part + 1]
                    if b <= a:
                        continue
                    centre = lo + 0.5 * (hi - lo) * (a + b)
                    half = 0.5 * (hi - lo) * (b - a)
                    # Gauss-Legendre weights have units of metres. Splitting
                    # a straight edge does not multiply its stiffness.
                    ds = half * wp.length(delta)
                    for node in range(2):
                        u = centre + half * float(2 * node - 1) / wp.sqrt(3.0)
                        r = r0 + u * dr
                        p = origin + r
                        traction, pressure = _traction(
                            local[0] + u * delta[0],
                            p,
                            linear + wp.cross(omega, r),
                            forward,
                            up,
                            _surface(p[0], p[1], pieces, bumps, pipe),
                            sidecut,
                            params,
                            shear,
                        )
                        force = force + ds * traction
                        torque = torque + wp.cross(r, ds * traction)
                        load = load + ds * pressure
                lo = hi
            anchors[slot, ski] = anchor if load > prior_load else wp.vec4()  # ty: ignore[invalid-assignment]
    return force, torque, load


@wp.kernel
def _snow(
    ids: wp.array[int],
    pieces: wp.array[wp.vec4],
    bumps: wp.vec4,
    pipe: wp.vec4,
    rail: wp.array[wp.vec3],
    sidecut: float,
    pole_length: float,
    material: wp.array[wp.vec4],
    xipos: wp.array[wp.vec3, Literal[2]],
    xquat: wp.array[wp.quat, Literal[2]],
    com: wp.array[wp.vec3, Literal[2]],
    cvel: wp.array[wp.spatial_vectorf, Literal[2]],
    wrench: wp.array[wp.spatial_vectorf, Literal[2]],
    loads: wp.array[float, Literal[2]],
    poles: wp.array[float, Literal[2]],
    anchors: wp.array[wp.vec4, Literal[2]],
):
    # Warp specializes the index count and device array writes at compile time.
    world, index = wp.tid()  # ty: ignore[not-iterable, invalid-assignment]
    body = ids[index]
    origin = xipos[world, body]
    vel = cvel[world, body]
    omega = wp.vec3(vel[0], vel[1], vel[2])
    # MuJoCo spatial velocities use the tree COM as reference point.
    linear = wp.vec3(vel[3], vel[4], vel[5]) + wp.cross(
        omega, origin - com[world, ids[2]]
    )
    params = material[world]
    force = wp.vec3()
    torque = wp.vec3()
    if index == 2:
        force = -params[3] * wp.length(linear) * linear
    elif index >= 3:
        # Include the load at the ferrule and stiffen when the basket catches.
        # The resulting moment is transmitted through the wrist servos.
        q = xquat[world, body]
        rot = wp.quat(q[1], q[2], q[3], q[0])
        r = wp.quat_rotate(rot, wp.vec3(0.0, 0.0, POLE_COM - pole_length))
        point = origin + r
        surface = _surface(point[0], point[1], pieces, bumps, pipe)
        normal = wp.normalize(wp.vec3(-surface[1], -surface[2], 1.0))
        depth = (surface[0] - point[2]) * normal[2]  # ty: ignore[not-subscriptable]
        poles[world, index - 3] = 0.0  # ty: ignore[invalid-assignment]
        if depth > 0.0:
            v = linear + wp.cross(omega, r)
            vn = wp.dot(v, normal)
            slide = v - vn * normal
            compression = 370.0 * depth + 2200.0 * wp.max(0.0, depth - 0.052)
            fn = wp.max(
                0.0, params[2] * compression - 7.0 * wp.min(1.0, depth * 100.0) * vn
            )
            force = fn * (normal - 0.32 * slide / wp.sqrt(0.04 + wp.dot(slide, slide)))
            torque = wp.cross(r, force)
            poles[world, index - 3] = fn  # ty: ignore[invalid-assignment]
    else:
        q = xquat[world, body]
        # MuJoCo stores wxyz, Warp's rotation helpers take xyzw.
        rot = wp.quat(q[1], q[2], q[3], q[0])
        force, torque, load = _edge_wrench(
            rail,
            pieces,
            bumps,
            pipe,
            sidecut,
            params,
            origin,
            rot,
            linear,
            omega,
            anchors,
            2 * world + index,
        )
        loads[world, index] = load  # ty: ignore[invalid-assignment]
    wrench[world, body] = wp.spatial_vectorf(  # ty: ignore[invalid-assignment]
        force[0], force[1], force[2], torque[0], torque[1], torque[2]
    )


def pipe_parameters(course: Course) -> wp.vec4:
    wall = course.pipe
    if wall is None:
        return wp.vec4()
    return wp.vec4(wall.half_flat, wall.radius, wall.height, wall.exit)


class Snow:
    """Attach the contact law to mjlab before the first reset."""

    def __init__(self, model: mujoco.MjModel, course: Course, count: int, device: str):
        ids = [model.body(f"robot/{side}_ski").id for side in SIDES]
        ids.append(int(model.body_rootid[ids[0]]))
        ids.extend(model.body(f"robot/{side}_pole").id for side in SIDES)
        self.ids = wp.array(ids, dtype=wp.int32, device=device)
        self.bumps = wp.vec4(*course.bumps)
        self.pipe = pipe_parameters(course)
        self.rail = wp.array(running_edge(), dtype=wp.vec3, device=device)
        self.sidecut = course.sidecut
        self.pole_length = course.pole_length
        self.poles = wp.zeros((count, 2), dtype=wp.float32, device=device)
        self.pieces = wp.array(course.pieces, dtype=wp.vec4, device=device)
        self.material = wp.array(
            np.tile(MATERIAL, (count, 1)), dtype=wp.vec4, device=device
        )
        self.loads = wp.zeros((count, 2), dtype=wp.float32, device=device)
        self.anchors = wp.zeros(
            (2 * (len(self.rail) - 1), count * 2), dtype=wp.vec4, device=device
        )

    def __call__(self, model: "mjw.Model", data: "mjw.Data") -> None:
        wp.launch(
            _snow,
            dim=(data.nworld, 5),
            inputs=[
                self.ids,
                self.pieces,
                self.bumps,
                self.pipe,
                self.rail,
                self.sidecut,
                self.pole_length,
                self.material,
                data.xipos,
                data.xquat,
                data.subtree_com,
                data.cvel,
                data.xfrc_applied,
                self.loads,
                self.poles,
                self.anchors,
            ],
            device=self.ids.device,
        )

    def tensors(self) -> tuple[torch.Tensor, torch.Tensor]:
        return wp.to_torch(self.material), wp.to_torch(self.loads)


class NativeSnow(Snow):
    """Apply the identical Warp kernel between native mj_step1 and mj_step2."""

    def __init__(self, model: mujoco.MjModel, course: Course):
        super().__init__(model, course, 1, "cpu")
        shape = (1, model.nbody)
        self._buffers = [
            wp.zeros(shape, dtype=dtype, device="cpu")
            for dtype in (
                wp.vec3,
                wp.quat,
                wp.vec3,
                wp.spatial_vectorf,
                wp.spatial_vectorf,
            )
        ]
        self._pos, self._rot, self._com, self._vel, self._out = (
            buf.numpy()[0] for buf in self._buffers
        )
        self._launch = wp.launch(
            _snow,
            dim=(1, 5),
            inputs=[
                self.ids,
                self.pieces,
                self.bumps,
                self.pipe,
                self.rail,
                self.sidecut,
                self.pole_length,
                self.material,
                *self._buffers,
                self.loads,
                self.poles,
                self.anchors,
            ],
            device="cpu",
            record_cmd=True,
        )

    def apply(self, data: mujoco.MjData) -> None:
        self._pos[:] = data.xipos
        self._rot[:] = data.xquat
        self._com[:] = data.subtree_com
        self._vel[:] = data.cvel
        self._launch.launch()
        data.xfrc_applied[:] = self._out
