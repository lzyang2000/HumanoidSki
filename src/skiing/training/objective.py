"""Closed-loop objectives. Only the training score uses simulation state."""

import math

import numpy as np
import torch
from mjlab.utils.lab_api.math import matrix_from_quat

from skiing.control import CONTROL_DT
from skiing.metrics import SPINS
from skiing.sim.batch import Batch
from skiing.sim.clearance import SnowClearance
from skiing.sim.model import POLE_COM
from skiing.skis import HALF_SHOULDER, HALF_WAIST, SHOULDER_X, SKI_HALF_THICKNESS


class Objective:
    def __init__(
        self,
        rig: Batch,
        rotation: bool = False,
        plants: bool = False,
        sustain: bool = False,
        weave: bool = False,
        technique: bool = False,
        angulation: bool = False,
        pressure: bool = False,
        consistency: bool = False,
        refine: bool = False,
        timing: bool = False,
    ):
        self.refine = refine
        self.timing = timing
        self.technique = technique
        self.angulation = angulation
        self.pressure = pressure
        self.consistency = consistency
        self.weave = weave
        self.sustain = sustain
        self.plants = plants
        self.rotation = rotation
        self.rig = rig
        m = rig.host.model
        self.weight = float(m.body_mass.sum() * np.linalg.norm(m.opt.gravity))
        self.low, self.high = rig.rest.new_tensor(m.jnt_range[1:].T)
        self.cap = rig.rest.new_tensor(m.actuator_forcerange[:, 1])
        self.rate = rig.rest.new_tensor(rig.host.rates)
        self.slots = torch.arange(rig.sim.wp_data.naconmax, device=rig.device)

    def limits(self) -> tuple[torch.Tensor, torch.Tensor]:
        rig = self.rig
        d = rig.sim.data
        active = self.slots < d.nacon
        contact = torch.zeros_like(d.qpos[:, 0])
        contact.scatter_reduce_(
            0,
            torch.where(active, d.contact.worldid, 0).long(),
            torch.where(active, -d.contact.dist, 0.0),
            reduce="amax",
        )
        q = d.qpos[:, 7:]
        margin = torch.minimum(q - self.low, self.high - q).amin(1)
        return margin, contact


class Air(Objective):
    def frame(self) -> torch.Tensor:
        rig = self.rig
        d = rig.sim.data
        skis = matrix_from_quat(d.xquat[:, rig.ski_ids])
        torso = matrix_from_quat(d.xquat[:, rig.torso])
        pitch = torch.atan2(-skis[:, :, 2, 0], skis[:, :, 0, 0])
        yaw = torch.atan2(skis[:, :, 1, 0], skis[:, :, 0, 0])
        axis = torch.nn.functional.normalize(skis[:, :, :, 1].mean(1), dim=1)
        spacing = (
            (d.xipos[:, rig.ski_ids[0]] - d.xipos[:, rig.ski_ids[1]]) * axis
        ).sum(1)
        angle = ((skis[:, 0, :, 0] - skis[:, 1, :, 0]) * axis).sum(1)
        room, contact = self.limits()
        qj = rig.encoders()[0]
        _, grade = rig.gap.profile(d.qpos[:, 0])
        upright = (torso[:, 2, 2] - grade * torso[:, 0, 2]) / (
            1 + grade.square()
        ).sqrt()
        if self.rotation:
            upright = torso[:, 2, 2]
        knee = qj[:, [3, 9]].amin(1)
        spread = torch.minimum(
            qj[:, 1] - qj[:, 7],
            (qj[:, 16] - qj[:, 23] + (math.pi if rig.name == "t2" else 0)) * 0.5,
        )
        return torch.stack(
            (
                d.qpos[:, 0],
                d.qpos[:, 1],
                d.qvel[:, 0],
                rig.gap(),
                upright,
                rig.loads.sum(1),
                rig.loads.amin(1),
                spacing - SHOULDER_X * angle.abs(),
                room,
                contact,
                (d.actuator_force.abs() / self.cap).amax(1),
                *yaw.unbind(1),
                *pitch.unbind(1),
                (d.qvel[:, 6:].abs() / self.rate).amax(1),
                knee,
                spread,
                qj[:, 12].abs(),
            ),
            1,
        )

    def score(
        self, frames: torch.Tensor, name: str
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        loss, stats = landing_score(
            frames, name, self.rig.gap, self.weight, self.rotation
        )
        return loss, stats


def landing_score(
    frames: torch.Tensor,
    name: str,
    snow: SnowClearance,
    weight: float,
    rotation: bool = False,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Training reward measured using simulated ski contact and landing errors."""
    x, y, speed, gap, upright, normal, support, space, margin, contact, effort = frames[
        :, :, :11
    ].unbind(2)
    yaw = frames[:, :, 11:13]
    pitch = frames[:, :, 13:15]
    tick = torch.arange(len(x), device=x.device)[:, None]
    world = torch.arange(x.shape[1], device=x.device)
    stop = (x >= 30) | (gap <= 0) | (y.abs() > 5.5) | (speed < 1.2)
    stop[-1] = True
    end = stop.long().argmax(0)
    active = tick <= end
    landing = (x > 4) & (normal >= 5) & active
    touch = landing.long().argmax(0)
    if rotation:
        touch = torch.where(landing.any(0), touch, end)
    both = ((tick >= touch) & (tick <= touch + 10) & active & (support > 15)).any(0)
    tail = (tick > end - 25) & active
    _, grade = snow.profile(x[touch, world])

    def unwrap(angle: torch.Tensor) -> torch.Tensor:
        delta = angle.diff(dim=0, prepend=torch.zeros_like(angle[:1]))
        return torch.atan2(delta.sin(), delta.cos()).cumsum(0)[touch, world]

    spin = name in SPINS
    target = 2 * math.pi * {"frontflip": 1, "backflip": -1}.get(name, 0)
    if spin:
        az = unwrap(yaw) - math.radians(int(name))
        tilt = pitch[touch, world]
    else:
        az = yaw[touch, world]
        tilt = unwrap(pitch) - target
    yaw_error = az.abs().amax(1)
    pitch_error = (tilt + grade.atan()[:, None]).abs().amax(1)
    peak = torch.where(active, normal, 0.0).amax(0) / weight
    room = torch.where(active, margin, 1.0).amin(0)
    narrow = torch.where(active, space, 1.0).amin(0)
    collision = torch.where(active, contact, 0.0).amax(0)
    travel = x[end, world]
    finish = (travel >= 30) & (gap[end, world] > 0)
    stable = (upright[end, world] > 0.75) & (yaw[end, world].abs().amax(1) < 0.60)
    supported = ((support > 15) & tail).sum(0) >= 18
    separate = ((space > 0.10) & tail).sum(0) >= 20
    speed_peak = torch.where(active, frames[:, :, 15], 0.0).amax(0)
    air = (normal < 5) & (x > 0) & (x < 14) & active
    enough = air.sum(0) >= 39
    pose = torch.zeros_like(room)
    if name in ("tuck", "spread", "shifty"):
        idx, level = {"tuck": (16, 1.6), "spread": (17, 1.03), "shifty": (18, 0.84)}[
            name
        ]
        pose = (level - torch.where(air, frames[:, :, idx], 0.0).amax(0)).relu()
    clean = (room > 0) & (collision <= 0) & (speed_peak <= 1.0)
    good = (
        finish
        & stable
        & enough
        & (pose <= 0)
        & both
        & supported
        & separate
        & clean
        & (yaw_error < 0.45)
        & (pitch_error < 0.45)
    )
    # Learn angular momentum before refining the direction of the ride-out.
    balance = (
        1.3 * (~stable)
        if rotation and (spin or target)
        else 3.0 * (~stable) + 6.0 * (0.89 - upright[end, world]).relu()
    )
    loss = (
        5 * (~finish).float()
        + 2.2 * (~good)
        + balance
        + 0.8 * (~supported)
        + 0.6 * (~separate)
        + 0.8 * (~both)
    )
    loss += 4.5 * yaw_error.clamp_max(1.6) + 3.0 * pitch_error.clamp_max(1.0)
    loss += 3.0 * (yaw_error - 0.25).relu().clamp_max(1.0)
    loss += (
        2 * (~clean)
        + 220 * collision.clamp_max(0.015)
        + 19 * (0.041 - room).relu().clamp_max(0.18)
    )
    if name != "tuck":
        loss += 20 * (0.132 - narrow).relu().clamp_max(0.16)
    loss += 0.32 * (peak - 4.1).relu().clamp_max(6) + 0.04 * peak.clamp_max(10)
    loss += (
        0.1 * y[end, world].abs()
        + 0.35 * ((effort > 0.9999) & active).sum(0) * CONTROL_DT
    )
    loss += (
        3 * (~enough)
        + 5 * (speed_peak - 0.92).relu().clamp_max(1)
        + 12 * pose
        + 2 * (pose > 0)
    )
    loss += 0.22 * (30 - travel).relu() + 0.40 * (10.5 - x[touch, world]).relu()
    loss += 0.5 * (yaw_error + pitch_error).clamp_max(12)
    if rotation and (spin or target):
        # Successful upright glides otherwise form a local optimum when a
        # new body lacks the angular momentum for the requested rotation.
        error = yaw_error if spin else pitch_error
        loss = loss + 5.0 * error.clamp_max(8) + 9 * (error > 1.5)
        loss += 4 * (~landing.any(0)) + 1.5 * (~both)
    stats = dict(
        finish=finish,
        clean=clean,
        passed=good,
        yaw=yaw_error,
        tilt=pitch_error,
        load=peak,
    )
    return loss, stats


class CrossTuck(Air):
    """Reward a sustained reach to the left ski with both skis crossed in flight."""

    def __init__(self, rig: Batch, *, rotation: bool = False):
        super().__init__(rig, rotation=rotation)
        palm = rig.host.model.geom("robot/left_hand_collision")
        self.palm = palm.id
        self.radius = float(palm.size[0])
        self.samples = rig.rest.new_tensor([-1, -0.5, 0, 0.5, 1]) * float(palm.size[1])

    def frame(self) -> torch.Tensor:
        d = self.rig.sim.data
        skis = matrix_from_quat(d.xquat[:, self.rig.ski_ids])
        cosine = (skis[:, 0, :, 0] * skis[:, 1, :, 0]).sum(1)
        relative = d.geom_xpos[:, self.palm] - d.xipos[:, self.rig.ski_ids[0]]
        axis = matrix_from_quat(d.geom_xquat[:, self.palm])[:, :, 2]
        # Sample the hand capsule in the left ski's frame. Stay between
        # the rockers. MuJoCo still handles the full collision meshes.
        samples = relative[:, None, :] + self.samples[:, None] * axis[:, None, :]
        x, y, z = (samples @ skis[:, 0]).abs().unbind(2)
        width = (
            HALF_WAIST
            + (HALF_SHOULDER - HALF_WAIST)
            * (x.clamp_max(SHOULDER_X) / SHOULDER_X).square()
        )
        distance = (
            torch.stack((x - SHOULDER_X, y - width, z - SKI_HALF_THICKNESS), -1)
            .relu()
            .norm(dim=2)
        )
        gap = distance.amin(1) - self.radius
        return torch.cat((super().frame(), cosine[:, None], gap[:, None]), 1)

    def score(
        self, frames: torch.Tensor, name: str
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        loss, stats = super().score(frames, name)
        if name != "tuck":
            return loss, stats
        air = (frames[:, :, 5] < 5) & (frames[:, :, 0] > 0) & (frames[:, :, 0] < 12)
        # Only contiguous windows in mid-air qualify. Keep a small gap so
        # closing the hand onto an edge never requires penetrating the ski.
        cosine, gap = frames[:, :, -2:].unbind(2)
        error = 20 * (gap - 0.007).abs() + 2.8 * (cosine - 0.035).relu()
        window = round(0.2 / CONTROL_DT)
        cost = torch.where(air, error, 7.0).unfold(0, window, 1).mean(-1).amin(0)
        stats.update(
            reach_mm=torch.where(air, gap, 1.0).amin(0) * 1000,
            cross=torch.where(air, cosine, 1.0).amin(0).clamp(-1, 1).acos().rad2deg(),
        )
        return loss + 1.6 * cost, stats


class Ground(Objective):
    """Reward measured edging, linked arcs, flexion and isolated pole touches."""

    def frame(self) -> torch.Tensor:
        r = self.rig
        d = r.sim.data
        skis = matrix_from_quat(d.xquat[:, r.ski_ids])
        torso = matrix_from_quat(d.xquat[:, r.torso])
        binding = d.xipos[:, r.ski_ids]
        v = d.cvel[:, r.ski_ids]
        velocity = v[:, :, 3:] + torch.linalg.cross(
            v[:, :, :3], binding - d.subtree_com[:, r.root, None]
        )
        slope = r.course.pieces[0][2]
        normal = math.hypot(1, slope)
        forward = torch.asin(
            ((slope * torso[:, 0, 0] - torso[:, 2, 0]) / normal).clamp(-1, 1)
        )
        bank = torch.atan2(
            slope * skis[:, :, 0, 1] - skis[:, :, 2, 1],
            skis[:, :, 2, 2] - slope * skis[:, :, 0, 2],
        )
        if self.timing and r.course.bumps[0]:
            # Shallow turns over bumps can look flat in the overall slope
            # frame. Measure the actual edge angle at each binding instead.
            _, gx, gy = r.gap.bump_surface(binding[..., 0], binding[..., 1])
            up = torch.stack((-gx, -gy, torch.ones_like(gx)), -1)
            bank = torch.atan2(
                -(skis[..., 1] * up).sum(-1), (skis[..., 2] * up).sum(-1)
            )
        heading = torch.atan2(
            skis[:, :, 1, 0] * normal, skis[:, :, 0, 0] + slope * skis[:, :, 2, 0]
        )
        path = torch.atan2(
            velocity[:, :, 1] * normal, velocity[:, :, 0] + slope * velocity[:, :, 2]
        )
        room, contact = self.limits()
        knees = d.qpos[:, r.q[[3, 7]]]
        tips = (
            d.xipos[:, r.pole_ids]
            + (POLE_COM - r.course.pole_length)
            * matrix_from_quat(d.xquat[:, r.pole_ids])[..., 2]
        )
        tip = tips - binding
        along = (tip * skis[:, :, :, 0]).sum(2)
        out = tip[:, :, 1] * skis[:, :, 0, 0] - tip[:, :, 0] * skis[:, :, 1, 0]
        out[:, 1].neg_()
        reach = ()
        if self.technique and self.plants:
            reach = r.gap.distance(*tips.unbind(-1)).unbind(1)
        return torch.stack(
            (
                d.qpos[:, 0],
                d.qpos[:, 1],
                d.qvel[:, 0],
                r.gap(),
                room,
                contact,
                (d.qvel[:, 6:].abs() / self.rate).amax(1),
                (d.actuator_force.abs() / self.cap).amax(1),
                *r.loads.unbind(1),
                *r.poles.unbind(1),
                *knees.unbind(1),
                *bank.unbind(1),
                (path - heading).abs().mean(1),
                path.mean(1),
                forward,
                torch.atan2(torso[:, 1, 0], torso[:, 0, 0]),
                *binding.mean(1)[:, :2].unbind(1),
                *along.unbind(1),
                *out.unbind(1),
                *reach,
                binding[:, :, 2].mean(1) - slope * binding[:, :, 0].mean(1),
            ),
            dim=1,
        )

    def score(
        self, frames: torch.Tensor, name: str
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        (
            x,
            y,
            speed,
            gap,
            margin,
            contact,
            rate,
            effort,
            left,
            right,
            lp,
            rp,
            lk,
            rk,
            lb,
            rb,
            slip,
            path,
            lean,
            chest,
            bx,
            by,
        ) = frames[:, :, :22].unbind(2)
        course = self.rig.course
        carve, short, bumps = (
            course.name == s for s in ("carving", "slalom", "moguls")
        )
        stop = (
            (x >= course.finish)
            | (gap <= 0)
            | (y.abs() > course.width / 2 - 0.5)
            | (speed < 1.2)
        )
        stop[-1] = True
        end = stop.long().argmax(0)
        t = torch.arange(len(x), device=x.device)[:, None]
        active = t <= end

        def last(v: torch.Tensor) -> torch.Tensor:
            return v.gather(0, end[None])[0]

        def maximum(v: torch.Tensor) -> torch.Tensor:
            return torch.where(active, v, 0).amax(0)

        def mean(v: torch.Tensor) -> torch.Tensor:
            return torch.where(active, v, 0).sum(0) / (end + 1)

        progress = last(x).clamp(0, course.finish)
        finish = (progress >= course.finish) & (last(gap) > 0)
        room = torch.where(active, margin, 1.0).amin(0)
        hit = maximum(contact)
        peak = maximum(rate)
        clean = (room > 0) & (hit <= 0) & (peak <= 1.0)
        drift = maximum(y.abs())
        support = mean((left + right > 15) if bumps else ((left > 15) & (right > 15)))
        bank = (lb + rb) * 0.5
        threshold = 0.61 if carve else 0.40 if short else 0.14
        edged = active & (bank.abs() > threshold) & (left + right > 15)
        count = edged.sum(0).clamp_min(1)

        def edged_mean(v: torch.Tensor) -> torch.Tensor:
            return torch.where(edged, v, 0).sum(0) / count

        sign = bank.sign()
        outside = edged_mean(
            torch.where(bank > 0, right, left) / (left + right).clamp_min(1)
        )
        diff = edged_mean((lk - rk) * sign)
        edge = maximum(bank.abs())
        high = torch.where(edged, t, 0).cummax(0).values
        sides = sign.gather(0, high)
        turns = ((sides[1:] * sides[:-1] < 0) & active[1:]).sum(0) + edged.any(0)
        swing = ((path[6:] - path[:-6]).abs().clamp_max(0.45) * active[6:]).sum(0) / 6
        # A brief tap near an edge change gets credit only on the new inside ski.
        send = torch.stack((lp, rp), 2) > 2
        side = torch.stack((bank, -bank), 2)
        good = (side[12:] > 0.14) & (side[:-12] < -0.14)
        touch = send[6:-6] & ~send[5:-7] & active[6:-6, :, None]
        geometry = torch.zeros_like(drift)
        if self.plants:
            along = frames[:, :, 22:24]
            out = frames[:, :, 24:26]
            # Penalize trailing the pole behind the boot even when the
            # timing is correct. Include near-misses around the turn.
            reach = (0.085 - out).relu() + (-0.30 - along).relu()
            close = good & active[6:-6, :, None]
            geometry = torch.where(close, reach[6:-6], 0).sum((0, 2)) / close.sum(
                (0, 2)
            ).clamp_min(1)
            if self.technique:
                height = frames[:, :, 26:28]
                # Score near misses as well as actual touches. Penalize the
                # worse hand so that good one-sided plants cannot hide it.
                miss = reach + 1.5 * (height - 0.015).relu()
                error = torch.where(close, miss[6:-6], 0).sum(0) / close.sum(
                    0
                ).clamp_min(1)
                geometry += error.mean(1) + 0.6 * error.amax(1)
            good = good & (out[6:-6] > 0.06) & (along[6:-6] > -0.38)
            touch = touch & ~send[12:]
        hits = (good & touch).sum(0)
        plants = hits.sum(1).clamp_max(10)
        duration = mean((lp + rp) > 1)
        load = maximum(left + right) / self.weight
        loss = (
            14 * (~finish)
            + 19 * (1 - progress / course.finish)
            + 5 * (~clean)
            + 30 * (0.029 - room).relu().clamp_max(0.18)
            + 270 * hit.clamp_max(0.015)
            + 6 * (peak - 0.95).relu().clamp_max(1)
            + 3 * (support < 0.90)
            + 18 * (0.965 - support).relu()
            + 0.45 * (load - 3.3).relu().clamp_max(4)
            + 1.2 * mean(effort >= 0.9999)
            + 2 * (0.02 - torch.where(active, gap, 1).amin(0)).relu().clamp_max(0.1)
        )
        if not bumps and (carve or short):
            # Flex at the hips. Leave room to absorb bumps and keep the chest
            # forward through the edge transition as well as the apex.
            loss += 24 * mean((0.24 - lean).relu()) + 12 * mean((lean - 0.63).relu())
            loss += 7 * maximum((-0.015 - lean).relu())
            loss += 4 * maximum((lean - 0.83).relu())
        if self.timing:
            timing_cost, taps = plant_timing(
                side,
                frames[:, :, 10:12],
                frames[:, :, 22:28],
                active,
                3 if carve else 4 if bumps else 5,
                bilateral=bumps and self.consistency,
            )
            loss += timing_cost
            plants = taps.sum(1)
        stats_turns = turns
        if self.sustain:
            # Penalize dying oscillations. A rolling window has no prescribed
            # phase or turn direction. It has to cover both sides of an arc.
            window = 109 if carve else 74 if short else 90
            extent = 1.19 if carve else 0.87 if short else 0.48
            windows = bank.unfold(0, window, 15)
            valid = active[window - 1 :: 15]
            width = windows.amax(2) - windows.amin(2)
            missing = (extent - width).relu()
            loss += 10 * (missing * valid).sum(0) / valid.sum(0).clamp_min(1) + 3 * (
                missing * valid
            ).amax(0)
            loss += (
                7
                * (
                    (0.52 if carve else 0.38 if short else 0.22) - mean(bank.abs())
                ).relu()
            )
            if carve or short:
                accepted, extent_cost = arc_quality(bank, path, edged, active, carve)
                stats_turns = accepted
                loss += (
                    0.78 * ((5 if carve else 9) - accepted).relu() + 1.25 * extent_cost
                )
        if self.plants:
            loss += (
                5.0 * geometry
                + 0.19 * ((5 if carve else 9) - plants).relu()
                + 2.4 * (duration - 0.13).relu()
            )
        if self.technique and self.plants:
            shortage = ((3 if carve else 5) - hits).relu()
            loss += 0.42 * shortage.sum(1) + 0.65 * shortage.amax(1)
            loss += 4 * (duration - 0.12).relu()
        if not bumps:
            loss += 26 * (mean(slip) - 0.032).relu().clamp_max(0.15)
        stats = dict(
            finish=finish, clean=clean, room=room, turns=stats_turns, plants=plants
        )
        if bumps:
            cost, extra = self.bumps(bx, by, (lk + rk) / 2, active)
            loss += cost + 0.28 * (9 - plants).relu() + 4 * (duration - 0.25).relu()
            loss += (
                3 * (drift - 1.75).relu()
                + 4 * (mean(chest.square()).sqrt() - 0.23).relu()
            )
            loss += 0.4 * (7 - turns).relu()
            if self.sustain:
                # Keep the upper body over the boots as the legs retract.
                loss += 18 * mean((0.18 - lean).relu()) + 9 * mean((lean - 0.59).relu())
                loss += 3 * maximum((-0.065 - lean).relu())
                loss += 6 * (0.51 - outside).relu()
                height = frames[:, :, -1]
                absorption, relief, flex = self.absorption(
                    bx, height, (lk + rk) / 2, active
                )
                loss += absorption
                extra.update(rise=relief, absorption=flex, lean=mean(lean))
            stats.update(extra)
        elif carve or short:
            if self.technique:
                pressure = torch.where(bank > 0, right, left) / (
                    left + right
                ).clamp_min(1)
                apex_cost, weakest, apices = pressure_loss(bank, pressure, edged, carve)
                stats.update(weakest=weakest, apices=apices)
                loss += apex_cost
                loss += 12 * ((0.75 if carve else 0.695) - outside).relu()
                loss += 10 * ((0.865 if carve else 0.70) - edge).relu()
                if carve:
                    loss += 0.4 * (turns - 7).relu()
                    loss += 5 * (0.73 - diff).relu()
                    if self.pressure:
                        # Each turn counts equally. A long strong turn must not
                        # compensate for a weak one on the other side.
                        deficit = (0.69 - torch.minimum(apices, outside)).relu()
                        loss += 65 * deficit + 22 * (0.57 - weakest).relu()
                        loss += 2.6 * (5 - stats_turns).relu()
                        loss += 2.2 * (deficit > 0.036)
                        loss += 2.0 * (stats_turns < 5)
                        loss += 45 * (0.052 - room).relu().clamp_max(0.11)
                        loss += 2.0 * (support < 0.94)
                    if self.consistency:
                        loss += sustained_load(
                            bank, pressure, active & (left + right > 15)
                        )
                        loss += 32 * (0.83 - edge).relu() + 3.0 * (edge < 0.79)
                        loss += 4.0 * (torch.minimum(apices, outside) < 0.658)
                        if self.refine:
                            # Reward staying clear of several failure modes
                            # together. A bend without a heading change cannot
                            # count toward the five sustained turns.
                            enough = torch.stack(
                                (
                                    stats_turns >= 5,
                                    torch.minimum(apices, outside) >= 0.66,
                                    weakest >= 0.535,
                                    edge >= 0.81,
                                    clean,
                                    finish,
                                )
                            )
                            loss += 8 * (~enough.all(0)) + 4 * (~enough).sum(0)
                    if self.angulation:
                        # Seek an extended outside leg with pressure through
                        # the whole arc, without leaning against a joint stop.
                        load_gap = edged_mean((0.70 - pressure).relu())
                        # Score the average knee split on loaded edges, allowing
                        # both knees to flex together as the skier changes sides.
                        bend_gap = (math.radians(33) - diff).relu()
                        loss += 18 * load_gap + 90 * bend_gap + 0.7 * apex_cost
                        loss += 35 * (0.051 - room).relu().clamp_max(0.1)
            loss += 0.35 * (drift - (5.4 if carve else 2.2)).relu() + 0.05 * drift
            loss += (
                10 * ((0.825 if carve else 0.68) - edge).relu()
                + 6 * (edge - 1.0).relu()
            )
            loss += 12 * ((0.715 if carve else 0.66) - outside).relu()
            loss += 8 * ((0.65 if carve else 0.42) - diff).relu()
            loss += 6 * (edged_mean(abs(lb - rb)) - 0.088).relu()
            loss += (
                1.3 * ((5 if carve else 9) - turns).relu()
                + 1.2 * ((4.3 if carve else 5.1) - swing).relu()
            )
            loss += (
                0.25 * ((5 if carve else 9) - plants).relu()
                + 4 * (duration - 0.17).relu()
            )
            if short:
                loss += (
                    7 * (mean(chest.square()).sqrt() - 0.27).relu()
                    + 3 * (drift - 3.65).relu()
                )
            stats.update(peak=edge, outside=outside, knee=diff, swing=swing)
        else:
            if self.technique:
                # At racing speed favor longer low-slip arcs and a quieter
                # upper body. Do not reward a rapid series of edge flicks.
                loss += 0.72 * (turns - 7).relu() + 1.3 * (5 - turns).relu()
                loss += 8 * (0.525 - outside).relu()
                loss += 9 * (0.595 - edged_mean(lean)).relu()
                loss += 5 * (mean(chest.square()).sqrt() - 0.21).relu()
                if self.angulation or self.pressure:
                    fraction = torch.where(bank > 0, right, left) / (
                        left + right
                    ).clamp_min(1)
                    loss += 36 * (0.58 - outside).relu()
                    loss += 12 * edged_mean((0.48 - fraction).relu())
                    loss += 6 * (0.21 - diff).relu()
                    loss += 6 * (support < 0.92) + 4 * (last(speed) < 14.1)
                    if self.pressure:
                        # A turn can average ample outside load yet transfer
                        # back onto the inside ski at its steepest point.
                        cost, weakest, apices = pressure_loss(
                            bank, fraction, edged, True
                        )
                        loss += 2.5 * cost
                        stats.update(weakest=weakest, apices=apices)
                stats.update(outside=outside)
            loss += 0.35 * (drift - 2.4).relu() + 0.10 * drift
            loss += 6 * (1.45 - swing).relu() + 6 * (0.19 - mean(bank.abs())).relu()
            loss += 14 * (0.49 - edged_mean(lean)).relu() + 2 * (4 - turns).relu()
            loss += 0.8 * (14.4 - last(speed)).relu() + 3 * duration
            stats.update(lean=edged_mean(lean), drift=drift, swing=swing)
        return loss, stats

    def absorption(
        self,
        x: torch.Tensor,
        height: torch.Tensor,
        knee: torch.Tensor,
        active: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Measure ski travel and leg retraction at the actual high and low points."""
        _, length, _, onset = self.rig.course.bumps
        row = ((x - onset) / length).floor().long().clamp(-1, 9) + 1
        template = x.new_zeros(11, x.size(1))
        lo = template.new_full(template.shape, torch.inf).scatter_reduce_(
            0, row, torch.where(active, height, torch.inf), reduce="amin"
        )
        hi = template.new_full(template.shape, -torch.inf).scatter_reduce_(
            0, row, torch.where(active, height, -torch.inf), reduce="amax"
        )

        def extremes(distance: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            weight = (1.0 - 32 * distance).clamp(0, 1) * active
            count = template.scatter_add(0, row, weight).clamp_min(1)
            h = template.scatter_add(0, row, weight * height) / count
            k = template.scatter_add(0, row, weight * knee) / count
            return h[1:-1], k[1:-1]

        high, folded = extremes(hi.gather(0, row) - height)
        low, extended = extremes(height - lo.gather(0, row))
        relief = high - low
        flex = folded - extended
        rise = relief.median(0).values
        bend = flex.median(0).values
        loss = (
            90 * (0.095 - rise).relu()
            + 38 * (0.095 - relief).relu().mean(0)
            + 19 * (0.17 - bend).relu()
            + 7 * (0.14 - flex).relu().mean(0)
        )
        if self.consistency:
            # Retraction at a crest and total travel through a row capture
            # different failures, particularly on the taller platforms.
            travel = knee_travel(row, knee, active)
            loss += 55 * (0.26 - travel.median(0).values).relu()
            loss += 16 * (0.24 - travel).relu().mean(0)
        return loss, rise, bend

    def bumps(
        self, x: torch.Tensor, y: torch.Tensor, knee: torch.Tensor, active: torch.Tensor
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        # Measure actual lateral motion and knee absorption at each row,
        # without assigning a trajectory to follow.
        _, length, width, onset = self.rig.course.bumps
        row = torch.arange(9, device=x.device)[:, None]
        crest = onset + (row + 0.5) * length
        ordered = torch.where(active, x, -torch.inf).cummax(0).values.T.contiguous()
        index = torch.searchsorted(
            ordered, crest.T.expand(x.shape[1], -1).contiguous()
        ).T.clamp(1, len(x) - 1)
        lo = index - 1
        f = (
            (crest - x.gather(0, lo))
            / (x.gather(0, index) - x.gather(0, lo)).clamp_min(0.005)
        ).clamp(0, 1)
        route = torch.lerp(y.gather(0, lo), y.gather(0, index), f)
        side = 1 - 2 * (row % 2)
        space = (
            (route - side * width * 0.25 + width * 0.5) % width - width * 0.5
        ).abs()
        change = route.diff(dim=0)
        alternate = -change[:-1].sign() * change[1:].sign()
        mid = onset + (row + 1.0) * length
        lows = torch.searchsorted(
            ordered, mid.T.expand(x.shape[1], -1).contiguous()
        ).T.clamp(0, len(x) - 1)
        flex = (knee.gather(0, index) - knee.gather(0, lows)).median(0).values
        loss = (
            6 * (0.18 - flex).relu()
            + 3 * (0.72 - space.amin(0)).relu()
            + 3 * (1.16 - space).relu().mean(0)
        )
        loss += 3 * (0.55 - change.abs()).relu().mean(0) + 1.95 * (1 - alternate).mean(
            0
        )
        if self.weave:
            # Favor crossing the slope on successive shoulders over sliding
            # along one line or occasionally crossing a crest head-on.
            loss += 9.0 * (0.54 - space.amin(0)).relu()
            loss += 3.0 * (1 - alternate).mean(0)
            loss += 9.0 * (0.26 - change.abs()).relu().mean(0)
            loss += 2.6 * (change.amax(0) + change.amin(0)).abs()
        return loss, dict(
            closest=space.amin(0),
            swing=change.abs().mean(0),
            alternating=(alternate > 0).sum(0),
            flex=flex,
        )


def knee_travel(
    row: torch.Tensor, knee: torch.Tensor, active: torch.Tensor
) -> torch.Tensor:
    """Knee excursion on the nine mogul rows, excluding approach and exit."""
    extent = knee.new_full((11, knee.size(1)), -torch.inf)
    high = extent.scatter_reduce(0, row, torch.where(active, knee, -torch.inf), "amax")
    low = extent.scatter_reduce(0, row, torch.where(active, -knee, -torch.inf), "amax")
    return (high[1:-1] + low[1:-1]).clamp_min(0)


def arc_quality(
    bank: torch.Tensor,
    heading: torch.Tensor,
    edged: torch.Tensor,
    active: torch.Tensor,
    carve: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Count sustained arcs and penalize a weak middle turn in a linked series."""
    # Group by actual edge reversals. Rocking the skis without changing the
    # direction of travel earns no sweep. A slight margin helps noisy launches.
    rising = bank >= 0
    change = rising[1:] != rising[:-1]
    groups = torch.zeros_like(bank, dtype=torch.long)
    groups[1:] = change.long().cumsum(0)
    duration = torch.zeros_like(bank).scatter_add_(0, groups, edged.float())
    delta = (heading[1:] - heading[:-1]).clamp(-0.15, 0.15)
    sweep = torch.zeros_like(bank).scatter_add_(
        0, groups[1:], torch.where(active[1:] & ~change, delta * bank[1:].sign(), 0)
    )
    duration /= 14 if carve else 9
    sweep /= math.radians(24 if carve else 20)
    quality = torch.minimum(duration, sweep).clamp(0, 1)
    valid = quality >= 0.90
    t = torch.arange(len(bank), device=bank.device)[:, None]
    sides = (rising[:1].float() * 2 - 1) * (1 - 2 * (t % 2))
    last = torch.where(valid, t, 0).cummax(0).values
    signs = torch.where(valid, sides, 0).gather(0, last)
    count = ((signs[1:] * signs[:-1]) < 0).sum(0) + valid.any(0)
    best = quality.topk(5 if carve else 9, dim=0).values
    return count, (1 - best).sum(0)


def pressure_loss(
    bank: torch.Tensor,
    fraction: torch.Tensor,
    edged: torch.Tensor,
    carve: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Measure outside-ski support near each peak, regardless of where it occurs."""
    groups = torch.zeros_like(bank, dtype=torch.long)
    groups[1:] = ((bank[1:] >= 0) != (bank[:-1] >= 0)).long().cumsum(0)
    degree = torch.where(edged, bank.abs(), 0)
    peak = torch.zeros_like(bank).scatter_reduce_(0, groups, degree, "amax")
    high = edged & (degree >= peak.gather(0, groups) - 0.046)
    n = torch.zeros_like(bank).scatter_add_(0, groups, high.float())
    mean = torch.zeros_like(bank).scatter_add_(
        0, groups, torch.where(high, fraction, 0)
    ) / n.clamp_min(1)
    duration = torch.zeros_like(bank).scatter_add_(0, groups, edged.float())
    accepted = duration >= (10 if carve else 6)
    target = 0.73 if carve else 0.62
    weak = torch.where(accepted, mean, 1).amin(0)
    missing = ((5 if carve else 9) - accepted.sum(0)).relu()
    cost = torch.where(accepted, (target - mean).relu(), 0)
    average = cost.sum(0) / accepted.sum(0).clamp_min(1)
    loss = 1.1 * missing + 11 * average + 6 * (target - 0.08 - weak).relu()
    apices = torch.where(accepted, mean, 0).sum(0) / accepted.sum(0).clamp_min(1)
    return loss, weak, apices


def plant_timing(
    side: torch.Tensor,
    load: torch.Tensor,
    tips: torch.Tensor,
    active: torch.Tensor,
    minimum: int,
    *,
    bilateral: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Score one nearby tap per sustained switch, with a cost for near misses."""
    along, out, height = tips.split(2, -1)
    # Each column is signed toward the inside of the corresponding turn.
    # A slow edge change need not have reached 8 degrees in just six ticks.
    window = side.unfold(0, 25, 1)
    switch = (
        (side[11:-13] < 0)
        & (side[12:-12] >= 0)
        & (window[..., :12].amin(-1) < -0.14)
        & (window[..., 13:].amax(-1) > 0.14)
        & active[24:, :, None]
    )
    touch = load >= 1
    start = touch[1:] & ~touch[:-1]
    release = (~touch[2:]).unfold(0, 11, 1).any(-1)
    in_place = (out > 0.06) & (along > -0.38)
    tap = start[:-11] & release & in_place[1:-11] & (load[1:-11] >= 2)
    # A 17-sample window allows 160 ms of lead or lag around each crossing.
    hit = (
        torch.nn.functional.pad(tap, (0, 0, 0, 0, 1, 11))[4:-4].unfold(0, 17, 1).any(-1)
    )
    counts = (hit & switch).sum(0)
    reach = (0.085 - out).relu() + (-0.3 - along).relu()
    gap = reach + (height + 0.018).relu()
    delay = torch.arange(-8, 9, device=gap.device).abs() * 0.003
    near = (gap[4:-4].unfold(0, 17, 1) + delay).amin(-1)
    valid = switch.sum(0)
    error = torch.where(switch, near, 0).sum(0) / valid.clamp_min(1)
    # Keep an arm with no turns from scoring better than one that almost reaches.
    error = torch.where(valid > 0, error, 0.65).clamp_max(0.65)
    loss = (
        10 * error.mean(1) + 8 * error.amax(1) + 0.72 * (minimum - counts).relu().sum(1)
    )
    if bilateral:
        # Give the search a gradient on the less successful hand even when
        # its pole is still too high to make any contact.
        loss += 52 * error.amax(1) + 22 * error.mean(1)
        loss += 1.3 * (minimum - counts.amin(1)).relu()
    return loss, counts


def sustained_load(
    bank: torch.Tensor, outside: torch.Tensor, loaded: torch.Tensor
) -> torch.Tensor:
    """Reward sustained edge angle and pressure on three distinct arcs per side."""
    # A near miss at 34 degrees should beat a flat ski. Individual arcs are
    # defined from the actual edge changes, with no prescribed cadence or line.
    arcs = torch.zeros_like(bank, dtype=torch.long)
    arcs[1:] = ((bank[1:] >= 0) != (bank[:-1] >= 0)).long().cumsum(0)
    strong = ((bank.abs() - 0.56) / 0.10).clamp(0, 1) * loaded
    duration = torch.zeros_like(bank).scatter_add_(0, arcs, strong)
    pressure = torch.zeros_like(bank).scatter_add_(0, arcs, strong * outside)
    avg = pressure / duration.clamp_min(1)
    # Full credit needs about 0.33 s on edge with the outside leg loaded.
    quality = (duration / 16.5).clamp_max(1) * ((avg - 0.49) / 0.20).clamp(0, 1)
    cost = torch.zeros_like(bank[0])
    for side in (0, 1):
        best = quality[side::2].topk(3, dim=0).values
        cost += 2.4 * (1 - best).sum(0) + 2.0 * (1 - best[-1])
    return cost
