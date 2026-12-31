"""Train the hockey stop through the common policy's intent embedding."""

import math
from typing import Literal

import torch
from mjlab.utils.lab_api.math import matrix_from_quat

from skiing.control import (
    CONTROL_DT,
    HOLD_FROM,
    HOLD_TRAVEL,
    SETTLED_SECONDS,
    SETTLED_TRAVEL,
)
from skiing.skis import HALF_SHOULDER, SHOULDER_X
from skiing.training.objective import Objective


def pivot_clearance(
    trace: torch.Tensor, forward: torch.Tensor, side: torch.Tensor
) -> torch.Tensor:
    """Penalize closing the gap at the boots and ski shoulders before contact."""
    yaw, spread = trace[:, :, :2].unbind(2)
    offset = trace[:, :, 12:14] - trace[:, :, 14:16]
    # On the flat, rotate the approach axes with the mean ski heading.
    # Signed separation also catches a lifted ski crossing the other one.
    gap = (offset * side).sum(2) * yaw.cos() - (offset * forward).sum(2) * yaw.sin()
    shoulder = gap - 2 * SHOULDER_X * (0.5 * spread).sin().abs()
    boots = (0.17 - gap.amin(0)).relu()
    edges = (2 * HALF_SHOULDER + 0.015 - shoulder.amin(0)).relu()
    return 145 * boots.clamp_max(0.2) + 90 * edges.clamp_max(0.2)


class Stop(Objective):
    def approach(self) -> None:
        """Define a local frame on the flat for scoring the pivot only."""
        data = self.rig.sim.data
        self.origin = data.qpos[:, :2].clone()
        self.forward = torch.nn.functional.normalize(data.qvel[:, :2], dim=1)
        self.side = torch.stack((-self.forward[:, 1], self.forward[:, 0]), dim=1)

    def frame(self) -> torch.Tensor:
        rig = self.rig
        a = rig.sim.data
        skis = matrix_from_quat(a.xquat[:, rig.ski_ids])
        body = matrix_from_quat(a.xquat[:, rig.torso])
        if rig.course.linked:
            direction = skis[:, :, :2, 0]
            yaw = torch.atan2(
                (direction * self.side[:, None]).sum(2),
                (direction * self.forward[:, None]).sum(2),
            )
            veer = ((a.qpos[:, :2] - self.origin) * self.side).sum(1).abs()
        else:
            yaw = torch.atan2(skis[:, :, 1, 0], skis[:, :, 0, 0])
            veer = a.qpos[:, 1].abs()
        spread = (yaw[:, 0] - yaw[:, 1]).abs()
        room, collision = self.limits()
        grade = rig.course.pieces[-1][2]
        xyz = a.xipos[:, rig.ski_ids]
        along = (xyz[:, :, 0] + grade * xyz[:, :, 2]) / math.hypot(1, grade)
        return torch.stack(
            (
                yaw.mean(1),
                spread,
                a.qvel[:, :2].norm(dim=1),
                body[:, 2, 2],
                rig.gap(),
                room,
                collision,
                (a.qvel[:, 6:].abs() / self.rate).amax(1),
                rig.loads.sum(1) / self.weight,
                a.qvel[:, 3:6].norm(dim=1),
                veer,
                a.qvel[:, 2].abs(),
                along[:, 0],
                xyz[:, 0, 1],
                along[:, 1],
                xyz[:, 1, 1],
            ),
            1,
        )

    def cost(
        self,
        trace: torch.Tensor,
        fell: torch.Tensor,
        weights: torch.Tensor | None,
        side: torch.Tensor,
        feedback: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        (
            yaw,
            spread,
            speed,
            tilt,
            gap,
            room,
            collision,
            rate,
            load,
            omega,
            veer,
            vertical,
        ) = trace[:, :, :12].unbind(2)
        yaw = yaw * (1 - 2 * side)

        def tail(value: torch.Tensor) -> torch.Tensor:
            return value[-min(18, len(trace) // 4) :].mean(0)

        def peak(value: torch.Tensor) -> torch.Tensor:
            return value.amax(0)

        loss = (
            4.8 * tail(abs(yaw - 1.57))
            + 1.1 * (yaw[20:] - 1.57).abs().mean(0)
            + 1.55 * tail(speed)
            + 0.8 * tail(veer)
            + 0.34 * tail(omega)
            + 3 * tail(1 - tilt)
            + 2 * tail(vertical)
            + 3 * tail(spread)
            + 1.4 * peak(spread)
            + 0.85 * (load < 0.05).float().mean(0)
            + 2 * tail((load - 1).abs())
            + 0.18 * peak((load - 2.6).relu())
            + 20 * peak((0.09 - gap).relu())
            + 26 * peak((0.018 - room).relu())
            + 90 * peak(collision)
            + 6 * peak((rate - 0.90).relu())
            + 12 * fell.float()
            + (0.003 * weights.square().sum((1, 2)) if weights is not None else 0.0)
        )
        if feedback:
            stop_speed = (speed[-30:].square() + vertical[-30:].square()).sqrt().amax(0)
            deviation = (yaw[-30:] - 1.57).abs().amax(0)
            loss += (
                3 * stop_speed
                + 2 * deviation
                + 4 * peak((0.012 - room).relu())
                + 340 * peak(collision)
                + 0.2 * tail(omega)
            )
        stats = torch.stack(
            [
                loss,
                tail(yaw),
                tail(speed),
                tail(tilt),
                tail(omega),
                -peak(-gap),
                -peak(-room),
                peak(rate),
                peak(collision),
                tail(veer),
            ],
            1,
        )
        return loss.nan_to_num(80), stats

    def flat(
        self,
        trace: torch.Tensor,
        fell: torch.Tensor,
        side: torch.Tensor,
        horizon: int,
        *,
        joint_margin: bool = False,
        hold: Literal["short", "full"] | None = None,
        clearance: bool = False,
        snow_margin: float = 0.0,
        rate_margin: float = 0.0,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Learn the pivot first and hold the stopped pose as the horizon grows."""
        loss, stats = self.cost(trace, fell, None, side, True)
        loose = trace[:, :, 4] <= 0
        survived = (~loose).float().sum(0) / horizon
        tail = trace[-min(35, len(trace) // 3) :]
        speed = tail[:, :, [2, 11]].norm(dim=2).amax(0)
        error = (
            (tail[:, :, 0] * (1 - 2 * side) - torch.pi * 0.5).abs()
            + 0.5 * tail[:, :, 1]
        ).amax(0)
        stable = tail[:, :, 3].amin(0)
        clean = (stats[:, 6] > 0) & (stats[:, 7] < 1) & (stats[:, 8] <= 0) & ~fell
        # Frozen terminal samples of fallen skiers have zero drift too.
        # Reward sustained support and survival throughout the pivot.
        loss += 45 * (1 - survived) + 16 * fell + 4 * (~clean)
        loss += 4 * error + 2 * speed.clamp_max(3.0)
        loss += 6 * (0.9 - stable).relu() + 45 * (0.03 - stats[:, 6]).relu()
        if clearance:
            loss += pivot_clearance(trace, self.forward, self.side)
        if rate_margin:
            # Peaks between control ticks can exceed the sampled joint speeds.
            loss += 120 * (stats[:, 7] + rate_margin - 1).clamp(0, 0.3)
        if snow_margin:
            # A brace can graze the snow at peak load even with room between skis.
            loss += 8 * (1 - stats[:, 5] / snow_margin).clamp(0, 2)
        positions = trace[-round(SETTLED_SECONDS / CONTROL_DT) - 1 :, :, 12:]
        drift = (
            (positions - positions[0]).unflatten(-1, (2, 2)).norm(dim=3).amax((0, 2))
        )
        if horizon >= 230:
            loss += (3 if hold else 1) * torch.log1p(drift / SETTLED_TRAVEL).clamp_max(
                6
            )
        if hold:
            # Penalize either ski moving beyond the native trial's tolerance.
            loss += 2 * (drift > SETTLED_TRAVEL)
        if joint_margin:
            # A rapid pivot can carry the torso beyond the commanded pitch.
            # Score the smallest measured joint margin through the whole turn.
            loss += 480 * (0.03 - stats[:, 6]).relu().clamp_max(0.09)
        result = dict(
            clean=clean,
            live=survived,
            speed=speed,
            error=error,
            settled_mm=1000 * drift,
            margin=stats[:, 6],
        )
        if hold == "full":
            # Continuing to shift weight after a clean pivot can restart a ski.
            # Score the whole stationary interval, including either ski's yaw.
            parked = trace[-len(positions) :]
            heading = (
                (parked[:, :, 0] * (1 - 2 * side) - torch.pi * 0.5).abs()
                + 0.5 * parked[:, :, 1]
            ).amax(0)
            supported = (parked[:, :, 8] >= 0.55).all(0)
            quiet = (parked[:, :, [2, 11]].norm(dim=2).amax(0) < 0.30) & supported
            within = clean & quiet & (stats[:, 6] >= 0.008) & (stats[:, 5] > 0.004)
            still = (
                within & (heading < math.radians(13)) & (drift < 0.85 * SETTLED_TRAVEL)
            )
            loss += 15 * (~still) + 6 * (~within)
            loss += 16 * parked[:, :, 7].mean(0) + 45 * parked[:, :, 9].mean(0)
            loss += 46 * (heading - math.radians(7)).clamp(0, 0.4)
            loss += 6 * (drift / SETTLED_TRAVEL).clamp(0, 2)
            result["parked"] = still
        return loss, result

    def score(
        self, trace: torch.Tensor, fell: torch.Tensor, side: torch.Tensor
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        loss, stats = self.cost(trace, fell, None, side, True)
        course = self.rig.course
        hold = trace[-round((course.duration - HOLD_FROM) / CONTROL_DT) - 1 :]
        positions = hold[:, :, 12:].unflatten(-1, (2, 2))
        settled = positions[-round(SETTLED_SECONDS / CONTROL_DT) - 1 :]
        drift = (positions - positions[0]).norm(dim=3).amax((0, 2))
        final_drift = (settled - settled[0]).norm(dim=3).amax((0, 2))
        peak = hold[:, :, [2, 11]].norm(dim=2).amax(0)
        delta = (hold[:, :, 0] * (1 - 2 * side) - torch.pi * 0.5).abs() + 0.5 * hold[
            :, :, 1
        ]
        error = delta.amax(0)
        support = hold[:, :, 8].amin(0)
        level = hold[:, :, 3].amin(0)
        clean = (
            (stats[:, 6] > 0)
            & (stats[:, 8] <= 0)
            & (stats[:, 7] < 1.0)
            & (stats[:, 5] > 0)
        )
        # Favor early braking during training. The independent evaluation
        # allows the skier to settle before the final stationary interval.
        stable = (
            (peak < 0.35)
            & (drift < HOLD_TRAVEL)
            & (final_drift < SETTLED_TRAVEL)
            & (error < 0.2618)
            & (level > 0.85)
            & (support > 0.50)
            & clean
            & ~fell
        )
        loss += 1.9 * (~stable) + 1.7 * (~clean) + 3 * (peak - 0.20).relu().clamp_max(2)
        loss += 3 * (0.90 - level).relu() + 1.5 * (0.85 - support).relu()
        loss += 1.7 * torch.log1p(drift / HOLD_TRAVEL)
        loss += 1.4 * torch.log1p(final_drift / SETTLED_TRAVEL)
        return loss, dict(
            passed=stable,
            speed=peak,
            drift_mm=1000 * drift,
            settled_mm=1000 * final_drift,
            error=error,
            clean=clean,
            margin=stats[:, 6],
            gap=stats[:, 5],
        )
