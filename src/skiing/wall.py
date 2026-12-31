"""Sensor-driven transitions for opposite-wall aerials in the halfpipe."""

import torch

from skiing.control import MOTORS
from skiing.motor import DirectMotor, DirectState

WALL_TRICKS = (("spread", "daffy"), ("shifty", "tuck"))


def wall_features(
    ctrl: DirectState,
    q: torch.Tensor,
    gyro: torch.Tensor,
    accel: torch.Tensor,
    depth: torch.Tensor,
    right: torch.Tensor,
) -> torch.Tensor:
    """Express both approaches as a left-wall entry, using delivered depth."""
    motor = ctrl.actor
    pose = q - motor.base
    reflected = (
        pose.index_select(1, motor.flip_index[:MOTORS]) * motor.flip_sign[:MOTORS]
    )
    pose = torch.where(right[:, None], reflected, pose)
    axes = motor.flip_sign[2 * MOTORS : 2 * MOTORS + 6]
    imu = torch.cat((gyro * 0.28, accel * 0.047), dim=1)
    imu = torch.where(right[:, None], axes * imu, imu)
    planes = depth.view(-1, 3, 4, 4, 2).mean((2, 4))
    planes = torch.where(right[:, None, None], planes.flip(2), planes)
    # The motor's sensor history distinguishes similar attitudes on ascent
    # and descent, even while both boots are clear of the snow.
    memory = ctrl.memory[0].unflatten(1, (16, -1)).mean(2)
    return torch.cat(
        (
            pose[:, [0, 1, 2, 3, 6, 7, 8, 9, 12, 13, 14, 15, 16, 22, 23]] * 1.8,
            imu,
            planes.flatten(1) * 0.086,
            memory,
        ),
        dim=1,
    ).clamp(-3, 3)


class WallRide:
    """A recurrent action readout gated by measured changes of support."""

    def __init__(self, weights: dict[str, torch.Tensor], right: torch.Tensor):
        self.weights = weights
        self.right = right
        self.phase = torch.zeros_like(right, dtype=torch.long)
        self.real = weights["drive"].new_zeros(len(right), weights["drive"].size(1))
        self.imag = torch.zeros_like(self.real)
        self.tricks = self.phase.new_full((len(right), 2), -1)
        self.committed = self.tricks.clone()
        self.context = self.real.new_zeros(len(right), 2, weights["input"].size(0))
        self.values = self.real.new_zeros(len(right), 2, 2)
        self.draw = torch.zeros_like(self.values)

    def decisions(self, index: int = 0) -> list[tuple[str, int]]:
        """Return the two selected tricks and the sensor ticks that committed them."""
        return [
            (names[pick] if pick >= 0 else "none", tick)
            for names, pick, tick in zip(
                WALL_TRICKS,
                self.tricks[index].tolist(),
                self.committed[index].tolist(),
                strict=True,
            )
        ]

    def decide(self, sensors: torch.Tensor, valid: torch.Tensor, tick: int) -> None:
        """Score both alternatives on the current approach, once per wall.

        Only a delivered frame can commit a choice. The second decision opens
        after landing and crossing the trough. The tick is for logging only.
        """
        w = self.weights
        features = (sensors @ w["project"]).tanh()
        ready = features @ w["approach"][:-1] + w["approach"][-1] >= 0
        climbing = torch.stack((self.phase == 0, self.phase == 3), 1)
        select = valid[:, None] & climbing & ready & (self.tricks < 0)
        self.context = torch.where(select[:, :, None], sensors[:, None], self.context)
        centered = (sensors[:, None] - w["mean"]) / w["scale"]
        value = torch.bmm(centered.transpose(0, 1).clamp(-4, 4), w["choice"][:, :-1])
        value = (value.transpose(0, 1) + w["choice"][:, -1]).clamp(0, 1)
        self.values = torch.where(select[:, :, None], value, self.values)
        pick = (value + self.draw).argmax(2)
        self.tricks = torch.where(select, pick, self.tricks)
        self.committed.masked_fill_(select, tick)

    def exit_gains(
        self,
        shared: dict[str, torch.Tensor],
        active: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Batch the gains for the oblique exit alongside ordinary jump exits."""
        gains = shared.copy()
        keys = ("brake", "velocity", "threshold")
        if "joints" not in self.weights:
            keys = (*keys, "glide", "release", "steer")
        for key in keys:
            if key not in self.weights:
                continue
            normal, pipe = shared[key], self.weights[key]
            if key == "steer":
                normal, pipe = torch.atleast_2d(normal, pipe)
                gains["pairs"] = torch.where(active, len(pipe), len(normal))
                extra = len(pipe) - len(normal)
                normal = torch.nn.functional.pad(normal, (0, 0, 0, max(extra, 0)))
                pipe = torch.nn.functional.pad(pipe, (0, 0, 0, max(-extra, 0)))
            mask = active.view(-1, *([1] * normal.ndim))
            gains[key] = torch.where(mask, pipe, normal)
        return gains

    def align(self, rotation: torch.Tensor, sensors: torch.Tensor) -> torch.Tensor:
        """Compensate for accumulated gyro integration error after the two hits."""
        w = self.weights
        x = torch.cat((rotation[:, 1:], sensors), 1)
        z = ((x - w["offset_mean"]) / w["offset_scale"]).clamp(-3, 3)
        delta = z @ w["offset"][:-1] + w["offset"][-1]
        real = (1 - delta.square().sum(1, keepdim=True)).clamp_min(0.0).sqrt()
        s, v = rotation[:, :1], rotation[:, 1:]
        return torch.nn.functional.normalize(
            torch.cat(
                (
                    s * real - (v * delta).sum(1, keepdim=True),
                    s * delta + real * v + torch.linalg.cross(v, delta),
                ),
                1,
            )
        )

    def update(self, sensors: torch.Tensor) -> torch.Tensor:
        self.observation = sensors
        w = self.weights
        features = (sensors @ w["project"]).tanh()
        scores = features @ w["detect"][:-1] + w["detect"][-1]
        crossed = (self.phase[:, None] == w["events"]) & (scores >= 0)
        self.phase = self.phase + crossed.long().sum(1)
        # Each pair is a damped, driven oscillator. Both the current
        # measurement and the detected contact phase excite the state.
        c, s = w["rotate"]
        force = w["drive"][self.phase] + sensors @ w["input"]
        self.real, self.imag = (
            c * self.real - s * self.imag + force,
            c * self.imag + s * self.real,
        )
        return torch.cat((self.real, self.imag, sensors), dim=1)

    def command(self, features: torch.Tensor, actor: DirectMotor) -> torch.Tensor:
        w = self.weights
        signal = features @ w["readout"]
        signal = torch.where(self.right[:, None], signal * w["mirror"], signal)
        target = actor.base + signal @ w["motor"]
        if "gestures" not in w:
            return target
        first = (self.phase >= 1) & (self.phase < 4)
        second = (self.phase >= 4) & (self.phase < 6)
        active = torch.stack((first, second), 1) & (self.tricks == 1)
        adjustment = (features @ w["gestures"]).transpose(0, 1)
        delta = (adjustment * active[:, :, None]).sum(1)
        reflected = (
            delta.index_select(1, actor.flip_index[:MOTORS]) * actor.flip_sign[:MOTORS]
        )
        return target + torch.where(self.right[:, None], reflected, delta)
