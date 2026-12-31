"""Common anatomical coordinates for transfer between real MJCF joint axes.

Channels run in leg, waist, arm order. Hardware joint names below are
used to gather the encoders and scatter motor commands, never MJCF order.
"""

import math

import torch

from skiing.control import JOINT_NAMES, MOTORS


def motor_names(robot: str) -> tuple[str, ...]:
    if robot == "g1" or robot == "h2":
        return JOINT_NAMES
    if robot != "t2":
        raise ValueError(f"Unknown robot {robot!r}")
    names = tuple(n.replace("_knee_", "_knee_pitch_") for n in JOINT_NAMES[:15])
    return (
        names
        + tuple(
            f"{side}_{joint}_joint"
            for side in ("left", "right")
            for joint in (
                "shoulder_pitch",
                "shoulder_roll",
                "elbow_pitch",
                "elbow_yaw",
                "wrist_pitch",
                "wrist_yaw",
                "wrist_roll",
            )
        )
        + ("aa_head_yaw_joint", "head_pitch_joint")
    )


def rotate(axis: int, angle: torch.Tensor) -> torch.Tensor:
    """Rotation about a body axis. Trailing dimensions are 3 by 3."""
    s, c = angle.sin(), angle.cos()
    z, o = torch.zeros_like(angle), torch.ones_like(angle)
    if axis == 0:
        columns = (o, z, z, z, c, -s, z, s, c)
    elif axis == 1:
        columns = (c, z, s, z, o, z, -s, z, c)
    else:
        columns = (c, -s, z, s, c, z, z, z, o)
    return torch.stack(columns, -1).unflatten(-1, (3, 3))


class Body:
    """Bidirectional G1, T2 and H2 joint-frame calibration."""

    def __init__(self, robot: str, device: str):
        self.name = robot
        self.names = motor_names(robot)
        # Knee centre to upper ankle pivot is inclined relative to the MJCF
        # joint frame. Keep the measured shin at 75 degrees to the ski.
        self.shift = torch.zeros(MOTORS, device=device)
        lean = {"g1": 0.0, "t2": -0.08801905594, "h2": -0.03699933227}[robot]
        self.hip_pitch = (
            2 * math.atan2(0.0873386, 0.996179)
            if robot == "g1"
            else math.radians(10) + lean
        )
        self.shift[0:12:6] = -lean
        self.shift[4:12:6] = lean
        self.sign = torch.ones(MOTORS, device=device)
        self.offset = torch.zeros_like(self.sign)
        if robot == "g1":
            return
        if robot == "t2":
            # The waist chain runs down from the trunk, and the zero
            # arms extend sideways. Align the forearms to point forward.
            self.sign[12:15] = -1
            for start, side in [(15, 1), (22, -1)]:
                self.offset[start + 1] = self.offset[start + 3] = -side * math.pi / 2
                self.sign[start + 2] = -side
                self.sign[start + 3 : start + 6] = side
        self.cant = torch.tensor([1.0, -1.0], device=device) * math.radians(
            15 if robot == "t2" else 30
        )
        self.tilt = torch.tensor(math.radians(10), device=device)
        self.forward_hip = rotate(0, self.cant)
        self.forward_shank = rotate(1, self.tilt)
        self.reverse_hip = self.forward_shank @ self.forward_hip.mT

    def _hip(self, q: torch.Tensor, reverse: bool) -> torch.Tensor:
        # Solve the exact Y-X-Z factorization of the same thigh orientation.
        # G1's roll/yaw axes are pitched by -10 degrees. T2 and H2 have
        # inclined hip pitch bearings of opposite sign on opposite legs.
        pitch, roll, yaw = q[..., :12].unflatten(-1, (2, 6))[..., :3].unbind(-1)
        p = pitch if reverse else pitch - self.tilt
        r = roll + self.cant if reverse else roll
        left = self.reverse_hip if reverse else self.forward_hip
        right = self.forward_shank.mT if reverse else self.forward_shank
        mat = (left @ rotate(1, p) @ rotate(0, r) @ rotate(2, yaw)) @ right
        result = torch.stack(
            (
                torch.atan2(mat[..., 0, 2], mat[..., 2, 2]),
                -mat[..., 1, 2].clamp(-1, 1).asin(),
                torch.atan2(mat[..., 1, 0], mat[..., 1, 1]),
            ),
            dim=-1,
        )
        if not reverse:
            result[..., 1] -= self.cant
        return result

    def joints(self, q: torch.Tensor) -> torch.Tensor:
        if self.name == "g1":
            return q
        q = q + self.shift
        out = q * self.sign + self.offset
        out[..., :12].unflatten(-1, (2, 6))[..., :3] = self._hip(q, False)
        if self.name == "t2":
            out = torch.cat((out, torch.zeros_like(out[..., :2])), dim=-1)
        return out

    def anatomical(self, q: torch.Tensor) -> torch.Tensor:
        if self.name == "g1":
            return q
        result = (q[..., :MOTORS] - self.offset) * self.sign
        result[..., :12].unflatten(-1, (2, 6))[..., :3] = self._hip(q, True)
        return result - self.shift

    def read(
        self, q: torch.Tensor, dq: torch.Tensor, gyro: torch.Tensor, accel: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.name == "g1":
            return q, dq, gyro, accel
        # Directional derivative of the encoder frame map.
        angles, next_angles = self.anatomical(torch.stack((q, q + 0.001 * dq))).unbind(
            0
        )
        rates = (next_angles - angles) * 1000
        if self.name == "t2":
            yaw, roll, pitch = angles[:, 12:15].unbind(1)
            base = rotate(2, yaw)
            hip = base @ rotate(0, roll)
            frame = hip @ rotate(1, pitch)
            spin = (
                base[:, :, 2] * rates[:, 12:13]
                + base[:, :, 0] * rates[:, 13:14]
                + hip[:, :, 1] * rates[:, 14:15]
            )
            # Resolve trunk IMU readings in the pelvis frame. Keep measured
            # specific force at the sensor, without a simulator COM estimate.
            gyro = (frame @ gyro.unsqueeze(-1)).squeeze(-1) - spin
            accel = (frame @ accel.unsqueeze(-1)).squeeze(-1)
        return angles, rates, gyro, accel
