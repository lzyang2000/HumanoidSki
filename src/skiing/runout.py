"""Onboard transitions from aerials into carving and the hockey stop."""

import torch

from skiing.control import CONTROL_DT


def compressed(memory: torch.Tensor, detector: torch.Tensor) -> torch.Tensor:
    """Estimate landing recovery from the preceding recurrent sensor history."""
    return (memory * detector[:, :-1]).sum(1) + detector[:, -1] > 0


def landing_features(
    base: torch.Tensor,
    q: torch.Tensor,
    dq: torch.Tensor,
    gyro: torch.Tensor,
    accel: torch.Tensor,
) -> torch.Tensor:
    # Pitch and roll responses include hip and knee tracking. Ankle motion is
    # never commanded. A single pose correction decays as the legs straighten.
    flex = (q[:, 3] + q[:, 9]) * 0.5 - base[3]
    load = (accel[:, 2] - 9.81) * 0.08
    return torch.stack(
        (
            flex,
            load,
            gyro[:, 1] * 0.42,
            gyro[:, 0] * 0.48,
            gyro[:, 2] * 0.5,
            accel[:, 1] * 0.10,
            q[:, 3] - q[:, 9],
            (dq[:, 3] - dq[:, 9]) * 0.18,
        ),
        1,
    ).clamp(-2, 2)


def recover(
    weight: torch.Tensor,
    base: torch.Tensor,
    previous: torch.Tensor,
    q: torch.Tensor,
    dq: torch.Tensor,
    gyro: torch.Tensor,
    accel: torch.Tensor,
) -> torch.Tensor:
    """Damp the landing and re-centre over both skis before the first turn."""
    state = landing_features(base, q, dq, gyro, accel)
    # Learn a different relaxation for the legs, torso and arms.
    rates = (weight[:, :3] - 1.65).sigmoid() * 0.60 + 0.036
    target = torch.lerp(previous, base, rates[:, 2:])
    target[:, :12] = torch.lerp(previous[:, :12], base[:12], rates[:, :1])
    target[:, 12:15] = torch.lerp(previous[:, 12:15], base[12:15], rates[:, 1:2])
    pitch, knee, waist = (
        (state[:, :3, None] * weight[:, 3:12].view(-1, 3, 3)).sum(1).unbind(1)
    )
    split, roll, twist, counter = (
        (state[:, 3:, None] * weight[:, 12:32].view(-1, 5, 4)).sum(1).unbind(1)
    )
    for j, sign in ((0, 1), (6, -1)):
        target[:, j] += 0.064 * (pitch - sign * split)
        target[:, j + 1] += 0.046 * (roll + 0.22 * sign)
        target[:, j + 2] += 0.033 * twist
        target[:, j + 3] += 0.064 * (knee + sign * split)
    target[:, 12] += 0.05 * counter
    target[:, 14] += 0.043 * waist
    return target


# Lateral and vertical responses are odd and even respectively about the
# skier's centreline. Share left and right turns in one motor readout.
STEER = 8 * 6
FLEX = 5 * 5
ARC = STEER + FLEX
GLIDE = 4 * 4
INERTIAL = 21


def boot_axes(q: torch.Tensor, mount: float) -> torch.Tensor:
    """Forward axes of both rigid skis in the pelvis frame."""
    pitch, roll, yaw, knee, ankle, _ = q[:, :12].unflatten(1, (2, 6)).unbind(2)
    upper, lower = pitch - mount, knee + ankle + mount
    # Apply the hip's Y-X-Z rotation to the shank in its rigid boot.
    x, y, z = lower.cos() * yaw.cos(), lower.cos() * yaw.sin(), -lower.sin()
    y, z = roll.cos() * y - roll.sin() * z, roll.sin() * y + roll.cos() * z
    x, z = upper.cos() * x + upper.sin() * z, upper.cos() * z - upper.sin() * x
    return torch.stack((x, y, z), dim=2)


def ski_heading(q: torch.Tensor, rotation: torch.Tensor, mount: float) -> torch.Tensor:
    """Mean forward direction of both skis from the boot and gyro kinematics."""
    forward = boot_axes(q, mount).mean(1)
    real, axis = rotation[:, :1], rotation[:, 1:]
    delta = 2 * torch.linalg.cross(axis, forward)
    direction = forward + real * delta + torch.linalg.cross(axis, delta)
    return torch.atan2(direction[:, 1], direction[:, 0])


def tilt_frame(stationary: torch.Tensor, orientation: torch.Tensor) -> torch.Tensor:
    """Keep gravity vertical while zeroing the heading at the start of a turn."""
    up = torch.nn.functional.normalize(stationary, dim=1)
    real, axis = orientation[:, :1], -orientation[:, 1:]
    delta = 2 * torch.linalg.cross(axis, up)
    x, y, z = (up + real * delta + torch.linalg.cross(axis, delta)).unbind(1)
    return torch.nn.functional.normalize(
        torch.stack((1 + z, y, -x, torch.zeros_like(x)), 1), dim=1
    )


def slope_frame(stationary: torch.Tensor, orientation: torch.Tensor) -> torch.Tensor:
    """Recover the fall line from the gravity vector at oblique entry."""
    up = torch.nn.functional.normalize(stationary, dim=1)
    x, y, z = up.unbind(1)
    half = 0.5 * torch.atan2(y, -x)
    c, s = half.cos(), half.sin()
    launch = torch.nn.functional.normalize(
        torch.stack(((1 + z) * c, c * y + s * x, s * y - c * x, (1 + z) * s), 1), dim=1
    )
    w, v = launch[:, :1], launch[:, 1:]
    r, u = orientation[:, :1], orientation[:, 1:]
    return torch.cat(
        (
            w * r - (v * u).sum(1, keepdim=True),
            w * u + r * v + torch.linalg.cross(v, u),
        ),
        1,
    )


def inertial_features(
    q: torch.Tensor,
    gyro: torch.Tensor,
    accel: torch.Tensor,
    mount: float,
    gliding: torch.Tensor,
) -> torch.Tensor:
    """Measure acceleration and slip in the boot frame from encoders and IMU."""
    axes = boot_axes(q, mount)
    forward = axes.mean(1)
    acceleration = (forward * accel).sum(1)
    vertical = accel[:, 2] - 9.81
    return torch.stack(
        (
            acceleration,
            accel[:, 0],
            axes[:, :, 1].abs().mean(1),
            *gyro.unbind(1),
            *gyro.abs().unbind(1),
            accel[:, 1].abs(),
            vertical,
            vertical.abs(),
            accel.norm(dim=1) - 9.81,
            1.0 - forward[:, 0],
            forward[:, 2],
            (q[:, 3] - q[:, 9]).abs(),
            (q[:, 1].abs() + q[:, 7].abs()) * 0.5,
            gyro[:, 0].square() + gyro[:, 1].square(),
            gyro[:, 2].square(),
            acceleration * gliding,
            accel[:, 0] * gliding,
        ),
        1,
    )


def glide_features(
    q: torch.Tensor, gyro: torch.Tensor, accel: torch.Tensor
) -> torch.Tensor:
    return torch.stack((gyro[:, 0], gyro[:, 2], accel[:, 1] / 12, q[:, 3] - q[:, 9]), 1)


def integrate_gyro(
    rotation: torch.Tensor, gyro: torch.Tensor, active: torch.Tensor
) -> torch.Tensor:
    delta = gyro * active[:, None] * (0.5 * CONTROL_DT)
    real, imag = rotation[:, :1], rotation[:, 1:]
    return torch.nn.functional.normalize(
        torch.cat(
            (
                real - (imag * delta).sum(1, keepdim=True),
                imag + real * delta + torch.linalg.cross(imag, delta),
            ),
            1,
        )
    )


def edge_features(
    q: torch.Tensor,
    dq: torch.Tensor,
    gyro: torch.Tensor,
    accel: torch.Tensor,
    bank: torch.Tensor,
    effort: torch.Tensor,
    tail: torch.Tensor,
    work: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Separate lateral and sagittal observations in the skier's frame."""
    rx, ry, rz = gyro.unbind(1)
    lateral = torch.stack(
        (
            effort,
            tail,
            q[:, 3] - q[:, 9],
            0.16 * (dq[:, 3] - dq[:, 9]),
            0.52 * rx,
            0.85 * rz,
            accel[:, 1] * 0.13,
            1.7 * bank,
        ),
        1,
    ).clamp(-2, 2)
    support = torch.stack(
        (
            work,
            effort.abs(),
            (q[:, 3] + q[:, 9] - 1.6) * work,
            ry * 0.34 * work,
            (accel[:, 2] * 0.14 - 1.45) * work,
        ),
        1,
    ).clamp(-2, 2)
    return lateral, support


class RunoutSensors:
    """Filtered measurements shared by the motor and its training instructor."""

    def __init__(self, base: torch.Tensor, count: int, mount: float):
        self.base = base
        self.mount = mount
        self.rotation = base.new_zeros((count, 4))
        self.rotation[:, 0] = 1
        self.heading = base.new_zeros(count)
        self.bank = base.new_zeros(count)
        self.direction = base.new_zeros(count)
        self.effort = base.new_zeros(count)
        self.tail = base.new_zeros(count)
        self.load = base.new_zeros(count)
        self.relax = base.new_zeros(count)
        self.steady = base.new_zeros(count)
        self.gliding = base.new_zeros(count, dtype=torch.bool)
        self.motion = base.new_zeros((count, 4))
        self.impulse = base.new_zeros((count, INERTIAL))
        self.speed = base.new_zeros(count)

    def measure_load(self, accel: torch.Tensor, recovering: torch.Tensor) -> None:
        force = accel.norm(dim=1).clamp_max(30)
        self.load = torch.where(
            recovering, torch.lerp(self.load, force, 0.10), self.load
        )

    def measure_turn(
        self,
        q: torch.Tensor,
        gyro: torch.Tensor,
        active: torch.Tensor,
        side: torch.Tensor | None,
        *,
        use_boot: bool = True,
    ) -> None:
        self.rotation = integrate_gyro(self.rotation, gyro, active)
        w, i, j, k = self.rotation.unbind(1)
        self.heading = torch.atan2(2 * (w * k + i * j), 1 - 2 * (j * j + k * k))
        self.bank = 2 * (w * i + j * k)
        boot = (
            ski_heading(q, self.rotation, self.mount)
            if use_boot
            else self.heading + 0.5 * (q[:, 2] + q[:, 8])
        )
        if side is not None:
            boot = boot * side
        self.direction = torch.lerp(self.direction, boot, 0.16) * active

    def track_pressure(self, drive: torch.Tensor, release: torch.Tensor | None) -> None:
        self.effort = torch.lerp(self.effort, drive, 0.085)
        self.tail = torch.lerp(self.tail, self.effort, 0.045)
        if release is not None:
            self.relax = torch.lerp(self.relax, release.float(), 0.035)

    def measure_glide(
        self,
        q: torch.Tensor,
        gyro: torch.Tensor,
        accel: torch.Tensor,
        active: torch.Tensor,
    ) -> None:
        state = glide_features(q, gyro, accel)
        self.motion = torch.lerp(self.motion, state, 0.4) * active[:, None]

    def estimate_speed(
        self,
        weights: torch.Tensor,
        q: torch.Tensor,
        gyro: torch.Tensor,
        accel: torch.Tensor,
        active: torch.Tensor,
    ) -> None:
        """Integrate the measured change in speed across the flat turns."""
        # Projection along the boot rejects gravity on level snow. The other
        # terms let the fitted readout account for side slip, flexion and
        # rotation of the IMU relative to the feet.
        signals = inertial_features(q, gyro, accel, self.mount, self.gliding)
        self.impulse += CONTROL_DT * torch.where(active[:, None], signals, 0.0)
        self.speed = (self.impulse * weights[..., :-1]).sum(1) + weights[..., -1]


class Steering(RunoutSensors):
    """Generate training targets from a candidate set of feedback gains."""

    def __init__(self, base: torch.Tensor, count: int, mount: float):
        super().__init__(base, count, mount)
        self.turn = base.new_zeros(count, dtype=torch.long)
        self.pressed = torch.zeros_like(self.gliding)
        self.drag = base.new_zeros(count)
        self.balanced = torch.zeros_like(self.gliding)
        self.pivot_ready = torch.zeros_like(self.gliding)

    def glide(
        self,
        weight: torch.Tensor,
        q: torch.Tensor,
        gyro: torch.Tensor,
        accel: torch.Tensor,
        active: torch.Tensor,
    ) -> torch.Tensor:
        """Learn to damp residual oscillation with both legs and the waist."""
        self.measure_glide(q, gyro, accel, active)
        split, roll, twist, lean = (
            (self.motion[:, :, None] * weight.view(-1, 4, 4))
            .sum(1)
            .clamp(-0.15, 0.15)
            .unbind(1)
        )
        target = self.base.expand(len(gyro), -1).clone()
        for j, sign in ((0, 1), (6, -1)):
            target[:, j] -= sign * split
            target[:, j + 1] += roll
            target[:, j + 2] += twist
            target[:, j + 3] += sign * split
        target[:, 13] += lean
        return target

    def ready(
        self,
        accel: torch.Tensor,
        recovering: torch.Tensor,
        onset: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Feel sustained loading as the skis come out of the landing."""
        self.measure_load(accel, recovering)
        if onset is not None:
            return recovering & (self.load > onset)
        self.pressed |= self.load > 16
        return recovering & self.pressed & (self.load < 10.6)

    def brake(
        self,
        q: torch.Tensor,
        gyro: torch.Tensor,
        accel: torch.Tensor,
        active: torch.Tensor,
        threshold: torch.Tensor | None = None,
        velocity: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Wait for quiet knees and firm, even support after changing edges."""
        balanced = (
            active
            & ((self.relax > 0.85) | self.gliding)
            & (gyro.norm(dim=1) < 0.36)
            & ((q[:, 3] - q[:, 9]).abs() < 0.10)
            & (accel[:, 1].abs() < 2.2)
            & ((accel[:, 2] - 9.81).abs() < 2.2)
        )
        self.balanced = balanced
        self.steady = torch.lerp(self.steady, balanced.float(), 0.056)
        self.gliding |= self.steady > 0.24
        if velocity is not None:
            assert threshold is not None
            self.estimate_speed(velocity, q, gyro, accel, active)
            self.pivot_ready = balanced & (self.steady > 0.66)
            return self.pivot_ready & (self.speed <= threshold)
        # Residual bank at speed can catch an edge in the pivot. Require
        # sustained support through the glide, including the latest sample.
        if threshold is None:
            return balanced & (self.steady > 0.999)
        # On level snow the forward accelerometer signal falls with air
        # resistance. Filter only during a quiet glide, after the edge release.
        self.drag = torch.where(
            self.steady > 0.69,
            torch.lerp(self.drag, -accel[:, 0] - threshold, 0.035),
            0.0,
        )
        ready = (self.steady > 0.990) & (self.drag < 0)
        return balanced & (ready | (self.steady > 0.999999))

    def act(
        self,
        weight: torch.Tensor,
        previous: torch.Tensor,
        q: torch.Tensor,
        dq: torch.Tensor,
        gyro: torch.Tensor,
        accel: torch.Tensor,
        active: torch.Tensor | None = None,
        release: torch.Tensor | None = None,
        across: bool = False,
        side: torch.Tensor | None = None,
        pair_counts: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if active is None:
            active = torch.ones_like(self.pressed)
        self.measure_turn(q, gyro, active, side, use_boot=weight.size(-1) > ARC)
        # A longer runout can use a second set of gains for the slower turns.
        # Only measured edge changes advance the controller to the next pair.
        pairs = weight.size(1) if weight.ndim == 3 else 1
        last_turn = 2 * (pairs if pair_counts is None else pair_counts)
        if pair_counts is not None:
            table = weight
            ids = torch.arange(len(weight), device=weight.device)
            weight = table[ids, torch.minimum(self.turn // 2, pair_counts - 1)]
        elif pairs > 1:
            table = weight[0]
            weight = table[(self.turn // 2).clamp_max(pairs - 1)]
        if weight.size(1) > ARC:
            first, second, last = weight[:, ARC:].tanh().unbind(1)
            enter, reverse, exit_angle = (
                0.32 + 0.16 * first,
                -0.32 + 0.16 * second,
                -0.14 + 0.14 * last,
            )
            weight = weight[:, :ARC]
        else:
            enter, reverse, exit_angle = 0.43, -0.43, -0.13
        odd = self.turn % 2 == 1
        reverse_edge = torch.where(
            odd, self.direction < reverse, self.direction > enter
        )
        switch = (self.turn < last_turn) & reverse_edge
        center = (self.turn == last_turn) & (self.direction > exit_angle)
        if across:
            center = torch.zeros_like(switch)
        self.turn = self.turn + ((switch | center) & active)
        complete = self.turn >= last_turn + int(not across)
        drive = torch.where(~complete & active, 1.0 - 2.0 * (self.turn % 2), 0.0)
        if side is not None:
            drive = drive * side
        if pair_counts is not None:
            weight = table[ids, torch.minimum(self.turn // 2, pair_counts - 1), :ARC]
        elif pairs > 1:
            weight = table[(self.turn // 2).clamp_max(pairs - 1), :ARC]
        level = None
        if release is not None:
            # After the second edge change, damp the lean and let the skis
            # run flat. Keep correcting lateral disturbances until braking.
            level = complete & active
            weight = torch.where(level[:, None], release, weight)
        self.track_pressure(drive, level)
        work = 1 - self.relax
        lateral, support = edge_features(
            q, dq, gyro, accel, self.bank, self.effort, self.tail, work
        )
        split, roll, twist, counter, lean, swing = (
            (lateral[:, :, None] * weight[:, :STEER].view(-1, 8, 6))
            .sum(1)
            .tanh()
            .unbind(1)
        )
        flex, pitch, width, waist, poles = (
            (support[:, :, None] * weight[:, STEER:].view(-1, 5, 5))
            .sum(1)
            .tanh()
            .unbind(1)
        )
        target = self.base.expand_as(previous).clone()
        for j, sign in ((0, 1), (6, -1)):
            knee = 0.19 * work + 0.45 * flex + sign * 0.51 * split
            target[:, j] += -knee - 0.25 * pitch
            target[:, j + 1] += 0.33 * roll + sign * (0.117 * work + 0.091 * width)
            target[:, j + 2] += 0.255 * twist
            target[:, j + 3] += knee
            arm = 15 + (7 if j else 0)
            target[:, arm] += 0.36 * sign * swing - 0.22 * work
            target[:, arm + 1] += sign * (0.34 * work + 0.21 * poles)
        target[:, 12] += 0.54 * counter
        target[:, 13] += 0.27 * lean
        target[:, 14] += 0.21 * waist
        return torch.lerp(previous, target, 0.24)
