"""Direct joint control from recent onboard sensor readings and inferred intent.

The recurrent policy has no input for episode time, a motion clip, or a
desired joint sequence. A fixed crouch is the coordinate origin and is used
during the initial terrain check. The same weights serve all the maneuvers.
"""

import torch
from torch import nn

from skiing.control import (
    BASE,
    BRAKE,
    CARVE,
    INTENT_CODE,
    LEAN,
    MIRROR_JOINTS,
    MIRROR_SIGNS,
    MOTORS,
    NAMES,
    WAIT,
)
from skiing.finish import RunoutHead, RunoutState
from skiing.vision import FEATURES, LATENT

# The sequence collector writes these fields in motor order. It keeps the
# teacher's target and simulator diagnostics outside the policy input.
SIGNALS = (MOTORS, MOTORS, 3, 3, 4, LATENT, FEATURES, MOTORS)
READINGS = sum(SIGNALS)
INTENT = INTENT_CODE + 2 * MOTORS
# An optional set of learned cross-joint gains from eight onboard signals
# to the legs and waist. Zero initialization preserves the teacher exactly.
FEEDBACK = 8 * 15
ARM_FEEDBACK = 8 * 14
TRACKING = INTENT + FEEDBACK + ARM_FEEDBACK
TRACKING_GAINS = 8 * 15
STANCE = TRACKING + TRACKING_GAINS
STANCE_GAINS = 8 * 15
ADAPTIVE = STANCE + STANCE_GAINS
# Three estimates, each with a constant, knee split and knee rate term.
ADAPTIVE_GAINS = 3 * 3 * 15
DECODER = ADAPTIVE + ADAPTIVE_GAINS


def adaptive_width(hidden: int) -> int:
    """Include the affine decoder in the intent row, alongside its gains."""
    return DECODER + 3 * (hidden + 1)


class DirectMotor(nn.Module):
    base: torch.Tensor
    scale: torch.Tensor
    limits: torch.Tensor
    flip_sign: torch.Tensor
    flip_index: torch.Tensor

    def __init__(
        self,
        limits: torch.Tensor,
        width: int = 192,
        reliance: float = 0.45,
        canonical: bool = False,
        columns: int = INTENT,
    ):
        super().__init__()
        self.width = width
        self.runout: RunoutHead | None = None
        self.reliance = reliance
        self.canonical = canonical
        if columns not in (
            INTENT,
            INTENT + FEEDBACK,
            TRACKING,
            STANCE,
            ADAPTIVE,
            adaptive_width(width),
        ):
            raise ValueError("Unrecognized intent table width")
        self.feedback = columns > INTENT
        self.arm_feedback = columns > INTENT + FEEDBACK
        self.tracking = columns > TRACKING
        self.stance = columns > STANCE
        self.adaptive = columns > ADAPTIVE
        if canonical:
            # Reflect right-opening carving and short turns into one frame.
            # Handedness flips the axial gyro differently from acceleration.
            image = tuple(i * 8 + 7 - j for i in range(12) for j in range(8))
            start = READINGS - MOTORS - FEATURES
            indices = (
                *MIRROR_JOINTS,
                *(j + MOTORS for j in MIRROR_JOINTS),
                *range(2 * MOTORS, start),
                *(start + j for j in image),
                *(READINGS - MOTORS + j for j in MIRROR_JOINTS),
            )
            axes = (-1, 1, -1, 1, -1, 1, 1, -1, 1, -1)
            signs = MIRROR_SIGNS * 2 + axes + (1,) * (LATENT + FEATURES) + MIRROR_SIGNS
            self.register_buffer("flip_index", torch.tensor(indices), persistent=False)
            self.register_buffer(
                "flip_sign", torch.tensor(signs, dtype=torch.float32), persistent=False
            )
        self.register_buffer("base", torch.tensor(BASE))
        self.register_buffer("limits", limits.clone())
        self.register_buffer(
            "scale",
            torch.tensor(
                [0.45, 0.15, 0.23, 0.51, 0.27, 0.16] * 2
                + [0.42, 0.22, 0.17]
                + [0.61, 0.46, 0.35, 0.45, 0.51, 0.62, 0.56] * 2
            ),
        )
        self.option = nn.Embedding(len(NAMES), columns)
        self.proprio = nn.Sequential(
            nn.Linear(READINGS, 128), nn.SiLU(), nn.Linear(128, 96)
        )
        self.history = nn.GRU(96 + INTENT_CODE, width, batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(width + 96 + INTENT_CODE, 256),
            nn.SiLU(),
            nn.Linear(256, 192),
            nn.SiLU(),
            nn.Linear(192, MOTORS),
        )

    def forward(
        self,
        readings: torch.Tensor,
        mode: torch.Tensor,
        state: torch.Tensor | None = None,
        adjustment: torch.Tensor | None = None,
        runout: RunoutState | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        mirror = (mode == 3) | (mode == 5) | (mode == BRAKE + 1)
        if self.canonical:
            readings = torch.where(
                mirror[..., None],
                readings.index_select(-1, self.flip_index) * self.flip_sign,
                readings,
            )
            mode = mode - mirror.long()
        q, dq, gyro, accel, orientation, code, depth, last = readings.split(
            SIGNALS, dim=-1
        )
        x = torch.cat(
            (
                (q - self.base) / self.scale,
                dq * 0.16,
                gyro * 0.4,
                accel * 0.04,
                orientation * 2,
                code * 0.32,
                depth * 0.045,
                (last - self.base) / self.scale * self.reliance,
            ),
            dim=-1,
        ).clamp(-4, 4)
        row = self.option(mode)
        if adjustment is not None:
            row = row + adjustment
        code, trim, gain = row[..., :INTENT].split(
            (INTENT_CODE, MOTORS, MOTORS), dim=-1
        )
        if runout is not None:
            assert self.runout is not None
            turning = runout.active[:, None] & (mode == CARVE)
            code = torch.where(
                turning[..., None], self.runout.carve_code[runout.surface, None], code
            )
        inputs = torch.cat((self.proprio(x), code), dim=-1)
        memory, state = self.history(inputs, state)
        estimate = self.head(torch.cat((memory, inputs), dim=-1))
        offset = estimate * (1 + gain) + trim
        if self.feedback:
            # Project the initial up axis into the current IMU frame.
            # These components are continuous through full rotations.
            w, i, j, k = orientation.unbind(-1)
            sensed = torch.stack(
                (
                    q[..., 3] - q[..., 9],
                    0.14 * (dq[..., 3] - dq[..., 9]),
                    *(gyro * 0.4).unbind(-1),
                    accel[..., 1] * 0.08,
                    4 * (i * k - w * j),
                    4 * (j * k + w * i),
                ),
                -1,
            ).clamp(-3, 3)
            gains = row[..., INTENT : INTENT + FEEDBACK].unflatten(-1, (8, 15))
            correction = (sensed[..., None] * gains).sum(-2)
            if self.tracking:
                # Tracking error and encoder rate are available before issuing
                # the next command. No measured or simulated ski load is used.
                error = ((last[..., :12] - q[..., :12]) - 0.04 * dq[..., :12]) * 8
                legs = error.unflatten(-1, (2, 6))
                inputs = legs[..., :4].flatten(-2).clamp(-2.5, 2.5)
                tracking = row[..., TRACKING:STANCE].unflatten(-1, (8, 15))
                correction = correction + (inputs[..., None] * tracking).sum(-2)
            if self.stance:
                # Normalize the changing knee split by its instantaneous
                # amplitude. This distinguishes a fading turn from a large
                # one at the same point in the weight transfer.
                split = q[..., 3] - q[..., 9]
                rate = 0.23 * (dq[..., 3] - dq[..., 9])
                amplitude = (split.square() + rate.square() + 0.08).sqrt()
                # Measured hip abduction and the projected short-term change.
                roll = q[..., 1:12:6] + 0.05 * dq[..., 1:12:6]
                balance = torch.stack(
                    (
                        4 * (w * k + i * j),
                        split / amplitude,
                        rate / amplitude,
                        2 * (amplitude - 0.7),
                        2 * (q[..., 3] + q[..., 9] - 2),
                        *(2 * roll).unbind(-1),
                        (accel[..., 2] - 9.81) * 0.2,
                    ),
                    -1,
                ).clamp(-2.5, 2.5)
                stance = row[..., STANCE:ADAPTIVE].unflatten(-1, (8, 15))
                correction = correction + (balance[..., None] * stance).sum(-2)
                if self.adaptive:
                    # Decode the current GRU state. No simulator value or
                    # calibration rollout is needed to make a prediction.
                    decoder = row[..., DECODER:].unflatten(-1, (3, self.width + 1))
                    estimate = (decoder[..., :-1] @ memory.unsqueeze(-1)).squeeze(-1)
                    estimate = (estimate + decoder[..., -1]).clamp(-1.5, 1.5)
                    movement = torch.stack(
                        (torch.ones_like(split), split / amplitude, rate / amplitude),
                        -1,
                    )
                    factors = (estimate[..., None] * movement.unsqueeze(-2)).flatten(-2)
                    gains = row[..., ADAPTIVE:DECODER].unflatten(-1, (9, 15))
                    correction = correction + (factors[..., None] * gains).sum(-2)
            if self.arm_feedback:
                # A plant can lead the edge change. Knee rates, body rates and
                # waist yaw distinguish entering a turn from leaving it.
                motion = torch.stack(
                    (
                        q[..., 3] - q[..., 9],
                        0.14 * (dq[..., 3] - dq[..., 9]),
                        0.4 * gyro[..., 0],
                        0.4 * gyro[..., 2],
                        2 * q[..., 12],
                        q[..., 3] + q[..., 9] - 2.0,
                        4 * (j * k + w * i),
                        torch.ones_like(w),
                    ),
                    -1,
                ).clamp(-3, 3)
                arm_gains = row[..., INTENT + FEEDBACK : TRACKING].unflatten(
                    -1, (8, 14)
                )
                arms = (motion[..., None] * arm_gains).sum(-2)
                correction = torch.cat((correction, arms), -1)
            else:
                correction = nn.functional.pad(correction, (0, MOTORS - 15))
            offset = offset + correction
        action = self.base + self.scale * offset
        if self.canonical:
            action = torch.where(
                mirror[..., None],
                action.index_select(-1, self.flip_index[:MOTORS])
                * self.flip_sign[:MOTORS],
                action,
            )
        if runout is not None:
            assert self.runout is not None
            decoded = self.runout(
                runout.features,
                state[0],
                last[:, 0] - self.base,
                runout.index,
                runout.surface,
            )
            action = torch.where(
                runout.active[:, None, None], (self.base + decoded)[:, None], action
            )
        return action, state

    def command(
        self,
        target: torch.Tensor,
        q: torch.Tensor,
        mode: torch.Tensor,
        runout: RunoutState | None = None,
    ) -> torch.Tensor:
        # A hardware packet has the stock channel order. The boot carries
        # the moment at each ankle, so those four slots never drive a servo.
        waiting = mode == WAIT
        if runout is not None:
            waiting &= ~runout.active
        pose = torch.where(waiting[:, None], self.base, target)
        pose = pose.clamp(self.limits[:, 0], self.limits[:, 1])
        pose[:, 4:12:6] = -LEAN
        pose[:, 5:12:6] = 0
        return pose


class DirectState:
    """Persistent, per-robot history. The motor sees no wall time or tick."""

    def __init__(self, actor: DirectMotor, count: int, device: str):
        self.actor = actor
        self.tick = torch.zeros(count, dtype=torch.long, device=device)
        self.mode = torch.full_like(self.tick, WAIT)
        self.packet = torch.zeros((count, READINGS), device=device)
        self.last = actor.base.expand(count, -1).clone()
        self.quat = torch.zeros((count, 4), device=device)
        self.gyro = torch.zeros((count, 3), device=device)
        self.memory = torch.zeros((1, count, actor.width), device=device)

    def reset(self, ids: torch.Tensor, mode: torch.Tensor) -> None:
        self.mode[ids] = mode
        self.tick[ids] = 0
        self.last[ids] = self.actor.base
        self.quat[ids] = 0
        self.quat[ids, 0] = 1
        self.gyro[ids] = 0
        self.memory[:, ids] = 0

    def act(
        self,
        q: torch.Tensor,
        dq: torch.Tensor,
        gyro: torch.Tensor,
        accel: torch.Tensor,
        code: torch.Tensor,
        depth: torch.Tensor,
        adjustment: torch.Tensor | None = None,
        gliding: torch.Tensor | None = None,
        runout: RunoutState | None = None,
    ) -> torch.Tensor:
        # Trapezoidal integration of measured angular rate from the start pose.
        delta = 0.005 * (self.gyro + gyro) * (self.tick[:, None] > 0)
        w, v = self.quat[:, :1], self.quat[:, 1:]
        self.quat = nn.functional.normalize(
            torch.cat(
                (
                    w - (v * delta).sum(1, keepdim=True),
                    v + w * delta + torch.linalg.cross(v, delta),
                ),
                1,
            )
        )
        self.gyro.copy_(gyro)
        if gliding is not None:
            # The pivot is relative to the last glide, in either direction.
            # Both skis are flat. Estimate pelvic pitch from the rigid boot
            # and the summed sagittal encoder angles of each leg.
            pitch = -0.25 * (q[:, 0] + q[:, 3] + q[:, 4] + q[:, 6] + q[:, 9] + q[:, 10])
            zeros = torch.zeros_like(pitch)
            local = torch.stack((pitch.cos(), zeros, pitch.sin(), zeros), 1)
            self.quat = torch.where(gliding[:, None], local, self.quat)
        self.packet = torch.cat(
            (q, dq, gyro, accel, self.quat, code, depth, self.last), dim=1
        )
        proposal, self.memory = self.actor(
            self.packet[:, None], self.mode[:, None], self.memory, adjustment, runout
        )
        self.last = self.actor.command(proposal[:, 0], q, self.mode, runout)
        self.tick += 1
        return self.last
