"""Recurrent motor readout for the interval between touchdown and braking."""

import torch
from torch import nn

from skiing.control import INTENT_CODE, MOTORS, TRICKS
from skiing.runout import (
    ARC,
    INERTIAL,
    STEER,
    RunoutSensors,
    edge_features,
    landing_features,
    tilt_frame,
)

RECOVER, GLIDE, RELEASE, EDGE = range(4)
HISTORY = 16
BALANCE = 5
SENSORS = 12
INPUTS = SENSORS + HISTORY
# Two of the integrated features are only nonzero after the last turn.
DECISION = HISTORY + INERTIAL - 2


def history(memory: torch.Tensor) -> torch.Tensor:
    """Pool adjacent channels of the shared motor GRU."""
    return memory.unflatten(1, (HISTORY, -1)).mean(-1)


def balance_features(
    q: torch.Tensor, gyro: torch.Tensor, accel: torch.Tensor, relax: torch.Tensor
) -> torch.Tensor:
    return torch.stack(
        (
            gyro.norm(dim=1),
            (q[:, 3] - q[:, 9]).abs(),
            accel[:, 1].abs(),
            (accel[:, 2] - 9.81).abs(),
            1.0 - relax,
        ),
        1,
    )


def transition_features(memory: torch.Tensor, impulse: torch.Tensor) -> torch.Tensor:
    return torch.cat((history(memory), impulse[:, :-2]), 1)


def action_features(
    sensors: RunoutSensors,
    token: torch.Tensor,
    layer: torch.Tensor,
    q: torch.Tensor,
    dq: torch.Tensor,
    gyro: torch.Tensor,
    accel: torch.Tensor,
) -> torch.Tensor:
    """Use the same observations during calibration and live inference."""
    # Calibration may subsample the first block of environments.
    n = len(q)
    lateral, support = edge_features(
        q,
        dq,
        gyro,
        accel,
        sensors.bank[:n],
        sensors.effort[:n],
        sensors.tail[:n],
        1 - sensors.relax[:n],
    )
    x = (lateral[:, :, None] * layer[:, :STEER].view(-1, 8, 6)).sum(1)
    y = (support[:, :, None] * layer[:, STEER:].view(-1, 5, 5)).sum(1)
    edge = torch.cat((x.tanh(), y.tanh(), support[:, :1]), 1)
    contact = landing_features(sensors.base, q, dq, gyro, accel)
    landing = nn.functional.pad(contact, (0, SENSORS - contact.size(1)))
    glide = nn.functional.pad(sensors.motion[:n], (0, SENSORS - sensors.motion.size(1)))
    turn = torch.where((token == GLIDE)[:, None], glide, edge)
    return torch.where((token == RECOVER)[:, None], landing, turn)


class RunoutHead(nn.Module):
    """Conditional joint decoder of the motor GRU, fit on closed-loop rollouts."""

    layers: torch.Tensor
    switch: torch.Tensor
    choice: torch.Tensor
    balance: torch.Tensor
    joints: torch.Tensor
    glide_limit: torch.Tensor
    carve_code: torch.Tensor

    def __init__(
        self,
        runout: dict[str, torch.Tensor],
        wall: dict[str, torch.Tensor] | None = None,
        *,
        carve_code: torch.Tensor,
    ):
        super().__init__()
        routes = [runout]
        if wall is not None and "joints" in wall:
            routes.append(wall)
        codes = [w.get("carve_code", carve_code) for w in routes]
        if any(x.shape != (INTENT_CODE,) or not x.isfinite().all() for x in codes):
            raise ValueError("Invalid carving intent for the runout")
        self.register_buffer("carve_code", torch.stack(codes))
        for weights in routes:
            layers = weights.get("projection")
            if layers is None or layers.ndim != 2 or len(layers) <= EDGE:
                raise ValueError("Missing runout sensor projections")
            count = len(layers)
            shapes = {
                "projection": (count, ARC),
                "switch": (count, 3),
                "transition": (DECISION + 1, count - EDGE),
                "balance": (BALANCE,),
                "joints": (len(TRICKS) + 2, INPUTS + 2, MOTORS),
                "glide_limit": (),
            }
            for key, shape in shapes.items():
                if (
                    key not in weights
                    or weights[key].shape != shape
                    or not weights[key].isfinite().all()
                ):
                    raise ValueError(f"Expected finite runout {key} of shape {shape}")
            if weights["glide_limit"] <= 0:
                raise ValueError("Expected a positive glide limit")
        # Wall exits and jump exits can share a batch. Pad only the action
        # dimension, making unused choices unreachable in the argmax.
        width = max(len(weights["switch"]) for weights in routes)
        for name, key in (("layers", "projection"), ("switch", "switch")):
            self.register_buffer(
                name,
                torch.stack(
                    [
                        nn.functional.pad(w[key], (0, 0, 0, width - len(w[key])))
                        for w in routes
                    ]
                ),
            )
        choices = runout["transition"].new_zeros(
            len(routes), DECISION + 1, width - EDGE
        )
        choices[:, -1] = torch.finfo(choices.dtype).min
        for i, w in enumerate(routes):
            choices[i, :, : w["transition"].size(1)] = w["transition"]
        self.register_buffer("choice", choices)
        for key in ("balance", "joints", "glide_limit"):
            self.register_buffer(key, torch.stack([w[key] for w in routes]))

    def next_edge(
        self, memory: torch.Tensor, impulse: torch.Tensor, surface: torch.Tensor
    ) -> torch.Tensor:
        # Classify the next edge or a release from measured motion. No turn
        # counter, duration, requested number of turns or future samples.
        x = transition_features(memory, impulse)
        weights = self.choice[surface]
        scores = torch.bmm(x[:, None], weights[:, :-1]).squeeze(1) + weights[:, -1]
        prediction = scores.argmax(1)
        return torch.where(prediction == 0, RELEASE, prediction + EDGE)

    def forward(
        self,
        features: torch.Tensor,
        memory: torch.Tensor,
        last: torch.Tensor,
        index: torch.Tensor,
        surface: torch.Tensor,
    ) -> torch.Tensor:
        x = torch.cat((features, history(memory)), 1)
        weights = self.joints[surface, index]
        change = torch.bmm(x[:, None], weights[:, :-2]).squeeze(1)
        offset = change + weights[:, -2] * last + weights[:, -1]
        limit = self.glide_limit[surface, None]
        return torch.where(
            (index == len(TRICKS) + 1)[:, None], offset.clamp(-limit, limit), offset
        )


class RunoutState(RunoutSensors):
    """Onboard filter state for the motor's post-landing action head."""

    def __init__(self, base: torch.Tensor, count: int, mount: float):
        super().__init__(base, count, mount)
        self.token = base.new_zeros(count, dtype=torch.long)
        self.active = torch.zeros_like(self.gliding)
        self.features = base.new_zeros(count, SENSORS)
        self.index = torch.zeros_like(self.token)
        self.surface = torch.zeros_like(self.token)

    def observe(
        self,
        head: RunoutHead,
        q: torch.Tensor,
        dq: torch.Tensor,
        gyro: torch.Tensor,
        accel: torch.Tensor,
        memory: torch.Tensor,
        stationary: torch.Tensor,
        quat: torch.Tensor,
        jump: torch.Tensor,
        active: torch.Tensor,
        side: torch.Tensor | None,
        velocity: torch.Tensor,
        threshold: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        self.active = active
        recovering = active & (self.token == RECOVER)
        self.measure_load(accel, recovering)
        if side is not None:
            self.surface = (side != 0).long()
            side = torch.where(side == 0, 1.0, side)
        wall = self.surface.bool()
        gates = head.switch[self.surface, self.token]
        # The wall rider has already detected the final landing.
        start = recovering & (wall | (self.load * gates[:, 0] + gates[:, 1] > 0))
        self.rotation = torch.where(
            (start & ~wall)[:, None], tilt_frame(stationary, quat), self.rotation
        )
        carving = (active & ~recovering) | start
        balance = balance_features(q, gyro, accel, self.relax)
        stable = (balance <= head.balance[self.surface]).all(1) & carving
        self.steady = torch.lerp(self.steady, stable.float(), 0.056)
        flatten = (self.token == RELEASE) & (
            self.steady * gates[:, 0] + gates[:, 1] > 0
        )
        self.token.masked_fill_(start, EDGE)
        self.token.masked_fill_(flatten, GLIDE)
        self.gliding = self.token == GLIDE
        self.estimate_speed(velocity, q, gyro, accel, carving)
        gates = head.switch[self.surface, self.token]
        pivot = (
            self.gliding
            & stable
            & (self.steady * gates[:, 0] + gates[:, 1] > 0)
            & (self.speed <= threshold)
        )
        self.measure_turn(q, gyro, carving, side)
        change = (self.token >= EDGE) & (self.direction * gates[:, 0] + gates[:, 1] > 0)
        self.token = torch.where(
            change, head.next_edge(memory, self.impulse, self.surface), self.token
        )
        drive = head.switch[self.surface, self.token, 2] * carving
        if side is not None:
            drive = drive * side
        self.track_pressure(drive, (self.token == RELEASE) | self.gliding)
        self.measure_glide(q, gyro, accel, self.gliding)
        self.features = action_features(
            self, self.token, head.layers[self.surface, self.token], q, dq, gyro, accel
        )
        self.index = torch.where(
            carving, len(TRICKS) + self.gliding.long(), jump.clamp_min(0)
        )
        return start, pivot
