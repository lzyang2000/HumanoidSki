"""Fit joint and edge-choice readouts on the same rollouts as inertial speed."""

import torch
import torch.nn.functional as F

from skiing.control import MOTORS, TRICKS
from skiing.finish import (
    BALANCE,
    DECISION,
    EDGE,
    GLIDE,
    INPUTS,
    RECOVER,
    RELEASE,
    action_features,
    balance_features,
    history,
    transition_features,
)
from skiing.policy import Policy
from skiing.runout import ARC


def decoder(x: torch.Tensor, last: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Ridge fit with one autoregressive coefficient per output joint.

    Eliminate the common feature matrix once. Each motor can retain its own
    previous target without fitting a dense motor-to-motor recurrence.
    """
    x = F.pad(x.double(), (0, 1), value=1)
    last, target = last.double(), target.double()
    gram = x.T @ x
    ridge = len(x) * 1e-12
    gram.diagonal().add_(ridge)
    cross = x.T @ torch.cat((target, last), 1)
    fit, residual = torch.linalg.solve(gram, cross).chunk(2, 1)
    lag = cross[:, target.size(1) :]
    num = (last * target).sum(0) - (lag * fit).sum(0)
    den = last.square().sum(0) - (lag * residual).sum(0)
    keep = (num / (den.clamp_min(0) + ridge)).clamp(-1, 1)
    weight = fit - residual * keep
    return torch.cat((weight[:-1], keep[None], weight[-1:])).float()


def glide_decoder(
    x: torch.Tensor, last: torch.Tensor, target: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fit the slope on unsaturated observations and learn the output range."""
    if len(target) < 64:
        raise RuntimeError("Not enough glide demonstrations")
    peak = target.abs().amax(1)
    limit = peak.max()
    # Subtracting each joint's neutral pose introduces a few ulps of noise
    # at the plateau. Fitting clipped rows biases the first command after a turn.
    interior = peak < limit - 8 * torch.finfo(target.dtype).eps
    if interior.sum() < 64:
        raise RuntimeError("Not enough unsaturated glide demonstrations")
    return decoder(x[interior], last[interior], target[interior]), limit


def discriminate(x: torch.Tensor, labels: torch.Tensor, count: int) -> torch.Tensor:
    """Estimate competing next actions from inertial history and GRU activations."""
    x = x.double()
    scale = x.std(0, correction=0).clamp_min(1e-4)
    codes = F.one_hot(labels, count).double()
    n = codes.sum(0)
    if not n.all():
        raise RuntimeError("Missing an edge action in the training histories")
    means = (codes.T @ x) / n[:, None]
    errors = x - means[labels]
    cov = (errors.T @ errors) / len(x)
    cov.diagonal().add_(scale.square() * 0.04)
    weight = torch.linalg.solve(cov, means.T)
    bias = -0.5 * (weight.T * means).sum(1)
    return torch.cat((weight, bias[None])).float()


class Demonstrations:
    """Collect teacher decisions and pre-limit motor targets during calibration."""

    def __init__(self, route: dict[str, torch.Tensor], wall: bool):
        steering = torch.atleast_2d(route["steer"])
        pairs = steering[:, :ARC].repeat_interleave(2, 0)
        self.wall = wall
        # The search already learned the hidden sensor projections. The
        # student learns the output map, transitions and brake readiness.
        self.layers = torch.cat(
            (pairs.new_zeros(RELEASE, ARC), route["release"][None], pairs)
        )
        self.samples: list[torch.Tensor] = []
        self.batches: list[torch.Tensor] = []

    def reset(self, policy: Policy) -> None:
        self.previous = torch.zeros_like(policy.jump)
        self.relax = torch.zeros_like(policy.coverage)
        self.recurrent = policy.ctrl.memory[0]

    def observe(self, policy: Policy, retired: torch.Tensor) -> None:
        steering = policy.steering
        assert steering is not None
        motor = policy.ctrl
        # Keep complete blocks of mirrored starts and every wall gesture.
        select = slice(512)
        q, dq, gyro, accel = motor.packet[select, : 2 * MOTORS + 6].split(
            (MOTORS, MOTORS, 3, 3), 1
        )
        turn = steering.turn[select]
        code = torch.where(turn + EDGE >= len(self.layers), RELEASE, turn + EDGE)
        code = torch.where(steering.gliding[select], GLIDE, code)
        code = torch.where(policy.carve_tick[select] < 0, RECOVER, code)
        valid = ~retired[select] & (
            (policy.carve_tick if self.wall else policy.recovery_tick)[select] >= 0
        )
        change = code != self.previous[select]
        score = torch.where(
            self.previous[select] >= EDGE,
            steering.direction[select],
            torch.where(
                self.previous[select] == RECOVER,
                steering.load[select],
                steering.steady[select],
            ),
        )
        steady = steering.balanced[select]
        # Once the skis have flattened, the teacher stops updating its
        # carving response. Only apply the release signal before gliding.
        relax = torch.where(self.previous[select] == GLIDE, 1.0, self.relax[select])
        measured = balance_features(q, gyro, accel, relax)
        switch = transition_features(self.recurrent[select], steering.impulse[select])
        x = action_features(steering, code, self.layers[code], q, dq, gyro, accel)
        y = policy.instructor_target[select] - motor.actor.base
        last = motor.packet[select, -MOTORS:] - motor.actor.base
        index = torch.where(
            code == RECOVER, policy.jump[select], len(TRICKS) + (code == GLIDE).long()
        )
        info = torch.stack(
            (
                valid,
                self.previous[select],
                code,
                change,
                score,
                steady,
                steering.pivot_ready[select],
                index,
            ),
            1,
        )
        self.samples.append(
            torch.cat(
                (info, measured, switch, x, history(motor.memory[0, select]), last, y),
                1,
            )
        )
        self.previous[select] = code
        self.relax = steering.relax
        self.recurrent = motor.memory[0]

    def end(self) -> None:
        rows = torch.cat(self.samples)
        self.samples.clear()
        valid = (rows[:, 0] > 0) & rows.isfinite().all(1)
        self.batches.append(rows[valid].cpu())

    def fit(self) -> dict[str, torch.Tensor]:
        data = torch.cat(self.batches)
        self.batches.clear()
        n = len(self.layers)
        info, motion, transitions, inputs, last, target = data.split(
            (8, BALANCE, DECISION, INPUTS, MOTORS, MOTORS), 1
        )
        _, prev, code, change, score, steady, ready, index = info.T
        stable = steady.bool()
        if not stable.any():
            raise RuntimeError("No balanced glides in runout calibration")
        # Find the widest separating margin on each axis, using rejected
        # samples that were inside all of the other support bounds.
        inside = motion[stable].amax(0)
        rejected = motion[~stable]
        outside = rejected > inside
        isolated = outside & (outside.sum(1, keepdim=True) == 1)
        nearest = rejected.masked_fill(~isolated, torch.inf).amin(0)
        balance = torch.where(nearest.isfinite(), (inside + nearest) / 2, inside)
        # Fit each event boundary to the two closest observations on
        # opposite sides. All numerical cutoffs are learned from this run.
        gates = data.new_zeros(n, 3)
        for i in range(n):
            if self.wall and i == RECOVER:
                continue
            use = prev == i
            if i == GLIDE:
                use &= stable
            event = ready.bool() if i == GLIDE else change.bool()
            before, after = score[use & ~event], score[use & event]
            if not len(before) or not len(after):
                raise RuntimeError(f"Missing a transition in calibration for state {i}")
            sign = 1.0 if after.mean() > before.mean() else -1.0
            boundary = ((before * sign).max() + (after * sign).min()) * 0.5
            gates[i, 0] = sign
            gates[i, 1] = -boundary
            if i >= EDGE:
                gates[i, 2] = sign
        pick = change.bool() & (prev >= EDGE)
        x = transitions[pick]
        # The first approach always starts on the entry edge. Subsequent
        # decisions can select a new edge or release into a glide.
        labels = (code[pick].long() - EDGE).clamp_min(0)
        choice = discriminate(x, labels, n - EDGE)
        exact = ((x @ choice[:-1] + choice[-1]).argmax(1) == labels).float().mean()
        print(
            "Edge decisions",
            len(labels),
            float(exact),
            "support",
            balance.tolist(),
            flush=True,
        )
        joints = data.new_zeros(len(TRICKS) + 2, INPUTS + 2, MOTORS)
        limit = None
        for i in range(len(TRICKS) if self.wall else 0, len(joints)):
            use = index == i
            x, prior, y = inputs[use], last[use], target[use]
            if i == len(joints) - 1:
                weights, limit = glide_decoder(x, prior, y)
            elif len(x) < 64:
                raise RuntimeError(f"Not enough joint targets for action {i}")
            else:
                weights = decoder(x, prior, y)
            predicted = x @ weights[:-2] + prior * weights[-2] + weights[-1]
            if limit is not None:
                predicted = predicted.clamp(-limit, limit)
            error = (predicted - y).abs()
            print(
                "Joint readout",
                i,
                len(y),
                "MAE mrad",
                float(error.mean() * 1000),
                "max mrad",
                float(error.max() * 1000),
                flush=True,
            )
            joints[i] = weights
        assert limit is not None
        return {
            "joints": joints,
            "glide_limit": limit,
            "projection": self.layers.cpu(),
            "switch": gates,
            "transition": choice,
            "balance": balance,
        }
