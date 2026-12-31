"""Learned terrain features, launch classifier and trick scores."""

import torch
from torch import nn

from skiing.control import TRICKS

# One group per 4 adjacent pixels. Use the unobstructed upper two thirds.
FEATURES = 12 * 8
LATENT = 32
CONTEXT = LATENT + 6
SENSOR_CONTEXT = CONTEXT + 6


def image_features(depth: torch.Tensor) -> torch.Tensor:
    """Pool valid inverse depths. A plane has affine disparity in image space."""
    cells = depth[:, :12].reshape(-1, 12, 8, 4)
    valid = (cells >= 0.28) & (cells <= 6.0)
    count = valid.sum(-1)
    disparity = torch.where(valid, 1 / cells.clamp_min(0.28), 0.0).sum(-1)
    rows = torch.arange(12, device=depth.device, dtype=depth.dtype)[None, :, None]
    # Center about a typical flat-snow view at the initial crouch.
    reference = 0.582 + 0.020 * rows
    contrast = (disparity / count.clamp_min(1) - reference) * 80
    return torch.where(count > 0, contrast.clamp(-6, 6), 0.0).flatten(1)


def curvature(depth: torch.Tensor) -> torch.Tensor:
    """Positive disparity curvature means the snow is rising toward the skier.

    On a plane, inverse depth varies affinely with row even if the camera
    pitches or rolls. Difference equally spaced rows within each column,
    rejecting invalid triples and limiting the contribution of occluders.
    """
    samples = torch.stack((depth[:, :3], depth[:, 4:7], depth[:, 8:11]), dim=1)
    valid = ((samples > 0.95) & (samples < 4.0)).all(1)
    top, middle, bottom = samples.clamp_min(0.95).reciprocal().unbind(1)
    bend = (top + bottom - 2 * middle).clamp(-0.026, 0.026)
    count = valid.sum((1, 2))
    value = torch.where(valid, bend, 0.0).sum((1, 2))
    return torch.where(count >= 48, value / count.clamp_min(1), 0.0)


class Vision(nn.Module):
    """Encode the current and preceding 25 Hz images, including approach phase."""

    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(FEATURES * 2, 128),
            nn.SiLU(),
            nn.Linear(128, 64),
            nn.SiLU(),
            nn.Linear(64, LATENT),
            nn.Tanh(),
        )
        self.readout = nn.Linear(LATENT, 4)

    def forward(self, pair: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        code = self.encoder(pair)
        return code, self.readout(code)


class Perception(nn.Module):
    """Visual features, terrain classifier and aerial outcome scores."""

    def __init__(self):
        super().__init__()
        self.vision = Vision()
        self.technique = nn.Sequential(
            nn.Linear(7, 48),
            nn.SiLU(),
            nn.Linear(48, 32),
            nn.SiLU(),
            nn.Linear(32, 5),
        )
        self.outcomes = nn.Sequential(
            nn.Linear(SENSOR_CONTEXT, 64),
            nn.SiLU(),
            nn.Linear(64, 48),
            nn.SiLU(),
            nn.Linear(48, len(TRICKS)),
        )

    def ground(self, start: torch.Tensor, mean_imu: torch.Tensor) -> torch.Tensor:
        # A calibrated, stationary pelvis accelerometer before launch and
        # the first few moving samples. Do not use world orientation.
        pitch = torch.atan2(-start[:, 0], start[:, 2])
        gyro, accel = mean_imu.split(3, dim=1)
        return self.technique(
            torch.cat((((pitch - 0.125) * 45)[:, None], gyro * 20, accel), dim=1)
        )
