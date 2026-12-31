"""A low-dimensional search space for training demonstrations from scratch."""

import math

import torch

from skiing.body import Body
from skiing.control import BASE

DIM = 21
WITH_WRISTS = DIM + 4
KNOTS = 12
# The first terms are an offset, sinusoidal pairs and the initial transient.
TERMS = 8


def directions(device: str) -> torch.Tensor:
    """Bilateral joint coordinates. Knees can bend without pitching both skis."""
    m = torch.zeros(WITH_WRISTS, 29, device=device)
    for leg, arm, s in ((0, 15, 1), (6, 22, -1)):
        m[0, leg], m[0, leg + 3] = -0.60, 0.60
        m[1, leg], m[1, leg + 3] = -0.40 * s, 0.40 * s
        m[2, leg] = -0.34
        m[3, leg] = -0.105 * s
        m[4, leg + 1] = 0.45
        m[5, leg + 1] = 0.23 * s
        m[6, leg + 2] = 0.44
        m[7, leg + 2] = 0.064 * s
        m[11, arm] = 0.77
        m[12, arm] = 0.74 * s
        m[13, arm + 1] = 0.69 * s
        m[14, arm + 1] = 0.55
        m[15, arm + 2] = 0.45 * s
        m[16, arm + 2] = 0.35
        m[17, arm + 3] = 0.58
        m[18, arm + 3] = 0.45 * s
        m[19, arm + 4] = 0.46 * s
        m[20, arm + 4] = 0.36
        m[21, arm + 5] = 0.85
        m[22, arm + 5] = 0.72 * s
        m[23, arm + 6] = 0.85 * s
        m[24, arm + 6] = 0.72
    m[8, 12], m[9, 13], m[10, 14] = 0.70, 0.32, 0.28
    return m


def symmetry(device: str) -> torch.Tensor:
    return torch.tensor(
        [
            1,
            -1,
            1,
            -1,
            -1,
            1,
            -1,
            1,
            -1,
            -1,
            1,
            1,
            -1,
            1,
            -1,
            1,
            -1,
            1,
            -1,
            1,
            -1,
            1,
            -1,
            1,
            -1,
        ],
        device=device,
    )


def frequencies(task: str) -> tuple[float, float]:
    return {
        "downhill": (0.24, 0.0),
        "carving": (0.344, 0.0),
        "slalom": (0.684, 0.0),
        "moguls": (0.623, 0.023),
    }[task]


def shapes(task: str, times: torch.Tensor, tempo: torch.Tensor) -> torch.Tensor:
    """Evaluate the search basis used only while generating demonstrations."""
    if task in ("big-air", "hockey-stop"):
        if task == "big-air":
            center = [
                0.14,
                0.43,
                0.63,
                0.773,
                0.89,
                1.014,
                1.20,
                1.44,
                1.69,
                1.94,
                2.22,
                2.72,
            ]
            width = [
                0.174,
                0.144,
                0.097,
                0.074,
                0.063,
                0.078,
                0.11,
                0.138,
                0.137,
                0.138,
                0.17,
                0.31,
            ]
        else:
            center = [
                0.045,
                0.17,
                0.29,
                0.43,
                0.59,
                0.78,
                1.02,
                1.29,
                1.59,
                1.92,
                2.28,
                2.74,
            ]
            width = [
                0.075,
                0.079,
                0.091,
                0.119,
                0.135,
                0.167,
                0.186,
                0.20,
                0.222,
                0.265,
                0.3,
                0.4,
            ]
        t = times.clamp(max=center[-1]).unsqueeze(-1)
        radial = -0.5 * ((t - t.new_tensor(center)) / t.new_tensor(width)).square()
        return radial.softmax(-1) * (t / 0.10).clamp(0, 1)
    freq, accel = frequencies(task)
    t = times[:, None]
    phase = (
        2
        * math.pi
        * t
        * (
            freq * (1 + tempo[None, :, 0] * 0.16)
            + t * (0.5 * accel + 0.0025 * tempo[None, :, 1])
        )
    )
    angle = phase.unsqueeze(-1) * times.new_tensor([1.0, 2.0, 3.0])
    basis = torch.stack((angle.sin(), angle.cos()), -1).flatten(-2)
    envelope = (1 - torch.exp(-t * 6)).clamp_min(0)
    envelope = envelope.expand_as(phase).unsqueeze(-1)
    return torch.cat((envelope, basis * envelope, envelope * (1 - envelope) * 3), -1)


def bootstrap(name: str, device: str) -> torch.Tensor:
    """Search seeds describe movements in joint space, never recorded motion."""
    w = torch.zeros(KNOTS, DIM, device=device)
    if name in ("downhill", "carving", "slalom", "moguls"):
        w[0, 0] = 0.46
        w[0, 2] = 0.26
        w[0, 10] = 0.35
        w[1, 1] = 0.67
        w[1, 4] = -0.65
        w[1, 9] = 0.6
        w[1, 12] = 0.26
        w[2, 8] = 0.26
        w[0, 5] = 0.08
        if name == "downhill":
            w[0, 0] = 0.85
            w[0, 2] = 0.78
            w[0, 10] = 0.51
            w[1] *= 0.53
        if name == "moguls":
            w[1] *= 0.6
            w[3, 0] = 0.19
        return w
    if name == "hockey-stop":
        w[:5, 0] = w.new_tensor([-0.45, 0.96, 0.72, 0.4, 0.3])
        w[:6, 6] = w.new_tensor([-0.3, 1.2, 1.3, 1.0, 0.74, 0.27])
        w[:6, 8] = w.new_tensor([0.6, -1.2, -1.5, -1.1, -0.8, -0.3])
        w[:, 12] = -w[:, 8] * 0.7
        return w
    if name == "tuck":
        # Inverse kinematics for the left hand at the edge of the ski with
        # the tips crossed. The approach and recovery are optimized on snow.
        grip = w.new_tensor(
            [
                3.306252,
                0.315195,
                -0.126013,
                -1.523977,
                -0.083805,
                0.907984,
                0.040807,
                -12.856946,
                0.297306,
                -0.749178,
                0.462618,
                0.055821,
                0.343108,
                0.913208,
                -0.375453,
                0.094420,
                -0.456720,
                0.269785,
                0.018053,
                -0.068111,
                -0.053305,
            ]
        )
        w[5] = 0.52 * grip
        w[6:9] = grip
        w[9] = 0.51 * grip
    elif name == "spread":
        w[6:9, 5] = 2.75
        w[6:9, 13] = 1.45
    elif name == "shifty":
        w[6:9, 8] = -1.45
        w[6:9, 6] = 0.88
        w[6:9, 13] = 0.7
    elif name in ("frontflip", "backflip"):
        sign = 1 if name == "frontflip" else -1
        w[2:5, 0] = w.new_tensor([0.34, 1.02, -0.65])
        w[2:5, 2] = w.new_tensor([-0.26, 0.2, 0.97]) * sign
        w[2:5, 11] = w.new_tensor([0.6, -0.9, -1.5])
        w[5:9, 0] = 1.65
        w[5:9, 10] = 0.61
        w[5:9, 2] = 0.8
    elif name in ("360", "720"):
        w[2:5, 0] = w.new_tensor([0.35, 0.81, -0.59])
        w[2:5, 8] = w.new_tensor([-0.85, 0.2, 1.44])
        w[2:5, 6] = w.new_tensor([0.62, -0.25, -1.38])
        w[2:5, 12] = w.new_tensor([-1.0, 0.16, 1.25])
        w[1:5, 13] = 0.68
        w[5:9, 0] = 0.7
    return w


class Mapping:
    def __init__(self, body: Body, bounds: torch.Tensor, device: str):
        self.body = body
        self.base = torch.tensor(BASE, device=device)
        self.matrix = directions(device)
        self.symmetry = symmetry(device)
        self.low = bounds[:, 0] + 0.045
        self.high = bounds[:, 1] - 0.045

    def map(self, signal: torch.Tensor) -> torch.Tensor:
        return self.body.joints(
            self.base + signal @ self.matrix[: signal.size(-1)]
        ).clamp(self.low, self.high)
