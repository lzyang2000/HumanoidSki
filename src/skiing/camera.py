"""Rectified optical-Z depth preprocessing for sensor logs, without a simulator."""

import math

import numpy as np

WIDTH, HEIGHT = 32, 18
HFOV, VFOV = 87.0, 58.0
FX = WIDTH / (2 * math.tan(math.radians(HFOV / 2)))
FY = HEIGHT / (2 * math.tan(math.radians(VFOV / 2)))
NEAR, FAR = 0.28, 6.0


class DepthProjector:
    """Select nearest pixel centres along the trained rays from rectified depth.

    Camera intrinsics use zero-based RealSense pixel-centre coordinates and
    units in pixels. Use the *depth* intrinsics, before alignment to color.
    """

    def __init__(
        self,
        width: int,
        height: int,
        fx: float,
        fy: float,
        cx: float,
        cy: float,
        metres_per_unit: float,
    ):
        if (
            width <= 0
            or height <= 0
            or not np.isfinite((fx, fy, cx, cy, metres_per_unit)).all()
        ):
            raise ValueError("Expected a finite rectangular camera calibration")
        if min(fx, fy, metres_per_unit) <= 0:
            raise ValueError("Focal lengths and depth scale must be positive")
        self.shape = height, width
        self.scale = metres_per_unit
        u = (np.arange(WIDTH) + 0.5 - WIDTH / 2) * fx / FX + cx
        v = (np.arange(HEIGHT) + 0.5 - HEIGHT / 2) * fy / FY + cy
        x, y = np.rint(u).astype(int), np.rint(v).astype(int)
        self.coverage = ((x >= 0) & (x < width))[None] & ((y >= 0) & (y < height))[
            :, None
        ]
        self.rows, self.cols = (
            y.clip(0, height - 1)[:, None],
            x.clip(0, width - 1)[None],
        )

    def __call__(self, raw: np.ndarray) -> np.ndarray:
        """Return 18 × 32 metres. Retain holes and exclude out-of-view pixels."""
        if raw.shape != self.shape:
            raise ValueError(f"Expected rectified depth with shape {self.shape}")
        z = raw[self.rows, self.cols].astype(np.float32) * self.scale
        return np.where(self.coverage & (z >= NEAR) & (z <= FAR), z, 0.0).astype(
            np.float32
        )
