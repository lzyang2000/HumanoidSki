"""Rectified depth geometry shared by the assembled MJCF and the Warp sensor."""

import math

import mujoco
import numpy as np

from skiing.camera import FX, FY, HEIGHT, WIDTH

# Unitree g1_29dof.urdf, d435_joint. mjlab places both the head mesh and
# upper IMU 10 mm higher relative to torso_link than this particular URDF.
OFFSET = (0.0576235, 0.01753, 0.41987 + 0.010)
PITCH = 0.8307767239493009


def add_depth_camera(spec: mujoco.MjSpec) -> None:
    # A MuJoCo camera looks along -Z with +Y up. Torso +X is forward, +Y left.
    spec.body("torso_link").add_camera(
        name="depth",
        pos=OFFSET,
        xyaxes=(0, -1, 0, math.sin(PITCH), 0, math.cos(PITCH)),
        resolution=(WIDTH, HEIGHT),
        sensor_size=(WIDTH, HEIGHT),
        focal_pixel=(FX, FY),
        output=mujoco.mjtCamOutBit.mjCAMOUT_DEPTH,
    )


def pinhole(model: mujoco.MjModel, camera_id: int) -> np.ndarray:
    """Body-frame ray per pixel in metres per metre of optical Z."""
    # The compiled model stores intrinsics in float32. Keep the original
    # precision until the final cast to reproduce training rays bit for bit.
    if not np.array_equal(
        model.cam_resolution[camera_id], (WIDTH, HEIGHT)
    ) or not np.allclose(
        model.cam_intrinsic[camera_id], (FX, FY, 0, 0), atol=1e-6, rtol=1e-7
    ):
        raise ValueError("Expected the rectified 32 × 18 training intrinsics")
    axes = np.empty(9)
    mujoco.mju_quat2Mat(axes, model.cam_quat[camera_id])
    row, col = np.indices((HEIGHT, WIDTH))
    x = (col + 0.5 - WIDTH / 2) / FX
    y = (HEIGHT / 2 - row - 0.5) / FY
    rays = np.stack((x, y, -np.ones_like(x)), axis=-1) @ axes.reshape(3, 3).T
    return rays.astype(np.float32)
