"""Validate the camera against independently projected pixel centres and snow."""

import math

import mujoco
import numpy as np
import pytest
import torch

from skiing.camera import FX, FY, DepthProjector
from skiing.sim.depth import DepthCamera
from skiing.sim.rig import Rig
from skiing.vision import curvature, image_features


def test_head_rig_and_pelvis_calibration(jump: Rig) -> None:
    jump.reset()
    model, data = jump.model, jump.data
    i = model.camera("robot/depth").id
    torso = data.body("robot/torso_link")
    rotation = torso.xmat.reshape(3, 3)
    assert model.cam_bodyid[i] == model.body("robot/torso_link").id
    assert model.cam_output[i] == int(mujoco.mjtCamOutBit.mjCAMOUT_DEPTH)
    np.testing.assert_array_equal(model.cam_resolution[i], [32, 18])
    np.testing.assert_allclose(
        rotation.T @ (data.cam_xpos[i] - torso.xpos), [0.0576235, 0.01753, 0.42987]
    )
    axes = rotation.T @ data.cam_xmat[i].reshape(3, 3)
    np.testing.assert_allclose(axes[:, 0], [0, -1, 0], atol=1e-10)
    pitch = math.radians(47.6)
    np.testing.assert_allclose(
        -axes[:, 2], [math.cos(pitch), 0, -math.sin(pitch)], atol=1e-8
    )
    focal = model.cam_intrinsic[i, :2]
    fov = 2 * np.rad2deg(np.arctan(model.cam_sensorsize[i] / (2 * focal)))
    np.testing.assert_allclose(fov, [87, 58], atol=1e-5)
    measured = jump.rest
    np.testing.assert_allclose(
        measured,
        data.body("robot/pelvis").xmat.reshape(3, 3).T @ [0, 0, 9.81],
        atol=1e-5,
    )
    before = data.qvel.copy()
    data.qvel[:] = 10
    np.testing.assert_array_equal(jump.rest, measured)
    data.qvel[:] = before


@pytest.mark.parametrize(
    ("fixture", "x"),
    [("carving", 0), ("jump", -11.75), ("jump", -0.82), ("moguls", 3.2)],
)
def test_first_intersection(
    request: pytest.FixtureRequest, fixture: str, x: float
) -> None:
    sim: Rig = request.getfixturevalue(fixture)
    sim.reset()
    q = sim.data.qpos
    q[2] += sim.course.surface(x)[0] - sim.course.surface(q[0])[0]
    q[0] = x
    sim.forward()
    i = sim.model.camera("robot/depth").id
    origin = sim.data.cam_xpos[i]
    # Project a grid through the compiled MuJoCo camera. Bracket each first
    # crossing in 2 cm increments and bisect on the independent numpy surface.
    row, col = np.indices((18, 32))
    fx, fy = sim.model.cam_intrinsic[i, :2]
    screen = np.stack(((col - 15.5) / fx, (8.5 - row) / fy, -np.ones_like(row)), -1)
    rays = screen @ sim.data.cam_xmat[i].reshape(3, 3).T

    def above(z: np.ndarray) -> np.ndarray:
        p = origin + rays * z[..., None]
        return p[..., 2] > sim.course.snow(p[..., 0], p[..., 1])[0]

    clear = above(np.linspace(0, 6, 301)[:, None, None])
    hi = np.argmax(~clear, axis=0) * 0.02
    lo = hi - 0.02
    for _ in range(16):
        mid = (hi + lo) / 2
        visible = above(mid)
        lo, hi = np.where(visible, mid, lo), np.where(visible, hi, mid)
    expected = np.where(clear.all(0) | (hi < 0.28), 0, hi)
    depth = DepthCamera(sim.model, sim.course, occlusion=False).capture(sim.data)
    np.testing.assert_allclose(depth[0].numpy(), expected, rtol=0, atol=0.00015)
    sim.reset()


def test_self_occlusion_and_plane_evidence(carving: Rig) -> None:
    carving.reset()
    bare = DepthCamera(carving.model, carving.course, occlusion=False)
    rig = DepthCamera(carving.model, carving.course)
    z = bare.capture(carving.data)
    occluded = rig.capture(carving.data)
    assert (occluded <= z + 1e-5).all()
    assert (occluded[:, 12:] < z[:, 12:] - 0.01).any()
    assert curvature(z).abs().item() < 1e-6
    assert image_features(z).shape == (1, 96)
    empty = torch.full_like(z, float("nan"))
    torch.testing.assert_close(image_features(empty), torch.zeros((1, 96)))
    assert curvature(empty).item() == 0
    carving.data.qpos[2] += 14
    carving.forward()
    assert not bare.capture(carving.data).any()
    carving.reset()


def test_rectified_depth_projection_preserves_invalid_pixels() -> None:
    # A 3 × 3 block per policy pixel, with deliberately wrong neighbours.
    convert = DepthProjector(96, 54, 3 * FX, 3 * FY, 47.5, 26.5, 0.001)
    raw = np.zeros((54, 96), np.uint16)
    expected = np.arange(576, dtype=np.uint16).reshape(18, 32) + 900
    expected[0, :3] = [0, 279, 6001]
    raw[1::3, 1::3] = expected
    expected[0, :3] = 0
    np.testing.assert_allclose(convert(raw), expected * 0.001, atol=1e-6)
    with pytest.raises(ValueError, match="shape"):
        convert(raw.T)
    with pytest.raises(ValueError, match="positive"):
        DepthProjector(32, 18, FX, FY, 15.5, 8.5, 0)
    offset = DepthProjector(32, 18, FX, FY, 16.5, 8.5, 1)
    np.testing.assert_array_equal(offset(np.ones((18, 32)))[:, -1], 0)


def test_paired_depth_is_noise_matched_and_preserves_nominal_exposure() -> None:
    from skiing.sim.depth import corrupt

    z = torch.full((24, 18, 32), 1.2345)
    level = torch.tensor([0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 2.0, 2.0])[:, None]
    changed = corrupt(z, 1.0, level)
    assert changed.shape == z.shape
    torch.testing.assert_close(changed[:2], z[:2], rtol=0, atol=0)
    torch.testing.assert_close(changed[:8], changed[8:16])
    assert torch.any(changed[2:] != z[2:])
