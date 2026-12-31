"""The actual compiled models, sensors, surfaces and servos."""

import mujoco
import numpy as np
import pytest

from skiing.cli import ROBOTS
from skiing.course import BIG_AIR, COURSES, course_for, runout
from skiing.sim.depth import DepthCamera
from skiing.sim.model import visual_meshes
from skiing.sim.rig import Rig


@pytest.mark.parametrize(
    ("robot", "parent", "joints"),
    [
        ("g1", "torso_link", 29),
        ("t2", "head_pitch_link", 31),
        ("h2", "head_yaw_link", 29),
    ],
)
def test_mount_and_positional_servos(robot: str, parent: str, joints: int) -> None:
    rig = Rig(robot, course_for(robot, "carving"))
    m = rig.model
    lens = m.camera("robot/depth").id
    assert m.cam_bodyid[lens] == m.body("robot/" + parent).id
    assert m.nu == len(set(rig.q)) == joints - 4
    assert len(rig.pose) == joints
    assert m.opt.timestep == pytest.approx(0.002)
    assert m.nsensordata == 6
    assert set(m.sensor_type.tolist()) == {
        int(mujoco.mjtSensor.mjSENS_GYRO),
        int(mujoco.mjtSensor.mjSENS_ACCELEROMETER),
    }
    assert np.all(m.actuator_forcelimited) and np.all(rig.effort > 0)
    assert np.all(rig.rates > 0)
    assert np.linalg.norm(rig.rest) == pytest.approx(9.81, abs=1e-4)
    assert m.neq == m.ntendon == 0
    z = DepthCamera(m, rig.course).capture(rig.data)
    assert z.shape == (1, 18, 32) and (z[:, :12] > 0).float().mean() > 0.65
    assert all("_ankle_" not in m.joint(i).name for i in range(m.njnt))
    assert all("_ankle_" not in m.actuator(i).name for i in range(m.nu))
    if robot == "t2":
        np.testing.assert_allclose(rig.effort[:4], 135.0)
        assert (rig.knee < rig.rates[rig.v - 6]).all()
        rig.data.qvel[rig.v[0]] = rig.rates[rig.v[0] - 6]
        rig.forward()
        assert abs(rig.data.actuator_force[0]) < 1e-6


@pytest.mark.parametrize("robot", ROBOTS)
def test_rigid_boot_alignment(robot: str) -> None:
    from skiing.sim.ankle import ANKLES

    rig = Rig(robot, course_for(robot, "slalom"))
    m, d = rig.model, rig.data
    reference = rig.pose.copy()
    axis = "roll" if robot == "h2" else "pitch"
    q, _ = rig.encoders()
    for step in range(20):
        target = reference.copy()
        target[ANKLES] += 0.4 * np.cos(0.4 * step)
        target[[3, 9]] += [0.17, -0.12]
        rig.move(target)
        q, dq = rig.encoders()
        np.testing.assert_array_equal(q[ANKLES], reference[ANKLES])
        np.testing.assert_array_equal(dq[ANKLES], 0)
        for side, ski in zip(("left", "right"), rig.skis, strict=True):
            pivot = m.body(f"robot/{side}_ankle_{axis}_link").id
            shin = m.body_weldid[ski]
            assert shin == m.body_weldid[pivot]
            assert "knee" in m.body(shin).name
            line = d.xmat[ski].reshape(3, 3).T @ (d.xpos[shin] - d.xpos[pivot])
            angle = np.degrees(np.arctan2(line[2], line[0]))
            assert angle == pytest.approx(75.0, abs=0.001)
    assert np.max(abs(q[[3, 9]] - reference[[3, 9]])) > 0.05


@pytest.mark.parametrize("robot", ROBOTS)
def test_boot_heading_matches_both_mjcf_skis(robot: str) -> None:
    import torch

    from skiing.body import Body
    from skiing.runout import ski_heading

    rig = Rig(robot, course_for(robot, "carving"))
    body = Body(robot, "cpu")
    pelvis = rig.model.body(
        "robot/waist_yaw_link" if robot == "t2" else "robot/pelvis"
    ).id
    rng = np.random.default_rng(321)
    for _ in range(12):
        rig.data.qpos[3:7] = rng.normal(size=4)
        rig.data.qpos[3:7] /= np.linalg.norm(rig.data.qpos[3:7])
        rig.data.qpos[rig.q] = rig.pose[rig.active] + rng.normal(0, 0.2, rig.q.size)
        rig.forward()
        q, _ = rig.encoders()
        pose = body.anatomical(torch.tensor(q[None], dtype=torch.float32))
        rotation = torch.tensor(rig.data.xquat[pelvis][None], dtype=torch.float32)
        estimate = ski_heading(pose, rotation, body.hip_pitch).item()
        fwd = rig.data.xmat[rig.skis, ::3].mean(0)
        assert estimate == pytest.approx(np.arctan2(fwd[1], fwd[0]), abs=3e-5)


@pytest.mark.parametrize("robot", ROBOTS)
def test_reset_matches_prior_readings(robot: str) -> None:
    rig = Rig(robot, course_for(robot, "moguls"))
    imu = rig.data.sensordata.copy()
    load = rig.loads.copy()
    rig.snow.material.fill_(0.25)
    rig.move(rig.pose)
    rig.reset()
    np.testing.assert_array_equal(rig.initial, rig.data.qpos)
    np.testing.assert_allclose(imu, rig.data.sensordata, atol=1e-9)
    np.testing.assert_allclose(load, rig.loads)
    np.testing.assert_allclose(rig.snow.material.numpy()[0], rig.material)


@pytest.mark.parametrize("task", list(COURSES))
def test_terrain_gradient_matches_surface(task: str) -> None:
    course = COURSES[task]
    random = np.random.default_rng(4294)
    x = random.uniform(course.start, course.finish, 130)
    y = random.uniform(-3.0, 3.0, len(x))
    z, gx, gy = course.snow(x, y)
    eps = 1e-5
    dx = (course.snow(x + eps, y)[0] - course.snow(x - eps, y)[0]) / (2 * eps)
    dy = (course.snow(x, y + eps)[0] - course.snow(x, y - eps)[0]) / (2 * eps)
    assert np.isfinite(z).all()
    np.testing.assert_allclose(gx, dx, atol=2e-8)
    np.testing.assert_allclose(gy, dy, atol=2e-8)


@pytest.mark.parametrize("robot", ROBOTS)
def test_optical_rays_clear_head_mesh(robot: str) -> None:
    from skiing.sim.optics import pinhole

    rig = Rig(robot, course_for(robot, "big-air"))
    m, d = rig.model, rig.data
    cam = m.camera("robot/depth").id
    origin = d.cam_xpos[cam]
    axes = d.xmat[m.cam_bodyid[cam]].reshape(3, 3)
    rays = pinhole(m, cam).reshape(-1, 3) @ axes.T
    heads = [
        i
        for i in range(m.ngeom)
        if m.geom_type[i] == mujoco.mjtGeom.mjGEOM_MESH
        and "head" in m.mesh(m.geom_dataid[i]).name
    ]
    assert heads
    for i in heads:
        assert all(mujoco.mj_rayMesh(m, d, i, origin, ray.copy()) < 0 for ray in rays)


@pytest.mark.parametrize("robot", ROBOTS)
def test_playback_scenery_preserves_dynamics_and_camera(robot: str) -> None:
    standard, scenic = (
        Rig(robot, course_for(robot, "big-air", complete=True), scenic=flag)
        for flag in (False, True)
    )
    assert scenic.model.nmesh > standard.model.nmesh
    for i in range(5):
        target = standard.pose + i * 0.02
        for rig in (standard, scenic):
            rig.move(target)
    np.testing.assert_array_equal(standard.data.qpos, scenic.data.qpos)
    a, b = (
        DepthCamera(rig.model, rig.course).capture(rig.data).clone()
        for rig in (standard, scenic)
    )
    np.testing.assert_array_equal(a.numpy(), b.numpy())


def test_flat_runout_preserves_the_jump_and_has_no_uphill_braking() -> None:
    hill = runout(BIG_AIR)
    assert hill.linked and not BIG_AIR.linked
    x = np.linspace(BIG_AIR.start, BIG_AIR.finish, 128)
    y = np.zeros_like(x)
    np.testing.assert_array_equal(hill.snow(x, y), BIG_AIR.snow(x, y))
    for join, z, grade, _ in hill.pieces[-2:]:
        np.testing.assert_allclose(hill.profile(join - 1e-7), (z, grade), atol=1e-7)
    x = np.linspace(BIG_AIR.finish, hill.finish, 1024)
    z, gx, gy = hill.snow(x, np.linspace(-40, 40, len(x)))
    assert np.all(gx <= 0) and np.all(gy == 0)
    assert np.ptp(z[x >= 43.5]) == 0 and np.all(gx[x >= 43.5] == 0)
    with pytest.raises(ValueError, match="unmodified"):
        runout(hill)


def test_h2_shell_and_exposed_joints() -> None:
    model = Rig("h2", course_for("h2", "carving"), scenic=True).model
    colors = {
        model.mesh(model.geom_dataid[i]).name.removeprefix("robot/"): model.geom_rgba[
            i, :3
        ]
        for i in visual_meshes(model)
    }
    for name in (
        "head_yaw_link",
        "torso_link",
        "left_elbow_link",
        "right_hip_yaw_link",
    ):
        assert colors[name].min() > 0.8
    for name in ("waist_roll_link", "left_hip_roll_link", "right_wrist_pitch_link"):
        assert colors[name].max() < 0.25
