import math
from dataclasses import replace

import mujoco
import numpy as np
import pytest

from skiing.course import CARVING
from skiing.sim.depth import DepthCamera
from skiing.sim.model import SIDES, visual_meshes
from skiing.sim.rig import Rig
from skiing.sim.snow import EDGE_STIFFNESS
from skiing.skis import LOCK_WIDTH, PLATE_WIDTH, running_edge, ski_layer


def test_showcase_ski_sidecut() -> None:
    vertices, faces = ski_layer(-0.005, 0.013)
    x, inverse = np.unique(vertices[:, 0], return_inverse=True)
    width = np.array([np.ptp(vertices[inverse == i, 1]) for i in range(len(x))])
    np.testing.assert_allclose(width, width[::-1])
    np.testing.assert_allclose(x[-6:], [0.57, 0.61, 0.645, 0.66, 0.702, 0.72])
    np.testing.assert_allclose(
        width[-6:], [0.102, 0.101111111, 0.100333333, 0.100, 0.084, 0.056]
    )
    np.testing.assert_allclose(vertices[vertices[:, 0] == 0.72, 2].min(), 0.040)
    assert width[x == 0].item() == pytest.approx(0.078)
    assert np.all(np.diff(width[(x >= 0) & (x <= 0.57)]) > 0)
    assert max(PLATE_WIDTH, LOCK_WIDTH) < width[x == 0].item()
    # Every edge belongs to two faces with opposite winding.
    edges = np.column_stack((faces.ravel(), np.roll(faces, -1, axis=1).ravel()))
    assert len(np.unique(edges, axis=0)) == len(edges)
    assert set(map(tuple, edges)) == set(map(tuple, edges[:, ::-1]))


def test_compiled_skis_and_export(carving: Rig) -> None:
    model = carving.model
    exported = visual_meshes(model)
    assert model.mesh("robot/head_link").id in model.geom_dataid[exported]
    for side in SIDES:
        ski = model.body(f"robot/{side}_ski").id
        assert ski not in model.geom_bodyid[exported]
        for layer, waist, shoulder in (("base", 0.078, 0.102), ("deck", 0.070, 0.094)):
            geom = model.geom(f"robot/{side}_ski_{layer}")
            assert geom.bodyid[0] == ski
            assert geom.contype[0] == geom.conaffinity[0] == 0
            mesh = geom.dataid[0]
            start = model.mesh_vertadr[mesh]
            vertices = model.mesh_vert[start : start + model.mesh_vertnum[mesh]]
            # MuJoCo recenters and rotates mesh assets at compile time.
            rotation = np.empty(9)
            mujoco.mju_quat2Mat(rotation, geom.quat)
            local = vertices @ rotation.reshape(3, 3).T + geom.pos
            for x, width in ((-0.57, shoulder), (0, waist), (0.57, shoulder)):
                station = np.isclose(local[:, 0], x, atol=1e-7)
                assert np.ptp(local[station, 1]) == pytest.approx(width)


def test_physical_sidecut(carving: Rig) -> None:
    """Both compiled collision shapes must leave empty space beside the waist."""
    carving.reset()
    m, d = carving.model, carving.data
    for side in SIDES:
        ski = d.body(f"robot/{side}_ski")
        axis = ski.xmat.reshape(3, 3)
        hulls = np.flatnonzero((m.geom_bodyid == ski.id) & (m.geom_contype != 0))
        assert len(hulls) > 1
        for x, inside, outside in (
            (0.002, 0.0389, 0.0391),
            (0.18, 0.0401, 0.0403),
            (0.36, 0.0437, 0.0439),
            (0.57, 0.0509, 0.0511),
            (0.645, 0.0501, 0.0503),
        ):
            for sign in (-1, 1):
                for y, expected in ((inside, True), (outside, False)):
                    start = ski.xpos + axis @ [sign * x, y, 0.1]
                    hit = any(
                        mujoco.mj_rayMesh(m, d, i, start, -axis[:, 2]) >= 0
                        for i in hulls
                    )
                    assert hit == expected, (side, x, y, sign)


def test_waist_contact_threshold_and_lever_arm() -> None:
    # Only a short patch around the binding on the downhill edge is loaded.
    sim = Rig("g1", replace(CARVING, finish=2, pieces=((0.0, 0.0, 0.0, -1.0),)))
    d = sim.data
    ski = d.body("robot/left_ski")
    d.qvel[:] = 0
    for angle in (-0.2, 0.2):
        d.qpos[3:7] = [math.cos(angle / 2), math.sin(angle / 2), 0.0, 0.0]
        sim.forward()
        d.qpos[0] -= ski.xpos[0]
        low_y = -math.copysign(0.039, angle)
        z = 0.012 * math.cos(angle) - low_y * math.sin(angle)
        d.qpos[2] += z - ski.xpos[2] + 0.0002
        sim.forward()
        assert sim.loads[0] == 0
        d.qpos[2] -= 0.0004
        sim.forward()
        force, torque = ski.xfrc_applied.reshape(2, 3)
        assert force[2] > 0
        # Integrate the roll moment independently on a uniform 1 µm grid.
        # Wider sections beside the waist shift the pressure centre outwards.
        x = np.linspace(-0.024, 0.024, 48001)
        edge = running_edge()
        width = np.interp(x, edge[:, 0], edge[:, 1])
        arm = -np.sign(angle) * width * math.cos(angle) + 0.012 * math.sin(angle)
        nz = 1 / np.hypot(1, x)
        gap = 0.0002 - 0.5 * x**2 + (width - 0.039) * abs(math.sin(angle))
        depth = np.maximum(gap * nz, 0)
        weight = depth * (1 + 5 * depth) * nz * np.hypot(1, np.gradient(width, x))
        assert torque[0] / force[2] == pytest.approx(
            np.average(arm, weights=weight), abs=2e-7
        )


@pytest.mark.parametrize("sharp", [False, True])
def test_contact_entirely_between_edge_vertices(sharp: bool) -> None:
    # Even the midpoint between these two vertices is dry. The first case
    # needs both quadratic roots, the second a split at the kicker corner.
    pieces = (
        ((-1.0, -0.36, 0.36, 0.0), (0.0, 0.0, -2.1, 0.0))
        if sharp
        else ((0.0, 0.0, 0.0, -10.0),)
    )
    sim = Rig("g1", replace(CARVING, finish=2, pieces=pieces))
    d = sim.data
    d.qpos[3:7] = [1, 0, 0, 0]
    d.qvel[:] = 0
    # Locate the ski before placing it on the crest, without loading the snow.
    mujoco.mj_kinematics(sim.model, d)
    ski = d.body("robot/left_ski")
    crest = 0.077
    sink = 0.0007 if sharp else 0.00006
    d.qpos[0] -= ski.xpos[0] + crest
    d.qpos[2] += 0.012 - sink - ski.xpos[2]
    sim.forward()
    rail = running_edge()
    x = rail[:, 0] - crest
    samples = np.r_[x, 0.5 * (x[1:] + x[:-1])]
    assert sim.course.snow(samples, np.zeros_like(samples))[0].max() < -sink
    # Integrate vertical force directly in a dense strip around the crest.
    axis = np.linspace(-0.005, 0.005, 100001)
    z, slope, _ = sim.course.snow(axis, np.zeros_like(axis))
    nz = 1 / np.hypot(1, slope)
    depth = np.maximum(z + sink, 0.0) * nz
    i = np.searchsorted(x, 0.0)
    ratio = np.linalg.norm(rail[i] - rail[i - 1]) / (x[i] - x[i - 1])
    expected = (
        2 * ratio * EDGE_STIFFNESS * np.trapezoid(depth * (1 + 5 * depth) * nz, axis)
    )
    assert expected > 0
    assert ski.xfrc_applied[2] == pytest.approx(expected, rel=0.0003)
    if not sharp:
        assert -ski.xfrc_applied[4] / ski.xfrc_applied[2] == pytest.approx(
            crest, abs=1e-6
        )
    d.qpos[2] += 2 * sink
    sim.forward()
    np.testing.assert_array_equal(ski.xfrc_applied, 0)


def test_distributed_load_at_nominal_sink(carving: Rig) -> None:
    carving.reset()
    d = carving.data
    d.qvel[:] = 0
    carving.forward()
    np.testing.assert_allclose(carving.loads, 171.72, atol=0.01)
    d.qvel[:3] = -d.body("robot/left_ski").xmat.reshape(3, 3)[:, 2]
    carving.forward()
    np.testing.assert_allclose(carving.loads, 171.72 + 530.0, atol=0.5)
    # A separating ski must never be pulled back into the snow.
    d.qvel[:3] *= -1
    carving.forward()
    np.testing.assert_array_equal(carving.loads, 0)
    carving.reset()


def test_static_edge_grip_yields_and_releases(carving: Rig) -> None:
    carving.reset()
    d = carving.data
    ski = d.body("robot/left_ski")
    d.qvel[:] = 0
    carving.forward()
    d.qpos[1] += 0.001
    carving.forward()
    restoring = ski.xfrc_applied[1]
    assert -0.12 * carving.loads[0] < restoring < -0.04 * carving.loads[0]
    for _ in range(3):
        carving.forward()
    assert ski.xfrc_applied[1] == pytest.approx(restoring, abs=0.001)

    # Further sliding yields the snow at the transverse friction limit.
    for offset in (0.02, 0.10):
        d.qpos[1] += offset
        carving.forward()
        assert ski.xfrc_applied[1] == pytest.approx(-0.48 * carving.loads[0], rel=0.001)
    d.qpos[2] += 0.20
    carving.forward()
    np.testing.assert_array_equal(ski.xfrc_applied, 0)
    d.qpos[2] -= 0.20
    carving.forward()
    assert ski.xfrc_applied[1] == pytest.approx(0, abs=0.001)
    carving.reset()


def test_stopped_skis_can_slide_downhill(carving: Rig) -> None:
    carving.reset()
    d = carving.data
    d.qvel[:] = 0
    carving.forward()
    x = d.qpos[0]
    for _ in range(15):
        carving.move(carving.pose)
    assert d.qpos[0] > x + 0.01
    assert d.qvel[0] > 0.05
    carving.reset()


def test_depth_hits_raised_ski_mesh(carving: Rig) -> None:
    carving.reset()
    m, d = carving.model, carving.data
    d.qpos[2] += 0.18
    carving.forward()
    camera = DepthCamera(m, carving.course)
    clear = DepthCamera(m, carving.course, occlusion=False).capture(d)[0].numpy()
    depth = camera.capture(d)[0].numpy()
    i = m.camera("robot/depth").id
    origin = d.cam_xpos[i]
    rays = camera.rays.numpy().astype(float) @ d.xmat[camera.torso].reshape(3, 3).T
    ids = [m.geom(f"robot/{side}_ski_base").id for side in SIDES]
    blockers = np.flatnonzero(
        (m.geom_contype != 0) & np.isin(m.geom_bodyid, camera.ids.numpy())
    )
    hits = set()
    for ray, snow, observed in zip(rays, clear.flat, depth.flat, strict=True):
        z, ski = min(
            (
                (z, geom)
                for geom in ids
                if (z := mujoco.mj_rayMesh(m, d, geom, origin, ray.copy())) > 0
            ),
            default=(np.inf, -1),
        )
        if not 0.28 < z < snow:
            continue
        if any(
            0
            < mujoco.mju_rayGeom(
                d.geom_xpos[g],
                d.geom_xmat[g],
                m.geom_size[g],
                origin,
                ray.copy(),
                m.geom_type[g],
            )
            < z
            for g in blockers
        ):
            continue
        assert observed == pytest.approx(z, abs=1e-4)
        hits.add(ski)
    assert hits == set(ids)
    carving.reset()
