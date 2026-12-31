"""Exercise the bundled policies in native MuJoCo, without requesting a trick."""

from dataclasses import replace
from functools import lru_cache

import mujoco
import numpy as np
import pytest

from skiing.cli import ROBOTS
from skiing.control import BRAKE, CONTROL_DT, SETTLED_TRAVEL, TRICKS
from skiing.course import course_for
from skiing.episode import rollout
from skiing.metrics import flight
from skiing.policy import MODELS, DepthPolicy
from skiing.render import CAMERAS, Camera, playback_ticks
from skiing.sim.model import DECIMATION, DT
from skiing.sim.rig import Rig
from skiing.verify import replay


@lru_cache(maxsize=len(ROBOTS))
def _jump_seeds(robot: str) -> dict[str, int]:
    """Sample the actual approach without looking at outcomes after takeoff."""
    driver = DepthPolicy(MODELS / f"{robot}.pt")
    run = rollout(Rig(robot, course_for(robot, "big-air")), driver)
    end = int(run.scores["decision_tick"]) + 1
    assert end > 0 and not run.packets["request"].any()
    approach = run.packets.copy()
    for key in ("q", "dq", "gyro", "accel"):
        approach[key] = approach[key][:end]
    seeds = {}
    for seed in range(512):
        approach["choice_seed"] = np.asarray(seed)
        replay(driver, approach)
        seeds.setdefault(driver.choice, seed)
        if set(seeds) == set(TRICKS):
            return seeds
    pytest.fail(f"{robot} never chose {sorted(set(TRICKS) - seeds.keys())}")


@pytest.mark.parametrize("robot", ROBOTS)
def test_autonomous_jump(robot: str, subtests: pytest.Subtests) -> None:
    rig = Rig(robot, course_for(robot, "big-air", complete=True))
    actor = DepthPolicy(MODELS / f"{robot}.pt")
    glides = []
    for move, seed in _jump_seeds(robot).items():
        with subtests.test(move=move, seed=seed):
            run = rollout(rig, actor, seed=seed, choice_seed=seed)
            assert not run.packets["request"].any()
            assert run.scores["intent"] == "automatic"
            assert run.track.mode == move and run.scores["passed"]
            assert float(run.scores["ride_out_s"]) >= 0.7
            assert (
                run.scores["landed"] and run.scores["carved"] and run.scores["stopped"]
            )
            assert int(run.scores["runout_turns"]) >= 2
            assert (
                float(run.scores["brake_speed_m_s"])
                < float(run.scores["carve_speed_m_s"]) - 2
            )
            assert run.packets["brake_tick"] == -1
            assert actor.policy.ctrl.mode.item() == BRAKE
            assert (
                0
                < int(run.scores["recovery_tick"])
                < run.track.carve_tick
                < run.track.brake_tick
            )
            assert np.min(run.track.bindings[run.track.brake_tick :, :, 0]) >= 43.5
            onset = float(run.scores["touchdown_to_carve_s"])
            assert 0.5 <= onset <= 1.5
            # A shallow opening arc can steer well before the first steep edge.
            # Check the change in the path of both bindings by 1.8 s after contact.
            start = run.track.carve_tick
            end = start + round((1.8 - onset) / CONTROL_DT) + 1
            velocity = run.track.velocity[start:end, :, :2].mean(1)
            heading = np.unwrap(np.arctan2(velocity[:, 1], velocity[:, 0]))
            assert np.ptp(np.convolve(heading, np.ones(5) / 5, "valid")) > np.deg2rad(5)
            glides.append(float(run.scores["glide_before_brake_s"]))
            assert 0 < glides[-1] <= 2.5
            assert float(run.scores["settled_travel_mm"]) < 1000 * SETTLED_TRAVEL
    assert len(glides) == len(TRICKS) and np.median(glides) < 2


@pytest.mark.parametrize("course", ["big-air", "halfpipe", "carving"])
def test_highlights_keep_original_sample_indices(course: str) -> None:
    rig = Rig("g1", course_for("g1", course, complete=True))
    episode = rollout(rig, DepthPolicy(), choice_seed=8)
    assert episode.scores["passed"]
    track = episode.track
    full = np.arange(len(track.time))
    np.testing.assert_array_equal(playback_ticks(episode), full)
    highlights = playback_ticks(episode, highlights=True)
    if course == "carving":
        np.testing.assert_array_equal(highlights, full)
        return

    np.testing.assert_array_equal(highlights, full[: len(highlights)])
    assert 0 < track.carve_tick < track.brake_tick < highlights[-1] < full[-1]
    hold = round(1 / CONTROL_DT)
    last_second = track.bindings[highlights[-hold:], :, :2]
    assert len(last_second) == hold
    before_hold = track.bindings[highlights[-hold - 1], :, :2]
    assert (
        np.linalg.norm(before_hold - track.bindings[-1, :, :2], axis=1).max()
        > SETTLED_TRAVEL
    )
    assert (
        np.linalg.norm(last_second - track.bindings[-1, :, :2], axis=2).max()
        <= SETTLED_TRAVEL
    )
    failed = replace(episode, scores={**episode.scores, "passed": False})
    np.testing.assert_array_equal(playback_ticks(failed, highlights=True), full)


def test_pole_plants_at_shared_camera_scale() -> None:
    distances = []
    for robot in ROBOTS:
        rig = Rig(robot, course_for(robot, "slalom"))
        run = rollout(rig, DepthPolicy(MODELS / f"{robot}.pt"))
        assert run.scores["passed"]
        assert run.scores["pole_plants"] == run.scores["edge_changes"]
        assert int(run.scores["pole_plants"]) >= 10
        cam = mujoco.MjvCamera()
        row = []
        for name in CAMERAS:
            camera = Camera(rig, run.track, name)
            for i in (0, len(run.track.time) - 1):
                camera.aim(cam, i)
                row.append(cam.distance)
        distances.append(row)
    np.testing.assert_allclose(distances[0], distances[1])
    np.testing.assert_allclose(distances[0], distances[2])


@pytest.mark.parametrize("robot", ROBOTS)
def test_mogul_line_and_pole_timing(robot: str) -> None:
    rig = Rig(robot, course_for(robot, "moguls"))
    actor = DepthPolicy(MODELS / f"{robot}.pt")
    run = rollout(rig, actor, right=True)
    assert run.scores["passed"]
    assert run.scores["line_changes"] == 7
    assert float(run.scores["min_crest_offset_m"]) > 0.7
    assert float(run.scores["mean_row_shift_m"]) > 0.25
    assert run.scores["pole_plants"] == run.scores["edge_changes"]
    assert int(run.scores["pole_plants"]) >= 8
    assert min(int(run.scores[key]) for key in ("left_plants", "right_plants")) >= 4


def test_autonomous_cross_tuck(jump: Rig) -> None:
    seed = _jump_seeds("g1")["tuck"]
    run = rollout(jump, DepthPolicy(), seed=seed, choice_seed=seed)
    assert run.scores["passed"] and run.track.mode == "tuck"
    assert not run.packets["request"].any()
    interval = flight(run.track)
    assert interval is not None
    start, end = interval
    model = jump.model
    data = mujoco.MjData(model)
    palm = model.geom("robot/left_hand_collision").id
    rails = [
        i
        for i in range(model.ngeom)
        if model.geom(i).name.startswith("robot/left_rail")
    ]
    # Sample the complete flight at 500 Hz. Check the reach against the
    # contact geometry, independently of the camera angle used in the film.
    distances, angles = [], []
    for pose in run.poses[start * DECIMATION : end * DECIMATION]:
        data.qpos[:] = pose
        mujoco.mj_forward(model, data)
        distances.append(
            min(
                mujoco.mj_geomDistance(model, data, palm, rail, 1.0, None)
                for rail in rails
            )
        )
        left, right = data.xmat[jump.skis, ::3]
        angles.append(np.degrees(np.arccos(np.clip(left @ right, -1.0, 1.0))))
    assert 0 < min(distances) < 0.010
    assert angles[np.argmin(distances)] > 80
    assert max(angles) > 85
    assert np.count_nonzero(np.asarray(distances) < 0.025) * DT >= 0.2
    assert run.scores["palm_gap_mm"] == pytest.approx(min(distances) * 1000)
    assert run.scores["ski_cross_deg"] == pytest.approx(max(angles))
