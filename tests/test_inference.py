"""Test the public policy interface with recorded hardware-like packets."""

import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from skiing.body import Body, motor_names
from skiing.cli import PLAY_COURSES, ROBOTS, plan
from skiing.control import BASE
from skiing.episode import rollout
from skiing.policy import DepthPolicy
from skiing.sim.rig import Rig


def test_sampled_plan_is_reproducible_and_varied() -> None:
    choices = [plan(i) for i in range(120)]
    assert choices == [plan(i) for i in range(120)]
    assert set(c.robot for c in choices) == set(ROBOTS)
    assert set(c.course for c in choices) == set(PLAY_COURSES)
    assert "hockey-stop" not in PLAY_COURSES
    assert plan(7, course="hockey-stop").course == "hockey-stop"
    assert set(c.right for c in choices) == {False, True}
    fixed = plan(7, "h2", "moguls", "left")
    assert fixed.robot == "h2" and fixed.course == "moguls" and not fixed.right


def test_verification_covers_both_sides_and_all_requests() -> None:
    from skiing.control import TRICKS
    from skiing.course import COURSES
    from skiing.verify import cases

    standard = [case for name in COURSES for case in cases(name, None)]
    assert len(standard) == 38
    assert {seed for _, _, seed in cases("halfpipe", None)} == {None, 0, 2, 3, 9}
    for name in COURSES:
        trials = list(cases(name, 0))
        assert len(set(trials)) == len(trials) == (100 if name == "big-air" else 20)
        for side in (False, True):
            runs = [(move, seed) for right, move, seed in trials if right == side]
            assert [seed for move, seed in runs if move is None] == list(range(10))
            if name == "big-air":
                for trick in TRICKS:
                    assert [seed for move, seed in runs if move == trick] == list(
                        range(5)
                    )


@pytest.mark.parametrize("robot", ROBOTS)
def test_bilateral_calibration_round_trip(robot: str) -> None:
    body = Body(robot, "cpu")
    generator = torch.Generator().manual_seed(42)
    q = torch.tensor(BASE) + 0.15 * torch.randn((128, len(BASE)), generator=generator)
    encoders = body.joints(q)
    names = motor_names(robot)
    assert encoders.size(1) == len(set(names)) == (31 if robot == "t2" else 29)
    torch.testing.assert_close(body.anatomical(encoders), q, atol=1e-6, rtol=1e-6)
    if robot == "t2":
        assert encoders[:, -2:].count_nonzero() == 0
        assert (encoders[:, 16] < 0).all() and (encoders[:, 23] > 0).all()
    with pytest.raises(ValueError, match="robot"):
        motor_names("other")


def test_offline_replay_is_identical_on_timestamped_arrival(
    jump: Rig, tmp_path: Path
) -> None:
    driver = DepthPolicy()
    result = rollout(jump, driver, trick="720")
    assert result.scores["passed"]
    assert 0 < float(result.scores["physics_peak_effort_pct"]) <= 100.001
    assert float(result.scores["peak_boot_force_n"]) > jump.weight / 2
    assert (
        float(result.scores["peak_boot_moment_nm"])
        >= float(result.scores["peak_boot_pitch_nm"])
        > 0
    )
    assert result.scores["intent"] == "720"
    assert result.scores["physics_steps"] == 10 * (len(result.track.time) - 1)
    assert float(result.scores["air_rotation_deg"]) > 650
    path = tmp_path / "packets.npz"
    result.save(path)
    offline = driver  # Reuse the same policy across the simulation and packet replay.
    with np.load(path, allow_pickle=False) as data:
        offline.reset(
            data["stationary"], bool(data["right"]), data["request"], on_arrival=True
        )
        assert set(data.files) == {
            "q",
            "dq",
            "gyro",
            "accel",
            "target",
            "depth",
            "stationary",
            "right",
            "request",
            "choice_seed",
            "brake_tick",
        }
        for i, target in enumerate(data["target"]):
            capture = i - 1 if i % 2 else None
            measured = offline.step(
                data["q"][i],
                data["dq"][i],
                data["gyro"][i],
                data["accel"][i],
                data["depth"][i // 2] if capture is not None else None,
                capture_tick=capture,
            )
            np.testing.assert_array_equal(measured, target)
        assert offline.choice == "720"


def test_dark_ramp_never_starts_a_trick(jump: Rig) -> None:
    recording = rollout(jump, DepthPolicy(), choice_seed=8).packets
    offline = DepthPolicy()
    offline.reset(recording["stationary"], request=recording["request"], choice_seed=8)
    for i in range(len(recording["q"])):
        offline.step(*(recording[key][i] for key in ("q", "dq", "gyro", "accel")))
    assert offline.choice == "glide"


def test_invalid_packet_and_calibration(jump: Rig) -> None:
    driver = DepthPolicy()
    reading = (np.asarray(BASE), np.zeros(29), np.zeros(3), jump.rest)
    with pytest.raises(RuntimeError, match="Reset"):
        driver.step(*reading)
    with pytest.raises(ValueError, match="stationary"):
        driver.reset(np.zeros(3))
    for request in (np.zeros(7), np.ones(8), np.full(8, np.nan)):
        with pytest.raises(ValueError, match="one-hot"):
            driver.reset(jump.rest, request=request)
    driver.reset(jump.rest)
    with pytest.raises(ValueError, match="18 x 32"):
        driver.step(*reading, depth=np.ones((32, 18)))
    with pytest.raises(ValueError, match="encoder"):
        driver.step(np.ones(28), *reading[1:])
    driver.reset(jump.rest, on_arrival=True)
    with pytest.raises(ValueError, match="timestamp"):
        driver.step(*reading, depth=np.ones((18, 32)), capture_tick=0)
    with pytest.raises(ValueError, match="seed"):
        driver.reset(jump.rest, choice_seed=-1)


@pytest.mark.parametrize("offset", [-2.4, 2.4])
def test_fixed_speed_offset_changes_commitment_time(jump: Rig, offset: float) -> None:
    from skiing.verify import replay

    driver = DepthPolicy()
    run = rollout(jump, driver, choice_seed=8, offset=offset)
    tick = int(run.scores["decision_tick"])
    assert run.scores["intent"] == "automatic" and run.scores["selected"]
    assert run.scores["within_limits"]
    assert -12 < run.track.qpos[tick, 0] < -11
    assert tick % 2 == 1 and (tick - 27) * offset < 0
    np.testing.assert_array_equal(replay(driver, run.packets), run.packets["target"])


@pytest.mark.parametrize("offset", [-2.4, 0.0, 2.4])
def test_decision_tracks_the_kicker_and_depth_arrival(jump: Rig, offset: float) -> None:
    from skiing.metrics import SPINS, flight
    from skiing.render import depth_panel, jump_orbit

    # Vary the length of the approach at equal initial mechanical energy.
    course = jump.course
    dz = course.surface(course.start + offset)[0] - course.surface(course.start)[0]
    speed = math.sqrt(course.speed**2 - 2 * 9.81 * dz)
    result = rollout(jump, DepthPolicy(), choice_seed=8, offset=offset, speed=speed)
    tick = int(result.scores["decision_tick"])
    assert tick > 0
    assert not result.packets["request"].any()
    assert result.scores["intent"] == "automatic"
    assert result.scores["choice_seed"] == 8
    assert result.scores["passed"]
    assert -12 < result.track.qpos[tick, 0] < -11
    assert (tick - 27) * offset < 0 if offset else tick == 27
    # The drone follows the measured flight even if the approach changes.
    interval = flight(result.track)
    assert interval is not None
    orbit = jump_orbit(result.track)
    assert orbit.shape == (len(result.track.time), 3)
    assert abs(np.diff(orbit[:, 0])).max() < 3.0
    elevation = orbit[sum(interval) // 2, 1]
    if result.track.mode in SPINS:
        assert elevation < -20
    elif result.track.mode == "backflip":
        assert elevation > 0
    first = depth_panel(result, 1, 720)
    assert not np.array_equal(depth_panel(result, 0, 720), first)
    np.testing.assert_array_equal(first, depth_panel(result, 2, 720))
    assert not np.array_equal(first, depth_panel(result, 3, 720))
    # Hold the image fixed and check that the label changes at commitment.
    images = result.packets["depth"]
    images[tick // 2] = images[tick // 2 - 1]
    before = depth_panel(result, tick - 1, 720)
    after = depth_panel(result, tick, 720)
    assert not np.array_equal(before, after)
    np.testing.assert_array_equal(before[30:], after[30:])


@pytest.mark.parametrize("robot", ROBOTS)
@pytest.mark.parametrize("right", [False, True])
def test_hockey_stop_and_replay(robot: str, right: bool) -> None:
    from skiing.control import STOP_TICK
    from skiing.course import course_for
    from skiing.policy import MODELS
    from skiing.verify import replay

    rig = Rig(robot, course_for(robot, "hockey-stop"))
    driver = DepthPolicy(MODELS / f"{robot}.pt")
    result = rollout(rig, driver, right=right)
    assert result.scores["passed"]
    assert (
        result.scores["decision_tick"] == int(result.packets["brake_tick"]) == STOP_TICK
    )
    before = result.packets["target"][:STOP_TICK]
    np.testing.assert_allclose(
        before, np.broadcast_to(rig.pose, before.shape), atol=2e-6
    )
    assert float(result.scores["stop_speed_m_s"]) < 0.35
    assert float(result.scores["hold_duration_s"]) == pytest.approx(2.0)
    assert float(result.scores["settled_travel_mm"]) < 2.5
    assert float(result.scores["cross_slope_error_deg"]) < 15.0
    np.testing.assert_array_equal(
        replay(driver, result.packets), result.packets["target"]
    )
    fixed = [4, 5, 10, 11]
    for field in ("q", "target"):
        actual = result.packets[field][:, fixed]
        np.testing.assert_allclose(
            actual, np.broadcast_to(rig.pose[fixed], actual.shape), atol=1e-6
        )
    assert not result.packets["dq"][:, fixed].any()


@pytest.mark.parametrize("robot", ROBOTS)
def test_stop_stays_put_after_settling(robot: str) -> None:
    from skiing.control import SETTLED_TRAVEL
    from skiing.course import course_for
    from skiing.policy import MODELS

    course = course_for(robot, "hockey-stop")
    rig = Rig(robot, replace(course, duration=20.0))
    driver = DepthPolicy(MODELS / f"{robot}.pt")
    result = rollout(rig, driver, right=True, stop_tick=35)
    assert result.scores["passed"]
    # Extend the usual run by 14 s to catch slow creep after initial settling.
    skis = result.track.bindings[result.track.time >= course.duration]
    assert np.linalg.norm(skis - skis[0], axis=2).max() < SETTLED_TRAVEL


def test_stop_allows_settling_but_detects_one_sliding_ski() -> None:
    from skiing.course import STOP
    from skiing.metrics import evaluate

    rig = Rig("g1", STOP)
    track = rollout(rig, DepthPolicy()).track
    bindings = track.bindings.copy()
    # Both skis move another 37 mm before the final stationary interval.
    bindings[:, :, 1] += 0.037 * (track.time - 2.5).clip(0, 1)[:, None]
    shifted = replace(track, bindings=bindings)
    scores = evaluate(shifted, rig.weight)
    assert scores["success"]
    # A slip and recovery on just one ski has zero net displacement.
    bindings[:, 0, 1] += 0.037 * np.maximum(0, 1 - abs(track.time - 5) * 2)
    assert not evaluate(shifted, rig.weight)["success"]
