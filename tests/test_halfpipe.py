"""Closed-loop wall hits, aerials, course sensing and flat exits."""

from pathlib import Path

import mujoco
import numpy as np
import pytest
import torch

from skiing.cli import ROBOTS
from skiing.control import BRAKE, CONTROL_DT, SETTLED_TRAVEL
from skiing.course import HALFPIPE, course_for, play_noise
from skiing.episode import rollout
from skiing.metrics import wall_flights
from skiing.policy import MODELS, DepthPolicy, load_policy
from skiing.sim.depth import DepthCamera
from skiing.sim.rig import Rig
from skiing.training.merge import merge
from skiing.training.rider import detectors, events, fit
from skiing.verify import replay
from skiing.wall import WallRide


def test_both_walls_match_the_lip_and_flare_to_the_flat() -> None:
    course = HALFPIPE
    wall = course.pipe
    assert wall is not None
    x = np.array([0.0, wall.exit, wall.exit + 4, wall.exit + 9])
    y = np.linspace(0.0, wall.half_flat + wall.span + 7.0, 257)
    z, dx, dy = course.snow(x[:, None], y[None])
    back = course.snow(x[:, None], -y[None])
    np.testing.assert_allclose(np.stack([z, dx, -dy]), np.stack(back))
    np.testing.assert_allclose(z[:, -1] - z[:, 0], wall.height)
    assert np.all(dy[:, y < wall.half_flat] == 0)
    assert np.all(dy >= 0)
    assert np.argmax(dy[2]) > np.argmax(dy[1])
    apron = np.linspace(course.pieces[-1][0], course.finish, 120)
    _, dx, dy = course.snow(apron, np.zeros_like(apron))
    np.testing.assert_allclose([dx, dy], 0.0)


@pytest.mark.parametrize("robot", ROBOTS)
def test_overhead_playback_can_see_the_channel_floor(robot: str) -> None:
    rig = Rig(robot, course_for(robot, "halfpipe"), scenic=True)
    scenery = np.array([0, 1, 0, 0, 0, 0], dtype=np.uint8)
    down = np.array([0.0, 0.0, -1.0])
    for x, y in ((46, 0), (66, -4), (75, 8), (79, -9), (84, 10), (89, 11)):
        distance = mujoco.mj_ray(
            rig.model, rig.data, np.array([x, y, 1.0]), down, scenery, True, -1, None
        )
        assert 1 - distance == pytest.approx(rig.course.surface(x, y)[0], abs=1e-4)


@pytest.mark.parametrize("robot", ROBOTS)
def test_wall_entry_needs_the_visible_near_side(robot: str) -> None:
    rig = Rig(robot, course_for(robot, "halfpipe"))
    camera = DepthCamera(rig.model, rig.course)
    z = camera.capture(rig.data).clone()
    blank = torch.zeros_like(z)
    sparse = z.clone()
    sparse[:, 0, 0] = 0
    flat = z.mean(2, keepdim=True).expand_as(z)
    frames = torch.cat((z, sparse, blank, flat, z.flip(2)))
    policy = load_policy(MODELS / f"{robot}.pt", len(frames))
    policy.reset(torch.tensor(rig.rest, dtype=torch.float32).repeat(len(frames), 1))
    data = (*rig.encoders(), *np.split(rig.data.sensordata, 2))
    sensors = [
        torch.tensor(v, dtype=torch.float32).repeat(len(frames), 1) for v in data
    ]
    policy.step(*sensors, frames)
    policy.step(*sensors, None)
    assert policy.on_wall.tolist() == [True, True, False, False, False]


@pytest.mark.parametrize("robot", ROBOTS)
@pytest.mark.parametrize("right", [False, True])
@pytest.mark.parametrize(
    ("seed", "first", "second"),
    [
        (3, "spread", "shifty"),
        (2, "daffy", "shifty"),
        (9, "spread", "tuck"),
        (0, "daffy", "tuck"),
    ],
)
def test_wall_tricks_then_a_carved_stop(
    robot: str, right: bool, seed: int, first: str, second: str
) -> None:
    rig = Rig(robot, course_for(robot, "halfpipe"))
    actor = DepthPolicy(MODELS / f"{robot}.pt")
    run = rollout(rig, actor, right=right, choice_seed=seed)
    m = run.scores
    assert m["passed"] and m["opposite_walls"] and m["intent"] == "automatic"
    assert run.packets["brake_tick"] == -1 and not run.packets["request"].any()
    assert m["decision_tick"] == 1
    (a, b), (c, d) = wall_flights(run.track)
    assert a < b < c < d < run.track.carve_tick < run.track.brake_tick
    for start, end in ((a, b), (c, d)):
        assert (end - start) * CONTROL_DT > 0.55
        assert run.track.loads[start:end].sum(1).max() < 5
        assert run.track.poles[start:end].sum(1).max() < 5
    assert min(float(m["first_lip_m"]), float(m["second_lip_m"])) > 0
    assert m["first_choice"] == m["first_trick"] == first
    assert m["second_choice"] == m["second_trick"] == second
    t1, t2 = int(m["first_decision_tick"]), int(m["second_decision_tick"])
    assert 1 < t1 < a < b < t2 < c and t1 % 2 == t2 % 2 == 1
    if first == "spread":
        assert float(m["peak_spread_m"]) > 0.8
    else:
        assert float(m["fore_aft_split_m"]) > 0.38
        assert float(m["hip_split_deg"]) > 60
    if second == "shifty":
        assert float(m["waist_twist_deg"]) > 55
        assert float(m["ski_twist_deg"]) > 35
    else:
        assert float(m["knee_tuck_deg"]) > 89
    assert float(m["first_edge_s"]) < 1.8
    assert float(m["glide_before_brake_s"]) < 2
    assert float(m["settled_travel_mm"]) < 1000 * SETTLED_TRAVEL
    assert actor.policy.ctrl.mode.item() == BRAKE + int(right)
    np.testing.assert_array_equal(replay(actor, run.packets), run.packets["target"])
    assert actor.policy.wall is not None
    assert actor.policy.wall.decisions() == [(first, t1), (second, t2)]


@pytest.mark.parametrize("robot", ROBOTS)
def test_wall_choices_depend_on_the_arriving_sensors(robot: str) -> None:
    rig = Rig(robot, course_for(robot, "halfpipe"))
    actor = DepthPolicy(MODELS / f"{robot}.pt")
    contexts, margins = [], []
    # Compare the second approach with sampling disabled.
    for right, noise in ((False, 0.0), (True, 0.0), (True, play_noise("halfpipe"))):
        run = rollout(rig, actor, right=right, strength=noise, seed=1)
        assert run.scores["passed"]
        assert run.packets["choice_seed"] == -1 and not run.packets["request"].any()
        wall = actor.policy.wall
        assert wall is not None and not wall.draw.any()
        assert torch.equal(wall.tricks, wall.values.argmax(2))
        first, _ = wall.decisions()
        contexts.append(wall.context[0, 1])
        margins.append(float(wall.values[0, 1, 0] - wall.values[0, 1, 1]))
        # Withhold all exposures starting in the first flight. The stored
        # first decision remains valid but the second cannot be made.
        dark = replay(actor, run.packets, dark_after=1.4)
        np.testing.assert_array_equal(dark[:71], run.packets["target"][:71])
        dropped = actor.policy.wall
        assert dropped is not None and dropped.decisions() == [first, ("none", -1)]
    # Both approaches can have the same greedy winner. Hold the sampling
    # draw fixed between their score margins and vary only the real packets.
    assert max(margins) - min(margins) > 1e-4
    weights = actor.policy.wall_weights
    assert weights is not None
    batch = torch.ones(len(contexts), dtype=torch.bool)
    probe = WallRide(weights, ~batch)
    probe.phase.fill_(3)
    probe.draw[:, 1, 1] = (max(margins) + min(margins)) / 2
    probe.decide(torch.stack(contexts), batch, tick=1)
    assert set(probe.tricks[:, 1].tolist()) == {0, 1}


def test_wall_readout_fits_both_directions_equally() -> None:
    rng = torch.Generator().manual_seed(48)
    observations = torch.randn(96, 2, 49, generator=rng)
    teacher = torch.randn(96, 16, generator=rng)
    weights = detectors(observations, [16, 42, 65, 88], 53)
    left = fit(weights, observations, teacher, 10, 24, 0.01)
    right = fit(weights, observations.flip(1), teacher, 10, 24, 0.01)
    torch.testing.assert_close(left["readout"], right["readout"])


def test_wall_brake_selection_is_independent_of_big_air() -> None:
    from skiing.control import STOP_TICK
    from skiing.training.select import _driver, nearby_speeds, trial

    path = MODELS / "g1.pt"
    model = load_policy(path)
    assert model.wall_weights is not None and model.runout is not None
    threshold = float(model.wall_weights["threshold"])
    assert nearby_speeds(path, [0.0], halfpipe=True) == [threshold]
    wall = _driver((path, threshold + 0.25), halfpipe=True).policy
    assert wall.wall_weights is not None and wall.runout is not None
    assert float(wall.wall_weights["threshold"]) == pytest.approx(threshold + 0.25)
    torch.testing.assert_close(wall.runout["threshold"], model.runout["threshold"])
    row = trial(((path, threshold), "halfpipe", 0.0, 51, STOP_TICK, 0.0, True, None))
    assert row["passed"] and row["brake_right"] and row["choice_seed"] == 51
    assert row["first_choice"] == "daffy" and row["second_choice"] == "shifty"


def test_release_selection_preserves_both_motor_readouts() -> None:
    from skiing.finish import GLIDE
    from skiing.training.select import _driver, _release_trial, release_rank

    path = MODELS / "g1.pt"
    actor = _driver((path, None)).policy
    head = actor.actor.runout
    assert head is not None
    layers, switches = head.layers.clone(), head.switch.clone()
    _release_trial((path, 1.15, 0.5, True, 9))
    assert torch.equal(layers, head.layers) and torch.equal(switches, head.switch)
    row = _release_trial((path, 1.0, -float(switches[1, GLIDE, 1]), False, 3))
    assert row["passed"] and 0 < float(row["glide_before_brake_s"]) < 2
    clean = release_rank([row, row])
    for change in (
        {"carved": False},
        {"glide_before_brake_s": 2.0},
        {"within_limits": False},
        {"passed": False},
        {"brake_speed_m_s": float(row["brake_speed_m_s"]) + 1},
    ):
        assert release_rank([row, row | change]) < clean


def test_wall_release_needs_calibrated_readouts(tmp_path: Path) -> None:
    from skiing.training.select import fit_wall_release

    before = tmp_path / "early.pt"
    torch.save({"wall": {}}, before)
    with pytest.raises(ValueError, match="Calibrate"):
        fit_wall_release(before, tmp_path / "output.pt", workers=1)


def test_reflected_airborne_knots_preserve_pitch_and_reverse_yaw() -> None:
    from skiing.training.aerials import CHANNELS, KNOTS, reflect

    delta = np.zeros((2, KNOTS, len(CHANNELS)))
    delta[:, :, CHANNELS.index(0)] = 0.2
    delta[:, :, CHANNELS.index(2)] = -0.3
    rows = delta.reshape(len(delta), -1)
    paired = reflect(rows)
    np.testing.assert_array_equal(reflect(paired), rows)
    np.testing.assert_array_equal(
        paired.reshape(delta.shape)[:, :, CHANNELS.index(6)], 0.2
    )
    np.testing.assert_array_equal(
        paired.reshape(delta.shape)[:, :, CHANNELS.index(8)], 0.3
    )


def test_event_margin_includes_the_weaker_wall() -> None:
    from skiing.training.wall_tricks import center_events

    # Only the first contact must clear the threshold. Later samples can
    # fluctuate and one wall arrives at a lower load than the other.
    x = torch.tensor([[-1.0, -1.2], [-1.1, -0.8], [0.3, -0.1], [-1.2, 0.1]])
    weights = {"project": torch.ones(1, 1), "detect": torch.tensor([[1.0], [0.0]])}
    center_events(weights, x[:, :, None], [2])
    rider = weights["detect"][:, 0]
    scores = x.tanh() * rider[0] + rider[1]
    assert (scores[:2] < 0).all() and (scores[2] > 0).all()
    torch.testing.assert_close(-scores[:2].max(), scores[2].min())


def test_aerial_window_excludes_the_loaded_edge_of_each_flight() -> None:
    from skiing.training.aerials import flight_window

    for takeoff, touchdown in ((53, 94), (196, 241), (48, 76), (191, 244)):
        begin, end = flight_window(takeoff, touchdown)
        assert takeoff + 2 <= begin < end <= touchdown - 2
        assert abs((begin - takeoff) - (touchdown - end)) <= 1
    assert flight_window(198, 245, landing_margin=5) == (202, 240)
    with pytest.raises(ValueError, match="too short"):
        flight_window(40, 55, landing_margin=5)
    with pytest.raises(ValueError, match="too short"):
        flight_window(40, 50)


def test_wall_training_rejects_a_single_flight() -> None:
    trace = torch.ones(128, 1, 3)
    trace[17:54, 0, 0] = 0
    trace[65:68, 0, 0] = 0
    with pytest.raises(ValueError, match="two distinct"):
        events(trace)
    trace[81:113, 0, 0] = 0
    trace[:, 0, 1] = torch.arange(128) - 69
    assert events(trace) == [17, 54, 69, 81, 113, 127]


@pytest.mark.parametrize("right", [False, True])
def test_wall_handoff_requires_both_landings(right: bool) -> None:
    from skiing.training.halfpipe import DIM
    from skiing.training.pipe_turns import clean_exit

    # The initial stance already has enough speed in both directions.
    # It must not qualify as a successful exit.
    assert not clean_exit("t2", torch.zeros(12, DIM), right)
    assert not clean_exit("t2", torch.zeros(294, DIM), right)


def test_wall_turn_check_stops_before_braking() -> None:
    driver = DepthPolicy(MODELS / "h2.pt")
    rig = Rig("h2", course_for("h2", "halfpipe"))
    with pytest.raises(ValueError, match="positive turn"):
        rollout(rig, driver, through_turn=0)
    ep = rollout(rig, driver, right=True, through_turn=2)
    assert ep.scores["runout_switches"] == 2
    assert ep.scores["landed"] and ep.scores["within_limits"]
    assert ep.track.carve_tick > 0 and ep.track.brake_tick == -1
    assert not ep.scores["passed"]


@pytest.mark.parametrize("instructor", ["pipe/g1/student.pt"], indirect=True)
def test_wall_turn_selection_checks_both_entries(
    tmp_path: Path, instructor: Path
) -> None:
    from skiing.training.rider import rank_turns

    state = torch.load(instructor, weights_only=True)
    steer = tmp_path / "steer.pt"
    torch.save(state["wall"]["steer"], steer)
    clean, passed, margin, _ = rank_turns(steer, rider=instructor, seed=34102)
    assert clean and passed >= 2 and margin > 0
    torch.save(torch.zeros_like(state["wall"]["steer"]), steer)
    assert not rank_turns(steer, rider=instructor, seed=34102)[0]


@pytest.mark.parametrize("instructor", ["pipe/h2/speed.pt"], indirect=True)
def test_wall_gains_do_not_modify_the_big_air_runout(
    tmp_path: Path, instructor: Path
) -> None:
    base = instructor
    source = torch.load(base, weights_only=True)
    before = load_policy(base)
    steer = tmp_path / "turn.pt"
    update = tmp_path / "landing.pt"
    output = tmp_path / "result.pt"
    gains = source["wall"]
    for key in ("steer", "release", "brake"):
        gains[key] = gains[key] * 0.95
    torch.save(gains["steer"], steer)
    torch.save(source, update)
    merge(
        base,
        output,
        [("wall-steer", steer), ("wall-release", update), ("wall-brake", update)],
    )
    after = load_policy(output)
    assert after.wall_weights is not None
    for key in ("steer", "release", "brake"):
        assert torch.equal(after.wall_weights[key], gains[key])
    assert before.runout is not None and after.runout is not None
    for key, value in before.runout.items():
        assert torch.equal(after.runout[key], value)
    assert torch.equal(before.actor.option.weight, after.actor.option.weight)
    with pytest.raises(ValueError, match="platform"):
        merge(base, output, [("wall-release", MODELS / "t2.pt")])
    torch.save(torch.zeros(3), steer)
    with pytest.raises(ValueError, match="steering gains"):
        merge(base, output, [("wall-steer", steer)])
