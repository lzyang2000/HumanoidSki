"""Compare the native and batched implementations without saved trajectories."""

import gc
from pathlib import Path

import numpy as np
import pytest
import torch

from skiing.cli import ROBOTS
from skiing.course import course_for
from skiing.sim.batch import Batch
from skiing.sim.depth import DepthCamera
from skiing.sim.rig import Rig

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(
        not torch.cuda.is_available(), reason="CUDA GPU required for mjlab batches"
    ),
]


@pytest.mark.parametrize("robot", ROBOTS)
def test_native_and_warp_step(robot: str) -> None:
    rig = Batch(robot, course_for(robot, "moguls"), 16, iterations=40)
    host = rig.host
    camera = DepthCamera(host.model, host.course)
    rig.reset(49, 0)
    for _ in range(5):
        native = camera.capture(host.data)[0].numpy().copy()
        gpu = rig.capture()[0].cpu().numpy()
        visible = (native > 0) & (gpu > 0)
        assert visible.sum() > 500
        assert np.mean(abs(native[visible] - gpu[visible])) < 0.001
        q = rig.sensors()[0]
        np.testing.assert_allclose(q[0].cpu().numpy(), host.encoders()[0], atol=0.002)
        target = host.pose.copy()
        target[[3, 9]] += 0.035
        rig.move(q.new_tensor(target).expand(len(q), -1))
        host.move(target)
        np.testing.assert_allclose(rig.loads[0].cpu().numpy(), host.loads, atol=2.5)
    np.testing.assert_allclose(
        rig.sim.data.qpos[0, :3].cpu().numpy(), host.data.qpos[:3], atol=0.001
    )
    rig.reset(50, 2)
    assert rig.material[:, 0].std() > 0.005
    assert rig.sensors()[0].std(0).mean() > 0
    rig.reset(49, 0)
    np.testing.assert_allclose(
        rig.sim.data.qpos[0].cpu().numpy(), host.initial, atol=1e-6
    )
    rig.reset(51, 1.0, paired=8)
    for field in (rig.material, rig.rest, rig.capture(), *rig.sensors()):
        torch.testing.assert_close(field[:8], field[8:])
        torch.testing.assert_close(field[0], field[1])
        assert not torch.equal(field[2], field[3])
    # Retiring half of two otherwise identical groups must leave active
    # states alone. Inactive worlds cannot keep accumulating fall velocity.
    rig.reset(52, 0)
    target = rig.sensors()[0].clone()
    rig.move(target)
    d = rig.sim.data
    d.qvel[:8, 0] = -4.0
    done = rig.ended(rig.gap())
    assert done.sum().item() == 8
    before = d.qpos[8:].clone()
    rig.set_target(target, done)
    torch.testing.assert_close(d.qpos[8:], before, rtol=0, atol=0)
    torch.testing.assert_close(d.qpos[:8], rig.launch.expand(8, -1))
    assert not d.qvel[:8].count_nonzero()
    assert not d.qacc_warmstart[:8].count_nonzero()
    del rig
    gc.collect()


def test_paired_jump_approaches() -> None:
    rig = Batch("g1", course_for("g1", "big-air"), 16)
    rig.reset(1806, 1, 2.4, paired=8)
    x = rig.sim.data.qpos[:, 0]
    torch.testing.assert_close(x[:8], x[8:])
    assert (x[:2] == rig.course.start).all()
    assert 0 < abs(x - rig.course.start).max() <= 2.4
    z = rig.sim.data.qpos[:, 2]
    torch.testing.assert_close(z - z[0], (x - x[0]) * rig.course.pieces[0][2])


def test_native_wall_entries_are_shared_across_proposals() -> None:
    from dataclasses import replace

    import warp as wp

    from skiing.sim.rig import Rig
    from skiing.training.coach import Mapping
    from skiing.training.halfpipe import DIM, native_entries

    course = course_for("t2", "halfpipe")
    rig = Batch("t2", course, 16)
    rig.reset(122, 0.1, paired=8)
    data = rig.sim.data
    anchors = wp.to_torch(rig.snow.anchors).unflatten(1, (-1, 2))
    anchors.fill_(1)
    before = data.qpos.clone()
    prefix = torch.zeros(10, DIM)
    prefix[:, 4] = 0.13
    native_entries(rig, prefix.to(rig.device), 8)
    for i, direction in enumerate((1, -1), start=2):
        host = Rig("t2", replace(course, entry_angle=direction * course.entry_angle))
        motor = Mapping(host.body, rig.bounds.cpu(), "cpu")
        for target in motor.map(prefix if i == 2 else prefix * motor.symmetry[:DIM]):
            host.move(target.numpy())
        for row in (i, i + 8):
            for field in ("qpos", "qvel", "qacc_warmstart"):
                np.testing.assert_allclose(
                    getattr(data, field)[row].cpu().numpy(),
                    getattr(host.data, field),
                    rtol=1e-6,
                    atol=1e-6,
                )
            np.testing.assert_array_equal(
                anchors[:, row].cpu().numpy(), host.snow.anchors.numpy()
            )
            torch.testing.assert_close(rig.material[row], rig.material[0])
    untouched = torch.arange(16) % 8
    untouched = (untouched < 2) | (untouched > 3)
    torch.testing.assert_close(data.qpos[untouched], before[untouched])
    assert (anchors[:, untouched] == 1).all()


@pytest.mark.parametrize("robot", ROBOTS)
def test_cross_tuck_reach_uses_the_hand_and_skis(robot: str) -> None:
    from skiing.training.coach import Mapping, bootstrap
    from skiing.training.objective import Air, CrossTuck

    rig = Batch(robot, course_for(robot, "big-air"), 8)
    metric = CrossTuck(rig)
    initial = metric.frame()
    coach = Mapping(rig.host.body, rig.bounds.cpu(), "cpu")
    folded = coach.map(bootstrap("tuck", "cpu")[6]).to(rig.device)
    rig.sim.data.qpos[:, rig.q] = folded[rig.active]
    rig.sim.forward()
    tuck = metric.frame()
    assert torch.all(tuck[:, -1] < initial[:, -1])
    assert torch.all(tuck[:, -2] < 0.5)
    loss, stats = metric.score(tuck.expand(16, -1, -1), "tuck")
    assert torch.isfinite(loss).all()
    assert "reach_mm" in stats
    # The shared batch should add reach costs only to the tuck.
    combined = CrossTuck(rig, rotation=True)
    spins = Air(rig, rotation=True)
    actual = combined.score(combined.frame().expand(16, -1, -1), "720")
    expected = spins.score(spins.frame().expand(16, -1, -1), "720")
    torch.testing.assert_close(actual, expected)


def test_brake_transfer_learns_the_pivot_before_scoring_the_hold(
    tmp_path: Path, carving: Rig, capsys: pytest.CaptureFixture[str]
) -> None:
    from skiing.control import BRAKE
    from skiing.policy import load_policy
    from skiing.training.optimize import main
    from skiing.training.perceive import initial_weights
    from skiing.vision import Perception

    start = tmp_path / "motor.pt"
    bounds = torch.as_tensor(carving.bounds, dtype=torch.float32)
    torch.save(initial_weights(bounds, Perception()), start)
    output = tmp_path / "pivot"
    main(
        [
            "h2",
            "hockey-stop",
            str(output),
            "--input",
            str(start),
            "--balance",
            "--steps",
            "4",
            "--envs",
            "32",
            "--groups",
            "16",
        ]
    )
    output_log = capsys.readouterr().out
    assert output_log.index("'live'") < output_log.index("'passed'")
    model = load_policy(output / "model-4.pt")
    assert model.body.name == "h2"
    delta = model.actor.option.weight - load_policy(start).actor.option.weight
    assert torch.isfinite(delta).all()
    assert delta.any(dim=1).nonzero().flatten().tolist() == [BRAKE]


def test_paired_flip_training_preserves_parent_command_limits(
    tmp_path: Path, carving: Rig
) -> None:
    from skiing.policy import load_policy
    from skiing.training.optimize import main
    from skiing.training.perceive import initial_weights
    from skiing.vision import Perception

    start = tmp_path / "motor.pt"
    bounds = torch.as_tensor(carving.bounds, dtype=torch.float32)
    torch.save(initial_weights(bounds, Perception()), start)
    output = tmp_path / "inversion"
    main(
        [
            "h2",
            "big-air",
            str(output),
            "--input",
            str(start),
            "--options",
            "frontflip",
            "backflip",
            "--adduction-limit",
            ".39",
            "--paired",
            "--envs",
            "256",
            "--groups",
            "16",
            "--elites",
            "3",
            "--steps",
            "2",
        ]
    )
    parent = load_policy(output / "start.pt")
    fitted = load_policy(output / "model-2.pt")
    assert parent.bounds is not None and fitted.bounds is not None
    assert fitted.bounds[1, 0] < -0.39
    torch.testing.assert_close(fitted.bounds, parent.bounds)
    assert torch.isfinite(fitted.actor.option.weight).all()


@pytest.mark.parametrize("instructor", ["t2/exit.pt"], indirect=True)
def test_compact_turns_extend_the_learned_first_pair(
    tmp_path: Path, instructor: Path
) -> None:
    from skiing.policy import load_policy
    from skiing.training.steer import main

    state = torch.load(instructor, weights_only=True, map_location="cpu")
    state.pop("wall", None)
    route = state["runout"]
    first = route["steer"][0].clone()
    state["runout"] = {k: route[k] for k in ("landing", "recovery", "onset")}
    state["runout"]["steer"] = first
    start = tmp_path / "first.pt"
    torch.save(state, start)
    output = tmp_path / "compact"
    main(
        [
            str(start),
            str(output),
            "--extend",
            "--compact",
            "--ski-heading",
            "--paired",
            "--strength",
            ".01",
            "--envs",
            "64",
            "--groups",
            "8",
            "--elites",
            "2",
            "--steps",
            "2",
        ]
    )
    result = load_policy(output / "model-2.pt").runout
    assert result is not None
    earlier, learned = result["steer"].unbind()
    assert torch.equal(earlier, first)
    assert torch.isfinite(learned).all()
    assert not torch.equal(learned, first)


def test_pivot_cost_checks_joint_travel_before_the_hold() -> None:
    from skiing.training.stop import Stop

    rig = Batch("h2", course_for("h2", "big-air", complete=True), 8)
    rig.reset(2, 0)
    metric = Stop(rig)
    metric.approach()
    trace = metric.frame().repeat(240, 1, 1)
    trace[:, :, 5] = 0.06
    # Three otherwise identical pivots with decreasing room at peak load.
    trace[31, 1, 5] = 0.012
    trace[31, 2, 5] = -0.01
    fell = torch.zeros(8, dtype=torch.bool, device=rig.device)
    side = torch.zeros(8, dtype=torch.long, device=rig.device)
    base, initial = metric.flat(trace, fell, side, len(trace))
    cost, result = metric.flat(trace, fell, side, len(trace), joint_margin=True)
    extra = cost - base
    assert extra[0] == 0
    assert 0 < extra[1] < extra[2]
    torch.testing.assert_close(initial, result)
    # Only the right ski slides and returns, once before and once in the hold.
    trace[30, 3, 14] += 0.004
    trace[-50, 4, 14] += 0.004
    base, _ = metric.flat(trace, fell, side, len(trace))
    cost, result = metric.flat(trace, fell, side, len(trace), hold="short")
    assert cost[3] == base[3]
    assert cost[4] > base[4] + 2
    assert 3.9 < result["settled_mm"][4] < 4.1
    trace[:, :, 4] = 0.02
    trace[25, 1, 4] = 0.002
    trace[25, 2, 4] = 0
    base, _ = metric.flat(trace, fell, side, len(trace))
    cost, _ = metric.flat(trace, fell, side, len(trace), snow_margin=0.006)
    penalty = cost - base
    assert penalty[0] == 0
    assert 0 < penalty[1] < penalty[2]

    trace[:, :, 7] = 0.8
    trace[24, 1, 7] = 0.95
    trace[24, 2, 7] = 1.05
    base, _ = metric.flat(trace, fell, side, len(trace))
    cost, _ = metric.flat(trace, fell, side, len(trace), rate_margin=0.1)
    penalty = cost - base
    assert penalty[0] == 0
    assert 0 < penalty[1] < penalty[2]

    trace.zero_()
    trace[:, :, 0] = torch.pi / 2
    trace[:, :, 3:6] = 1
    trace[:, :, 8] = 1
    # A full hold checks the entire final interval, including brief reversals.
    trace[-80, 1, 14] = 0.004
    trace[-80, 2, 1] = 0.6
    trace[-80, 3, 8] = 0
    trace[-80, 4, 2] = 0.4
    trace[20, 5, 14] = 0.004
    side[6:] = 1
    trace[:, 6, 0] = -torch.pi / 2
    cost, result = metric.flat(trace, fell, side, len(trace), hold="full")
    assert result["parked"].tolist() == [
        True,
        False,
        False,
        False,
        False,
        True,
        True,
        False,
    ]
    assert (cost[1:5] > cost[0]).all()
    torch.testing.assert_close(cost[0], cost[6])


def test_static_grip_matches_native_and_resets() -> None:
    rig = Batch("g1", course_for("g1", "hockey-stop"), 8)
    host = rig.host
    for offset in (0.0, 0.001, 0.025, 0.022):
        rig.sim.data.qvel.zero_()
        host.data.qvel[:] = 0
        rig.sim.data.qpos[:, 1] = offset
        host.data.qpos[1] = offset
        rig.sim.forward()
        host.forward()
        forces = rig.sim.data.xfrc_applied[0, rig.ski_ids, :3].cpu().numpy()
        np.testing.assert_allclose(
            forces, host.data.xfrc_applied[host.skis, :3], atol=0.01
        )
    assert np.all(forces[:, 1] < -10.0)
    rig.reset(1, 0)
    rig.sim.data.qvel.zero_()
    rig.sim.forward()
    assert rig.sim.data.xfrc_applied[:, rig.ski_ids, 1].abs().max() < 0.01


def test_missing_kicker_counts_against_each_requested_jump() -> None:
    from skiing.control import TRICKS
    from skiing.evaluation import trials
    from skiing.policy import load_policy

    rig = Batch("g1", course_for("g1", "big-air"), len(TRICKS), iterations=20)
    policy = load_policy(count=rig.num_envs, device=rig.device)
    runs = trials(rig, policy, 58123, strength=0, balanced=True, drop_after=0)
    assert [row["intent"] for row in runs.rows] == list(TRICKS)
    assert all(row["decision_tick"] == -1 for row in runs.rows)
    assert all(not row["selected"] and not row["passed"] for row in runs.rows)
    assert not runs.context.count_nonzero()


def test_halfpipe_scores_both_live_decisions() -> None:
    from skiing.evaluation import trials
    from skiing.policy import load_policy

    rig = Batch(
        "g1", course_for("g1", "halfpipe"), 16, iterations=20, ls_iterations=160
    )
    policy = load_policy(count=rig.num_envs, device=rig.device)
    runs = trials(rig, policy, 58243, strength=0)
    assert {r["mode"] for r in runs.rows} == {"halfpipe-left", "halfpipe-right"}
    assert all(r["intent"] == "automatic" for r in runs.rows)
    for row in runs.rows:
        assert row["selected"]
        assert row["first_trick"] == row["first_choice"]
        assert row["second_trick"] == row["second_choice"]
    dropped = trials(rig, policy, 58243, strength=0, drop_after=1.4)
    for before, after in zip(runs.rows, dropped.rows, strict=True):
        assert after["first_choice"] == before["first_choice"]
        assert after["second_choice"] == "none"
        assert after["second_decision_tick"] == -1
        assert not after["selected"] and not after["passed"]


def test_surface_calibration_estimates_from_recurrent_state() -> None:
    from skiing.policy import load_policy
    from skiing.training.calibrate import calibrate_surface

    rig = Batch("g1", course_for("g1", "carving"), 64)
    policy = load_policy(count=rig.num_envs, device=rig.device)
    before = policy.actor.option.weight.detach().clone()
    coefficients = calibrate_surface(rig, policy, 108951)
    assert coefficients.shape == (3, policy.actor.width + 1)
    assert torch.isfinite(coefficients).all() and coefficients[:, :-1].norm() > 0
    torch.testing.assert_close(policy.actor.option.weight, before)


def test_jump_readouts_fit_on_batched_sensor_histories() -> None:
    from skiing.control import TRICKS
    from skiing.policy import load_policy
    from skiing.training.calibrate import calibrate_flight

    rig = Batch("g1", course_for("g1", "big-air"), 64)
    policy = load_policy(count=rig.num_envs, device=rig.device)
    coefficients = calibrate_flight(rig, policy, 1208251)
    assert coefficients.shape == (len(TRICKS), 3, policy.actor.width + 1)
    assert torch.isfinite(coefficients).all()
    assert (coefficients[:, :, :-1].norm(dim=2) > 0).all()
