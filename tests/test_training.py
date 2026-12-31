"""Exercise the actual optimization, calibration and distillation code."""

import math
from argparse import Namespace
from pathlib import Path

import pytest
import torch

from skiing.control import MOTORS, NAMES, TRICKS
from skiing.motor import FEEDBACK, INTENT, READINGS
from skiing.policy import load_policy
from skiing.sim.rig import Rig
from skiing.training.calibrate import fit_choice, launch, orientation_scatter, utility
from skiing.training.distill import dataset, fit, imitation_loss
from skiing.training.merge import merge
from skiing.training.objective import arc_quality, pressure_loss
from skiing.training.perceive import initial_weights
from skiing.training.runout import paired_pivots, valid_starts
from skiing.training.search import Search, paired_cost
from skiing.vision import SENSOR_CONTEXT, Perception


@pytest.fixture(scope="module")
def fresh(tmp_path_factory: pytest.TempPathFactory, carving: Rig) -> Path:
    path = tmp_path_factory.mktemp("initial") / "motor.pt"
    bounds = torch.as_tensor(carving.bounds, dtype=torch.float32)
    torch.save(initial_weights(bounds, Perception()), path)
    return path


def test_cross_tuck_needs_a_matching_intent(capsys: pytest.CaptureFixture[str]) -> None:
    from skiing.training.optimize import main

    with pytest.raises(SystemExit) as error:
        main(
            [
                "t2",
                "big-air",
                "output",
                "--input",
                "student.pt",
                "--options",
                "720",
                "--cross-tuck",
            ]
        )
    assert error.value.code == 2 and "requires the tuck" in capsys.readouterr().err


def test_refinement_requires_an_explicit_input(
    capsys: pytest.CaptureFixture[str],
) -> None:
    from skiing.training.optimize import parser

    with pytest.raises(SystemExit) as error:
        parser().parse_args(["h2", "carving", "output"])
    assert error.value.code == 2 and "--input" in capsys.readouterr().err


@pytest.mark.parametrize(
    "options",
    [
        ["--rate-margin", ".1"],
        ["--linked", "--rate-margin", "nan"],
        ["--linked", "--rate-margin", "1"],
        ["--average-from", "1"],
        ["--linked", "--average-from", "0"],
        ["--linked", "--average-from", "9", "--stop-after", "8"],
    ],
)
def test_pivot_options_need_a_valid_linked_fit(
    options: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    from skiing.training.optimize import main

    with pytest.raises(SystemExit) as error:
        main(["h2", "hockey-stop", "output", "--input", "student.pt", *options])
    assert error.value.code == 2
    flag = "--rate-margin" if "--rate-margin" in options else "--average-from"
    assert flag in capsys.readouterr().err


def test_entry_rewards_sustained_pressure_on_both_edges() -> None:
    from skiing.training.steer import engagement_cost

    switches = (torch.arange(96)[:, None] >= 48).long().expand(-1, 5)
    bank = (1 - 2 * switches) * 0.37
    load = torch.ones_like(bank)
    bank[:32, 1] = 0
    bank[48:, 2] *= -1
    load[:48, 3] = 0
    bank[1:48, 4] = 0
    loss = engagement_cost(bank, load, switches)
    assert loss[0] == 0
    assert torch.all(loss[1:] > 0)


def test_pivot_clearance_follows_the_skis_across_the_slope() -> None:
    from skiing.training.stop import pivot_clearance

    forward = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 0.0]])
    side = torch.stack((-forward[:, 1], forward[:, 0]), 1)
    trace = torch.zeros(4, 4, 16)
    trace[:, :, 12:14] = 0.21 * side
    trace[1:, :, 0] = math.pi / 2
    trace[1:, :, 12:14] = -0.21 * forward
    trace[2, 2, 1] = 0.25  # Tips converge while the boots are far apart.
    trace[2, 3, 12] = 0.21  # Crossed skis.
    loss = pivot_clearance(trace, forward, side)
    assert loss[0] == loss[1] == 0
    assert 0 < loss[2] < loss[3]


def test_pole_reach_requires_a_clean_finish() -> None:
    from dataclasses import replace

    import numpy as np

    from skiing.course import MOGULS
    from skiing.training.reach import _clear_run

    rig = Rig("g1", replace(MOGULS, finish=4))
    targets = np.tile(rig.pose, (70, 1))
    assert not _clear_run(rig, targets[:5])
    assert _clear_run(rig, targets)
    # Turning both shoulders inward sweeps the poles across the legs.
    targets[:, [16, 23]] = (-0.22, 0.22)
    assert not _clear_run(rig, targets)
    assert rig.data.qpos[0] >= rig.course.finish


def test_search_preserves_baseline_and_improves() -> None:
    search = Search(2, 80, 8, 41, "cpu")
    optimum = torch.tensor([1.0, -1.0])[:, None]
    for step in range(28):
        scale = 0.25 * (1 - step / 28)
        proposals = search.propose(scale)
        torch.testing.assert_close(proposals[:, 0], search.mean)
        assert not proposals[:, 1].count_nonzero()
        torch.testing.assert_close(
            proposals[:, 2:41] - search.mean[:, None],
            search.mean[:, None] - proposals[:, 41:],
        )
        cost = (proposals - optimum[:, None]).square().sum(2)
        search.update(cost, scale)
    assert (search.mean - optimum).abs().max() < 0.08


def test_refinement_compares_proposals_on_each_shared_launch() -> None:
    # A skier with lower loss on every standard launch should beat an
    # erratic one that just happened to handle a single harsh start better.
    costs = torch.tensor(
        [
            [1.0, 1.0, 3.0, 3.0, 3.0, 3.0, 10.0, 40.0],
            [1.0, 1.0, 6.0, 6.0, 6.0, 6.0, 10.0, 12.0],
            [2.0, 2.0, 8.0, 8.0, 8.0, 8.0, 18.0, 50.0],
        ]
    )
    assert costs.mean(1).argmin() == 1
    result = paired_cost(costs)
    assert result.argsort().tolist() == [0, 1, 2]
    torch.testing.assert_close(paired_cost(costs.repeat(1, 2)), result)
    torch.testing.assert_close(paired_cost(costs.flip(0)), result.flip(0))
    with pytest.raises(ValueError, match="eight"):
        paired_cost(costs[:, :7])


@pytest.mark.parametrize("repeat", [16, 32, 64])
def test_pivot_directions_share_balanced_entries(repeat: int) -> None:
    envs = 4096
    levels = torch.tensor([0, 0, 1, 1, 1, 1, 2, 2]).repeat(repeat // 8)
    coverage = torch.zeros((len(TRICKS), 3), dtype=torch.long)
    for step in range(len(TRICKS)):
        index, side = paired_pivots(levels * envs, envs, step)
        left, right = index[side == 0], index[side == 1]
        torch.testing.assert_close(left, right)
        torch.testing.assert_close(index // envs, levels)
        tricks = left % len(TRICKS)
        assert (tricks.bincount() == repeat // 16).all()
        if repeat == 64:
            assert torch.unique(tricks * 3 + left // envs).numel() == 3 * len(TRICKS)
        coverage.index_put_(
            (tricks, left // envs), torch.ones_like(left), accumulate=True
        )
    assert (coverage == torch.tensor([2, 4, 2]) * (repeat // 16)).all()


def test_rejected_entries_are_distributed_within_each_trick() -> None:
    valid = torch.tensor(
        [[False, True], [True, False], [False, False], [True, False], [False, True]]
    )
    starts = valid_starts(valid)
    assert valid.flatten()[starts].all()
    assert (starts % 2 == torch.arange(10) % 2).all()
    counts = starts.bincount(minlength=10)[valid.flatten()]
    assert counts.max() - counts.min() <= 1
    valid[:, 1] = False
    with pytest.raises(RuntimeError, match="post-landing"):
        valid_starts(valid)


def test_turn_frame_preserves_gravity_after_spins() -> None:
    from scipy.spatial.transform import Rotation

    from skiing.runout import tilt_frame

    initial = Rotation.from_euler("y", 0.24)
    up = torch.tensor(initial.inv().apply([0, 0, 9.81])).repeat(3, 1)
    relative = Rotation.from_euler(
        "ZYX", [[720, 24, 1], [128, -13, -4], [-5, 360, 8]], degrees=True
    )
    estimate = tilt_frame(up, torch.tensor(relative.as_quat(scalar_first=True)))
    measured = Rotation.from_quat(estimate.numpy(), scalar_first=True)
    torch.testing.assert_close(
        torch.tensor(measured.inv().apply([0, 0, 1])),
        torch.tensor(relative.inv().apply(initial.inv().apply([0, 0, 1]))),
    )


def test_turn_onset_needs_sustained_load_during_recovery() -> None:
    from skiing.control import BASE
    from skiing.runout import Steering

    base = torch.tensor(BASE)
    steering = Steering(base, 3, 0.0)
    active = torch.tensor([True, True, False])
    force = torch.tensor([[0.0, 0, 23], [0.0, 0, 9.81], [0.0, 0, 22]])
    onset = torch.tensor(16.0)
    assert not steering.ready(force, active, onset).any()
    for _ in range(20):
        request = steering.ready(force, active, onset)
    assert request.tolist() == [True, False, False]


def test_extra_turns_only_advance_on_measured_heading_changes() -> None:
    from skiing.control import BASE
    from skiing.runout import ARC, Steering

    q = torch.tensor(BASE).repeat(2, 1)
    skis = Steering(q[0], 2, 0.0)
    gains = torch.zeros(1, 2, ARC + 3)
    gains[0, 1, -3] = 1.5
    gyro = torch.zeros(2, 3)
    accel = torch.tensor([0.0, 0.0, 9.81]).expand(2, -1)
    target = q
    # The second skier stays in the starting stance throughout the run.
    for heading, expected in (
        (0.6, 1),
        (-0.6, 2),
        (0.4, 2),
        (0.6, 3),
        (-0.6, 4),
        (0, 5),
    ):
        skis.rotation[0, 0] = math.cos(heading / 2)
        skis.rotation[0, 3] = math.sin(heading / 2)
        for _ in range(30):
            target = skis.act(
                gains,
                target,
                q,
                torch.zeros_like(q),
                gyro,
                accel,
                release=torch.zeros(1, ARC),
            )
        assert skis.turn.tolist() == [expected, 0]
        assert (skis.relax > 0).tolist() == [expected == 5, False]


def test_inertial_speed_crossing_uses_only_sensor_history() -> None:
    from skiing.control import BASE
    from skiing.runout import INERTIAL, Steering
    from skiing.training.inertia import regress

    # Both skiers start at 11 m/s. The second decelerates twice as quickly.
    q = torch.tensor(BASE).expand(2, -1)
    gyro = torch.zeros(2, 3)
    accel = torch.tensor([[-1.0, 0, 9.81], [-2.0, 0, 9.81]])
    active = torch.tensor([True, True])
    ctrl = Steering(q[0], 2, 0.0)
    ctrl.gliding.fill_(True)
    features = []
    for _ in range(100):
        ctrl.estimate_speed(torch.zeros(INERTIAL + 1), q, gyro, accel, active)
        features.append(ctrl.impulse.clone())
    labels = torch.linspace(0.02, 2.0, 100)[:, None] * accel[:, 0] + 11.0
    weights = regress(torch.cat(features), labels.flatten())

    ctrl = Steering(q[0], 2, 0.0)
    ctrl.gliding.fill_(True)
    ctrl.steady.fill_(1)
    for _ in range(50):
        trigger = ctrl.brake(q, gyro, accel, active, torch.tensor(9.5), weights)
    torch.testing.assert_close(ctrl.speed, torch.tensor([10.0, 9.0]), rtol=0, atol=0.01)
    assert trigger.tolist() == [False, True]


def test_no_turn_credit_for_rocking_in_place() -> None:
    bank = torch.tensor([1.0, -1.0] * 5).repeat_interleave(25)[:, None].expand(-1, 3)
    active = torch.ones_like(bank, dtype=torch.bool)
    headings = torch.cat((bank[:, :1], -bank[:, :1], torch.zeros_like(bank[:, :1])), 1)
    count, deficit = arc_quality(bank, headings.cumsum(0) * 0.02, active, active, True)
    assert count.tolist() == [10, 0, 0]
    assert deficit.tolist() == [0.0, 5.0, 5.0]


def test_distillation_updates_the_gru_only_on_valid_targets(fresh: Path) -> None:
    net = load_policy(fresh).actor
    packets = torch.randn(4, 16, READINGS + MOTORS)
    intent = torch.full((4, 16), 2)
    used = torch.ones_like(intent, dtype=torch.bool)
    used[:, -1] = False
    loss, mae = imitation_loss(net, packets, intent, used, 0.0, 0.1)
    assert torch.isfinite(mae) and mae > 0
    loss.backward()
    gradient = net.history.get_parameter("weight_hh_l0").grad
    assert gradient is not None and torch.linalg.vector_norm(gradient) > 0
    packets[:, -1, -MOTORS:] = 30
    changed, _ = imitation_loss(net, packets, intent, used, 0.0, 0.1)
    torch.testing.assert_close(changed, loss)


def test_repeated_fit_starts_with_only_expert_demonstrations(tmp_path: Path) -> None:
    for value, source in enumerate(("experts", "mixtures"), start=1):
        (tmp_path / source).mkdir()
        torch.save(
            dict(
                robot="g1",
                course="carving",
                options=NAMES,
                signals=torch.full((1, 4, READINGS + MOTORS), float(value)),
                mode=torch.full((1, 4), 2, dtype=torch.uint8),
                mask=torch.ones((1, 4), dtype=torch.bool),
            ),
            tmp_path / source / "carving-1.pt",
        )
    first = dataset(tmp_path, "cpu", "g1", include_student=False)
    resumed = dataset(tmp_path, "cpu", "g1", include_student=True)
    assert first["carving"][0][:, 0, 0].tolist() == [1.0]
    assert resumed["carving"][0][:, 0, 0].tolist() == [1.0, 2.0]


def test_distill_new_hidden_width_and_resume(tmp_path: Path, fresh: Path) -> None:
    from skiing.motor import ADAPTIVE, adaptive_width

    state = torch.load(fresh, weights_only=True)
    rows = state["actor"]["option.weight"]
    state["actor"]["option.weight"] = torch.nn.functional.pad(
        rows, (0, adaptive_width(state["width"]) - rows.size(1))
    )
    teacher = tmp_path / "teacher.pt"
    torch.save(state, teacher)
    signals = torch.randn(8, 12, READINGS + MOTORS)
    (tmp_path / "experts").mkdir()
    torch.save(
        dict(
            robot="g1",
            course="carving",
            options=NAMES,
            signals=signals,
            mode=torch.full((8, 12), 2, dtype=torch.uint8),
            mask=torch.ones((8, 12), dtype=torch.bool),
        ),
        tmp_path / "experts/carving-1.pt",
    )
    args = Namespace(
        teacher=teacher,
        data=tmp_path,
        output=tmp_path / "student",
        width=48,
        reliance=0.37,
        device="cpu",
        steps=2,
        save_every=2,
        batch=4,
        lr=0.002,
        noise=0.0,
        derivative=0.0,
        resume=None,
    )
    fit(args)
    args.resume = args.output / "model-2.pt"
    first = load_policy(args.resume).actor
    assert first.option.embedding_dim == ADAPTIVE
    args.output = tmp_path / "aggregate"
    args.width, args.reliance = 256, 0.22
    fit(args)
    second = load_policy(args.output / "model-2.pt").actor
    assert second.width == 48 and second.reliance == 0.37
    assert not torch.equal(
        first.history.get_parameter("weight_ih_l0"),
        second.history.get_parameter("weight_ih_l0"),
    )


def test_calibrators_learn_from_measurements() -> None:
    net = Perception()
    inputs = torch.randn(512, 10)
    inputs[:, 2] = 9.8
    inputs[:, 9] = 4
    launch(net, inputs, 40)
    accuracy = (net.ground(inputs[:, :3], inputs[:, 3:9]).argmax(1) == 4).float()
    assert accuracy.mean() > 0.95
    assert utility({"passed": False}, 0.9) == 0
    assert utility(
        {
            "passed": True,
            "air_rotation_deg": 720,
            "pitch_error_deg": 0,
            "yaw_error_deg": 0,
        },
        0.75,
    ) == pytest.approx(1)
    records = torch.randn(512, SENSOR_CONTEXT + 2)
    records[:, -2] = torch.arange(512) % len(TRICKS)
    records[:, -1] = (records[:, -2] == 3).float()
    fit_choice(net, records, 80)
    predicted = net.outcomes(records[:, :-2]).sigmoid().mean(0)
    assert predicted[3] > 0.8 and predicted[0] < 0.2


def test_angular_variation_survives_wraparound_and_excludes_falls() -> None:
    from skiing.body import rotate

    angles = torch.tensor([[torch.pi - 0.04, -torch.pi + 0.04, 1.5], [0.0, 0.0, 0.0]])
    group = rotate(2, angles)
    keep = torch.tensor([[True, True, False], [True, True, True]])
    result = orientation_scatter(group, keep)
    assert result[0, 0, 2] < 0 and result[0, 1, 2] > 0
    torch.testing.assert_close(result[0, 0], -result[0, 1])
    assert not result[1].count_nonzero()
    tilt = rotate(1, torch.tensor(1.4))
    torch.testing.assert_close(orientation_scatter(tilt @ group, keep), result)


def test_h2_adduction_margin_only_tightens_targets(tmp_path: Path, fresh: Path) -> None:
    from skiing.course import course_for
    from skiing.training.select import _driver

    checkpoint = torch.load(fresh, weights_only=True)
    bounds = torch.as_tensor(Rig("h2", course_for("h2", "big-air")).bounds).float()
    state = tmp_path / "h2.pt"
    torch.save(dict(checkpoint, robot="h2", bounds=bounds), state)
    merged = tmp_path / "narrow.pt"
    merge(state, merged, [("backflip", state)], adduction_limit=0.39)
    limits = load_policy(merged).bounds
    assert limits is not None
    assert (limits != bounds).sum() == 2
    assert limits[1, 0].item() == pytest.approx(-0.39)
    assert limits[7, 1].item() == pytest.approx(0.39)
    preview = _driver((state, None), 0.39)
    torch.testing.assert_close(preview.policy.bounds, limits)
    torch.testing.assert_close(_driver((state, None)).policy.bounds, bounds)
    merge(merged, merged, [], adduction_limit=0.41)
    torch.testing.assert_close(load_policy(merged).bounds, limits)
    with pytest.raises(ValueError, match="adduction"):
        merge(fresh, merged, [], adduction_limit=0.39)


def test_merge_keeps_one_shared_trunk(tmp_path: Path, fresh: Path) -> None:
    source = fresh
    state = torch.load(source, weights_only=True, map_location="cpu")
    update, result = tmp_path / "change.pt", tmp_path / "result.pt"
    state["actor"]["option.weight"] += 0.25
    torch.save(state, update)
    merge(source, result, [("carving", update), ("720", update)])
    base = load_policy(source).actor
    merged = load_policy(result).actor
    diff = (merged.option.weight - base.option.weight).abs().amax(1)
    assert torch.nonzero(diff).ravel().tolist() == [2, 3, 15]
    original = state["reliance"]
    state["reliance"] = 0.7
    torch.save(state, update)
    with pytest.raises(ValueError, match="configuration"):
        merge(source, result, [("720", update)])
    state["reliance"] = original
    key = next(key for key in state["front"] if key.startswith("vision."))
    weight = state["front"][key]
    state["front"][key] = weight + 0.1
    torch.save(state, update)
    with pytest.raises(ValueError, match="visual"):
        merge(source, result, [("720", update)])
    state["front"][key] = weight
    state["actor"]["history.weight_ih_l0"] += 0.01
    torch.save(state, update)
    with pytest.raises(ValueError, match="Shared motor"):
        merge(source, result, [("720", update)])


@pytest.mark.parametrize("mix", [1.0, 0.6])
def test_runout_brake_survives_ground_refinement(
    tmp_path: Path, fresh: Path, mix: float
) -> None:
    from skiing.control import BRAKE
    from skiing.runout import ARC

    state = torch.load(fresh, weights_only=True, map_location="cpu")
    base = tmp_path / "turns.pt"
    state["runout"] = {"release": torch.zeros(ARC)}
    torch.save(state, base)
    fast, slow = tmp_path / "fast.pt", tmp_path / "slow.pt"
    rows = state["actor"]["option.weight"]
    rows[BRAKE] += 0.14
    torch.save(state, fast)
    rows[BRAKE] -= 0.25
    state["actor"]["option.weight"] = torch.nn.functional.pad(rows, (0, FEEDBACK))
    torch.save(state, slow)
    result = tmp_path / "merged.pt"
    with pytest.raises(ValueError, match="carving exit"):
        merge(fresh, result, [("runout-stop", fast)])
    for updates in (
        [("runout-stop", fast), ("hockey-stop", slow)],
        [("hockey-stop", slow), ("runout-stop", fast)],
    ):
        merge(base, result, updates, intent_mix=mix)
        driver = load_policy(result)
        assert driver.runout is not None
        brake = driver.actor.option.weight[BRAKE]
        original = load_policy(base).actor.option.weight[BRAKE]
        refined = load_policy(slow).actor.option.weight[BRAKE]
        torch.testing.assert_close(
            brake[:INTENT], (1 - mix) * original + mix * refined[:INTENT]
        )
        actual = brake + driver.runout["brake"]
        torch.testing.assert_close(
            actual[:INTENT], load_policy(fast).actor.option.weight[BRAKE]
        )
        assert not actual[INTENT:].any()
        transferred = tmp_path / "transfer.pt"
        merge(base, transferred, [("runout-stop", result)])
        target = load_policy(transferred)
        assert target.runout is not None
        torch.testing.assert_close(
            target.actor.option.weight[BRAKE] + target.runout["brake"], actual
        )


def test_recovery_preserves_the_shared_steering(tmp_path: Path, fresh: Path) -> None:
    from skiing.runout import ARC

    state = torch.load(fresh, weights_only=True)
    base, update, output = [tmp_path / f"{x}.pt" for x in ("turn", "land", "mixed")]
    detector = torch.randn(len(TRICKS), state["width"] + 1)
    gains = torch.randn(len(TRICKS), 32)
    steer = torch.randn(ARC + 3)
    state["runout"] = {"landing": detector, "steer": steer}
    torch.save(state, base)
    state["runout"] = {"landing": detector, "recovery": gains}
    torch.save(state, update)
    merge(base, output, [("recovery", update)])
    model = load_policy(output)
    assert model.runout is not None
    torch.testing.assert_close(model.runout["steer"], steer)
    torch.testing.assert_close(model.runout["recovery"], gains)
    with pytest.raises(ValueError, match="every jump"):
        merge(base, output, [("recovery:straight,720", update)])
    state["runout"]["recovery"] = torch.zeros_like(gains)
    torch.save(state, update)
    merged = tmp_path / "alternate.pt"
    merge(output, merged, [("recovery:straight,720", update)])
    driver = load_policy(merged)
    assert driver.runout is not None
    torch.testing.assert_close(driver.runout["steer"], steer)
    assert not driver.runout["recovery"][[0, -1]].any()
    torch.testing.assert_close(driver.runout["recovery"][1:-1], gains[1:-1])
    state["runout"]["landing"] = detector + 0.1
    torch.save(state, update)
    with pytest.raises(ValueError, match="Landing detectors"):
        merge(base, output, [("recovery", update)])


@pytest.mark.parametrize("instructor", ["h2/exit.pt"], indirect=True)
def test_landing_selection_audits_the_turn_and_restores_the_original_feedback(
    tmp_path: Path, fresh: Path, instructor: Path
) -> None:
    from skiing.training.handoff import trial

    with pytest.raises(ValueError, match="first turns"):
        trial((fresh, 0, 0, 0, 0))
    path = tmp_path / "recovery.pt"
    state = torch.load(instructor, weights_only=True, map_location="cpu")
    gains = state["runout"]["recovery"]
    gains[1] = gains[0]
    gains[0].fill_(20)
    torch.save(state, path)
    clean, margin, speed = trial((path, 0, 1, 0, 0))
    assert clean and margin > 0 and 0 < speed < 25
    assert not trial((path, 0, 0, 0, 0))[0]
    assert trial((path, 0, (instructor, 1.0), 0, 0))[0]
    assert not trial((path, 0, 0, 0, 0))[0]


@pytest.mark.parametrize("instructor", ["t2/exit.pt"], indirect=True)
def test_blended_recovery_uses_the_same_trick_and_landing_detector(
    instructor: Path,
) -> None:
    from skiing.training.handoff import response

    route = torch.load(instructor, weights_only=True, map_location="cpu")["runout"]
    detector = route["landing"]
    original = route["recovery"]
    gains = torch.zeros_like(original)
    blended = response(detector, gains, 2, (instructor, 0.25))
    torch.testing.assert_close(blended, 0.25 * original[2])
    assert not gains.any()
    with pytest.raises(ValueError, match="landing detector"):
        response(detector + 1, gains, 2, (instructor, 0.25))


@pytest.mark.parametrize("instructor", ["t2/exit.pt"], indirect=True)
def test_glide_selection_runs_before_the_stop_is_trained(
    tmp_path: Path, instructor: Path
) -> None:
    from skiing.training.handoff import trial

    path = tmp_path / "release.pt"
    state = torch.load(instructor, weights_only=True, map_location="cpu")
    state.pop("wall", None)
    for key in ("brake", "glide", "threshold", "velocity"):
        state["runout"].pop(key, None)
    torch.save(state, path)
    clean, margin, speed = trial((path, 0, 0, 0, 1), turn="glide")
    assert clean and margin > 0 and 5 < speed < 15
    del state["runout"]["release"]
    earlier = tmp_path / "turns.pt"
    torch.save(state, earlier)
    with pytest.raises(ValueError, match="edge release"):
        trial((earlier, 0, 0, 0, 1), turn="glide")


def test_partial_turn_audit_cannot_count_as_a_whole_run(jump: Rig) -> None:
    from skiing.course import course_for
    from skiing.episode import rollout
    from skiing.policy import DepthPolicy

    driver = DepthPolicy()
    with pytest.raises(ValueError, match="linked jump"):
        rollout(jump, driver, through_turn=2)
    rig = Rig("g1", course_for("g1", "big-air", complete=True))
    ep = rollout(rig, driver, trick="spread", through_turn=2)
    assert ep.scores["runout_switches"] == 2
    assert ep.scores["within_limits"] and ep.scores["landed"]
    assert not ep.scores["passed"] and ep.track.brake_tick < 0
    assert ep.scores["physics_steps"] == len(ep.poses) - 1


def test_release_keeps_turns_and_direction(tmp_path: Path, fresh: Path) -> None:
    from skiing.runout import ARC

    state = torch.load(fresh, weights_only=True)
    base, update, output = [tmp_path / f"{x}.pt" for x in ("turns", "exit", "joined")]
    turns, release = torch.randn(3, ARC + 3), torch.randn(ARC)
    state["runout"] = {"steer": turns}
    torch.save(state, base)
    state["runout"] = {"release": release, "across": torch.tensor(True)}
    torch.save(state, update)
    merge(base, output, [("release", update)])
    driver = load_policy(output)
    assert driver.runout is not None and driver.runout["across"]
    torch.testing.assert_close(driver.runout["steer"], turns)
    torch.testing.assert_close(driver.runout["release"], release)
    del state["runout"]["across"]
    torch.save(state, update)
    merge(output, base, [("release", update)])
    runout = load_policy(base).runout
    assert runout is not None and "across" not in runout


def test_speed_candidates_use_independent_readouts(tmp_path: Path, fresh: Path) -> None:
    from skiing.runout import INERTIAL
    from skiing.training.select import _driver, nearby_speeds

    with pytest.raises(ValueError, match="inertial"):
        _driver((fresh, 8.5))
    with pytest.raises(ValueError, match="inertial"):
        nearby_speeds(fresh, [0])
    model = tmp_path / "velocity.pt"
    state = torch.load(fresh, weights_only=True)
    state["runout"] = {
        "velocity": torch.randn(INERTIAL + 1),
        "threshold": torch.tensor(8.0),
    }
    torch.save(state, model)
    assert nearby_speeds(model, [-0.05, 0, 0.05]) == pytest.approx([7.95, 8.0, 8.05])
    candidates = [_driver((model, v)).policy for v in (8.5, 9.0, None)]
    for actor, expected in zip(candidates, (8.5, 9.0, 8.0), strict=True):
        assert actor.runout is not None
        assert actor.runout["threshold"].item() == expected
        torch.testing.assert_close(
            actor.runout["velocity"], state["runout"]["velocity"]
        )


def test_validation_ranks_nominal_then_disturbed_runs() -> None:
    from skiing.metrics import Metrics
    from skiing.training.select import rank

    clean: Metrics = {
        "task": "downhill",
        "mode": "downhill-left",
        "passed": True,
        "min_joint_margin_deg": 4.0,
        "strength": 0.0,
    }
    perturbed: Metrics = {**clean, "strength": 0.6}
    miss: Metrics = {**clean, "passed": False}
    assert rank([clean, perturbed]) > rank([clean])
    assert rank([clean]) > rank([miss, perturbed, perturbed])
    approach: Metrics = {**clean, "launch_offset_m": -1.2}
    assert rank([clean, approach]) > rank([clean])
    assert rank([clean]) > rank([miss, approach, approach])
    transition: Metrics = {**clean, "outside_load_pct": 59, "weakest_apex_pct": 8}
    supported: Metrics = {**transition, "weakest_apex_pct": 52}
    assert rank([supported]) > rank([transition])


def test_brake_selection_checks_normal_request_before_varied_timing() -> None:
    from skiing.control import STOP_TICK
    from skiing.metrics import Metrics
    from skiing.training.select import rank

    stop: Metrics = {
        "task": "hockey-stop",
        "mode": "hockey-stop-left",
        "passed": True,
        "min_joint_margin_deg": 2.0,
        "strength": 0.0,
        "decision_tick": STOP_TICK,
    }
    early: Metrics = {**stop, "decision_tick": STOP_TICK - 5}
    late: Metrics = {**stop, "decision_tick": STOP_TICK + 5}
    assert rank([stop, early]) > rank([stop]) > rank([early, late])


@pytest.mark.parametrize("interval", ["touchdown_to_carve_s", "glide_before_brake_s"])
def test_runout_selection_uses_both_transitions(interval: str) -> None:
    from skiing.metrics import Metrics
    from skiing.training.select import rank, runout_rank

    run: Metrics = {
        "task": "big-air",
        "mode": "720",
        "passed": True,
        "min_joint_margin_deg": 2.0,
        "strength": 0.0,
        "touchdown_to_carve_s": 1.0,
        "glide_before_brake_s": 1.0,
    }
    slow: Metrics = {**run, interval: 2.3}
    rushed: Metrics = {**run, interval: 0.3}
    assert rank([run]) > rank([{**run, interval: 1.25}]) > rank([slow])
    assert rank([run]) > rank([rushed])
    assert rank([slow]) > rank([{**run, "passed": False}])
    repeat: Metrics = {**run, "strength": 0.01}
    assert runout_rank([slow, repeat]) > runout_rank([run, {**repeat, "passed": False}])
    assert runout_rank([slow]) > runout_rank([repeat, repeat])


def test_encoder_order_and_bounds_are_checked(tmp_path: Path, fresh: Path) -> None:
    path = tmp_path / "bad.pt"
    state = torch.load(fresh, weights_only=True, map_location="cpu")
    state["encoders"] = tuple(reversed(state["motors"]))
    torch.save(state, path)
    with pytest.raises(ValueError, match="Encoder order"):
        load_policy(path)
    state["encoders"] = state["motors"]
    state["bounds"] = torch.zeros((MOTORS, 2))
    torch.save(state, path)
    with pytest.raises(ValueError, match="bounds"):
        load_policy(path)


@pytest.mark.parametrize(("edge", "threshold"), [(0.85, 0.61), (0.42, 0.14)])
def test_pressure_at_each_apex_matters(edge: float, threshold: float) -> None:
    # Five equally hard turns, with a brief low-load transition on each side.
    curve = torch.linspace(0, torch.pi, 46).sin() * edge
    curve[0] = curve[-1] = 0.01
    signs = torch.tensor([1, -1, 1, -1, 1])
    bank = (signs[:, None] * curve).reshape(-1, 1).expand(-1, 3)
    fraction = torch.full_like(bank, 0.8)
    high = bank.abs() >= threshold
    fraction[2 * len(curve) : 3 * len(curve), 1] = 0.28
    fraction[~high[:, 2], 2] = 0.1
    loss, weak, apices = pressure_loss(bank, fraction, high, True)
    assert loss[0] == 0 and loss[2] == 0 and loss[1] > 0
    torch.testing.assert_close(weak, torch.tensor([0.80, 0.28, 0.80]))
    torch.testing.assert_close(apices, torch.tensor([0.8, 0.696, 0.8]))
    no_turns, _, missing = pressure_loss(bank, fraction, torch.zeros_like(high), True)
    assert (no_turns > 0).all() and not missing.any()


def test_feedback_zero_initialization_and_merge(tmp_path: Path, fresh: Path) -> None:
    base = fresh
    extended = tmp_path / "extended.pt"
    result = tmp_path / "result.pt"
    state = torch.load(base, weights_only=True)
    rows = state["actor"]["option.weight"]
    state["actor"]["option.weight"] = torch.nn.functional.pad(rows, (0, FEEDBACK))
    torch.save(state, extended)

    recordings = torch.randn(4, 24, READINGS)
    mode = torch.tensor([2, 3, 4, 15])[:, None].expand(4, 24)
    baseline, _ = load_policy(base).actor(recordings, mode)
    output, _ = load_policy(extended).actor(recordings, mode)
    torch.testing.assert_close(output, baseline, rtol=0, atol=0)
    state["actor"]["option.weight"][2, INTENT:] = 0.01
    torch.save(state, extended)

    merge(base, result, [("carving", extended)])
    output, _ = load_policy(result).actor(recordings, mode)
    # Both directions share the canonical row. The other intents are unchanged.
    assert ((output[:2] - baseline[:2]).abs().amax((1, 2)) > 0.001).all()
    torch.testing.assert_close(output[2:], baseline[2:], rtol=0, atol=0)
    torch.testing.assert_close(output[..., 15:], baseline[..., 15:], rtol=0, atol=0)
    merge(result, result, [("carving", base)])
    output, _ = load_policy(result).actor(recordings, mode)
    torch.testing.assert_close(output, baseline, rtol=0, atol=0)


def test_symmetric_correction_reflects_the_physical_signs() -> None:
    from skiing.training.optimize import symmetric_feedback

    gains = symmetric_feedback(torch.randn(4, 256, FEEDBACK))
    torch.testing.assert_close(symmetric_feedback(gains), gains)
    table = gains.unflatten(-1, (8, 15))
    # A lateral acceleration pushes the knees in opposite flexion directions
    # while both ankle rolls respond with the same sign.
    torch.testing.assert_close(table[..., 5, 3], -table[..., 5, 9])
    torch.testing.assert_close(table[..., 5, 5], table[..., 5, 11])
    assert not table[..., 5, 14].count_nonzero()
    # Pitch rate affects both knee targets equally.
    torch.testing.assert_close(table[..., 3, 3], table[..., 3, 9])
    assert not table[..., 3, 13].count_nonzero()


def test_arm_feedback_preserves_leg_commands_and_merges_both_ways(
    tmp_path: Path,
    fresh: Path,
) -> None:
    from skiing.motor import ARM_FEEDBACK

    base = fresh
    state = torch.load(base, weights_only=True)
    rows = state["actor"]["option.weight"]
    extended = tmp_path / "arms.pt"
    result = tmp_path / "result.pt"
    table = torch.nn.functional.pad(rows, (0, FEEDBACK + ARM_FEEDBACK))
    state["actor"]["option.weight"] = table
    table[4, INTENT + FEEDBACK :] = 0.02
    torch.save(state, extended)
    merge(base, result, [("slalom", extended)])
    packets = torch.randn(3, 12, READINGS)
    mode = torch.tensor([4, 5, 6])[:, None].expand(3, 12)
    baseline, _ = load_policy(base).actor(packets, mode)
    changed, _ = load_policy(result).actor(packets, mode)
    torch.testing.assert_close(changed[:, :, :15], baseline[:, :, :15], rtol=0, atol=0)
    assert (
        (changed[:2, :, 15:] - baseline[:2, :, 15:]).abs().amax((1, 2)) > 0.001
    ).all()
    torch.testing.assert_close(changed[2], baseline[2], rtol=0, atol=0)
    merge(result, result, [("slalom", base)])
    restored, _ = load_policy(result).actor(packets, mode)
    torch.testing.assert_close(restored, baseline, rtol=0, atol=0)


def test_tracking_feedback_uses_measured_joint_error(
    tmp_path: Path, fresh: Path
) -> None:
    from skiing.motor import TRACKING, TRACKING_GAINS

    base = fresh
    path = tmp_path / "tracking.pt"
    state = torch.load(base, weights_only=True)
    rows = state["actor"]["option.weight"]
    table = torch.nn.functional.pad(rows, (0, TRACKING + TRACKING_GAINS - rows.size(1)))
    state["actor"]["option.weight"] = table
    table[2, TRACKING + 3 * 15 + 3] = 0.10
    torch.save(state, path)
    actor = load_policy(path).actor
    readings = torch.zeros(4, 3, READINGS)
    mode = torch.tensor([2, 3, 4, 15])[:, None].expand(4, 3)
    # Left and right carving share gains. Flex the same anatomical knee
    # in the mirrored frame, then let the encoder catch up to its target.
    readings[:, :, -MOTORS + 3] = 0.10
    readings[:, :, -MOTORS + 9] = 0.10
    readings[:, 1, MOTORS + 3] = readings[:, 1, MOTORS + 9] = 1.0
    readings[:, 2, 3] = readings[:, 2, 9] = 0.10
    expected, _ = load_policy(base).actor(readings, mode)
    predicted, _ = actor(readings, mode)
    delta = predicted - expected
    assert delta[0, 0, 3] > delta[0, 1, 3] > 0
    torch.testing.assert_close(delta[0, :, 3], delta[1, :, 9])
    assert not delta[2:].count_nonzero()
    assert not delta[:, :, 15:].count_nonzero()
    assert not delta[:, 2].count_nonzero()


def test_timing_matches_shallow_turn_and_rejects_drag() -> None:
    from skiing.training.objective import plant_timing

    # +/- 0.12 rad after six samples, +/- 0.24 after twelve.
    edge = (torch.arange(60) - 25) * 0.02
    side = torch.stack((edge, -edge), 1)[:, None, :].expand(60, 6, 2)
    tips = torch.zeros(60, 6, 6)
    tips[..., 2:4] = 0.25
    tips[..., 4:] = 0.05
    tips[:, 4, 0] = -0.5
    tips[:, 5, 2] = 0
    load = torch.zeros_like(side)
    load[25:36, 0, 0] = 5
    load[25:37, 1, 0] = 5
    load[25:27, 2, 1] = 5
    load[36:38, 3, 0] = 5
    load[25:27, 4:, 0] = 5
    active = torch.ones(60, 6, dtype=torch.bool)
    loss, taps = plant_timing(side, load, tips, active, 1)
    assert taps[0, 0] == 1 and taps.sum() == 1
    assert (loss[1:] > loss[0]).all()
    active[25:] = False
    _, taps = plant_timing(side, load, tips, active, 1)
    assert not taps.count_nonzero()


def test_mogul_travel_excludes_approach_and_retired_worlds() -> None:
    from skiing.training.objective import knee_travel

    row = torch.tensor([0, 1, 1, 1, 2, 2, 3, 10])[:, None].expand(-1, 2)
    knee = torch.tensor([1.8, 0.93, 1.04, 0.7, 1.2, 0.82, 1.0, 0.0])
    active = torch.ones_like(row, dtype=torch.bool)
    active[3:, 1] = False
    travel = knee_travel(row, knee[:, None].expand_as(row), active)
    torch.testing.assert_close(travel[:2], torch.tensor([[0.34, 0.11], [0.38, 0.0]]))
    assert travel.shape == (9, 2) and not travel[2:].any()


def test_mogul_reach_scores_the_missing_hand() -> None:
    from skiing.training.objective import plant_timing

    edge = torch.sin((torch.arange(120) - 25) * (torch.pi / 50)) * 0.5
    side = torch.stack((edge, -edge), 1)[:, None, :].expand(120, 2, 2)
    tips = torch.zeros(120, 2, 6)
    tips[..., 2:4] = 0.28
    tips[:, 0, 5] = 0.05
    tips[:, 1, 5] = 0.19
    load = torch.zeros_like(side)
    load[25:28, :, 0] = 6
    active = torch.ones(120, 2, dtype=torch.bool)
    loss, taps = plant_timing(side, load, tips, active, 1, bilateral=True)
    assert taps.tolist() == [[1, 0], [1, 0]]
    assert loss[0] < loss[1]


def test_stance_feedback_anticipates_hip_motion(tmp_path: Path, fresh: Path) -> None:
    from skiing.motor import STANCE, STANCE_GAINS

    base = fresh
    state = torch.load(base, weights_only=True)
    rows = state["actor"]["option.weight"]
    table = torch.nn.functional.pad(rows, (0, STANCE + STANCE_GAINS - rows.size(1)))
    state["actor"]["option.weight"] = table
    # Route the measured left hip excursion to the hip roll target.
    table[2, STANCE + 5 * 15 + 1] = 0.2
    path = tmp_path / "stance.pt"
    torch.save(state, path)
    readings = torch.zeros(3, 3, READINGS)
    readings[:, 1, MOTORS + 1] = 1.0
    readings[:, 1, MOTORS + 7] = -1.0
    readings[:, 2, MOTORS + 1] = -1.0
    readings[:, 2, MOTORS + 7] = 1.0
    mode = torch.tensor([2, 3, 4])[:, None].expand(-1, 3)
    baseline, _ = load_policy(base).actor(readings, mode)
    changed, _ = load_policy(path).actor(readings, mode)
    difference = changed - baseline
    assert difference[0, 1, 1] > 0
    torch.testing.assert_close(difference[1, 1, 7], -difference[0, 1, 1])
    assert difference.count_nonzero() == 4


def test_sustained_carving_needs_three_loaded_arcs_on_both_edges() -> None:
    from skiing.training.objective import sustained_load

    signs = torch.tensor([1, -1, 1, -1, 1, -1]).repeat_interleave(21)
    bank = signs[:, None].repeat(1, 5) * 0.75
    pressure = torch.full_like(bank, 0.75)
    loaded = torch.ones_like(bank, dtype=torch.bool)
    bank[-21:, 1] = -0.59
    pressure[-21:, 2] = 0.46
    loaded[-21:, 3] = False
    bank[:, 4] = bank[:, 4].abs()
    loss = sustained_load(bank, pressure, loaded)
    assert loss[0] == 0 and (loss[1:] > 0).all()
    assert loss[1] < loss[3] < loss[4]
    torch.testing.assert_close(loss, sustained_load(-bank, pressure, loaded))


def test_surface_calibration_is_per_intent_and_uses_only_memory(
    tmp_path: Path, fresh: Path
) -> None:
    from skiing.motor import ADAPTIVE, DECODER, adaptive_width

    source = fresh
    state = torch.load(source, weights_only=True)
    rows = state["actor"]["option.weight"]
    width = state["width"]
    table = torch.nn.functional.pad(rows, (0, adaptive_width(width) - rows.size(1)))
    state["actor"]["option.weight"] = table
    table[2, ADAPTIVE + 1] = 0.4
    table[2, DECODER] = 0.25
    path = tmp_path / "adaptive.pt"
    torch.save(state, path)
    actor = load_policy(path).actor
    original = load_policy(source).actor
    data = torch.randn(3, 12, READINGS)
    modes = torch.tensor([2, 3, 10])[:, None].expand(-1, 12)
    with torch.inference_mode():
        base, prior = original(data, modes)
        actual, hidden = actor(data, modes)
        torch.testing.assert_close(prior, hidden)
        torch.testing.assert_close(actual[2], base[2])
        assert not torch.equal(actual[:2], base[:2])
        expected = hidden[0, 0, 0] * 0.1 * actor.scale[1]
        torch.testing.assert_close(actual[0, -1, 1] - base[0, -1, 1], expected)
        # Batch and live inference use the same causal readout.
        head, memory = actor(data[:, :8], modes[:, :8])
        tail, _ = actor(data[:, 8:], modes[:, 8:], memory)
        torch.testing.assert_close(torch.cat([head, tail], dim=1), actual)
        full = tmp_path / "full.pt"
        merge(source, full, [("carving", path)])
        merged = load_policy(full).actor
        torch.testing.assert_close(merged(data, modes)[0], actual)


def test_expert_space_preserves_the_boot_and_reflects_both_arms(carving: Rig) -> None:
    from skiing.control import BASE
    from skiing.training.coach import WITH_WRISTS, Mapping

    motor = Mapping(carving.body, torch.tensor(carving.bounds), "cpu")
    signal = 0.015 * torch.randn(21, WITH_WRISTS)
    left = motor.map(signal)
    right = motor.map(signal * motor.symmetry)
    for indices, other, signs in (
        (slice(0, 6), slice(6, 12), [1, -1, -1, 1, 1, -1]),
        (slice(15, 22), slice(22, 29), [1, -1, -1, 1, -1, 1, -1]),
    ):
        torch.testing.assert_close(
            right[:, indices], left[:, other] * torch.tensor(signs)
        )
    ankle = [4, 5, 10, 11]
    torch.testing.assert_close(
        left[:, ankle], left.new_tensor(BASE)[ankle].expand(len(left), -1)
    )


def test_turn_clearance_includes_parallel_skis_and_segment_ends() -> None:
    from skiing.training.steer import clearance_cost, segment_distance

    axes = torch.tensor([[1.0, 0, 0]]).expand(4, -1)
    shafts = torch.tensor([[0.0, 0, 1], [0, 0, 1], [1, 0, 0], [-1, 0, 0]])
    offset = torch.tensor([[0.5, 0.1, 0.4], [1.02, 0, 1.4], [0, 0.2, 0], [2, 0, 0]])
    gap = segment_distance(offset, axes, shafts, 1.0)
    torch.testing.assert_close(gap, torch.tensor([0.1, 0.5, 0.2, 1.28]))

    bindings = torch.tensor([[[0.0, 0.12, 0], [0, -0.12, 0]]]).repeat(3, 1, 1)
    tips = torch.tensor([[[0.0, 0.35, 0], [0, -0.35, 0]]]).repeat(3, 1, 1)
    tips[1, 0, 1] = -0.11  # Left pole catches the opposite ski.
    bindings[2, 0, 1] = -0.04
    loss = clearance_cost(
        bindings, axes[0].expand_as(tips), tips, shafts[0].expand_as(tips), 0.8
    )
    assert loss[0] == 0
    assert loss[1] > 0 and loss[2] > 0


def test_stop_request_preserves_the_running_recurrent_state(fresh: Path) -> None:
    from skiing.control import BASE, BRAKE, WAIT

    driver = load_policy(fresh, count=2)
    rest = torch.tensor([[0.0, 0.0, 9.81]]).expand(2, -1)
    driver.reset(rest, torch.tensor([0, 1]), coast=True)
    q = torch.tensor(BASE).expand(2, -1)
    for _ in range(14):
        driver.step(q, torch.zeros_like(q), torch.zeros_like(rest), rest, None)
    assert driver.ctrl.mode.tolist() == [WAIT, WAIT]
    memory = driver.ctrl.memory.clone()
    driver.request_stop()
    torch.testing.assert_close(driver.ctrl.memory, memory)
    assert driver.committed.tolist() == [14, 14]
    assert driver.ctrl.mode.tolist() == [BRAKE, BRAKE + 1]
    target = driver.step(q, torch.zeros_like(q), torch.zeros_like(rest), rest, None)
    assert not torch.equal(target, q)
    assert not torch.equal(driver.ctrl.memory, memory)
