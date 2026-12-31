"""Exercise the post-landing motor using only freshly generated sensor packets."""

from pathlib import Path

import pytest
import torch

from skiing.cli import ROBOTS
from skiing.control import AERIAL, BRAKE, CARVE, INTENT_CODE, LEAN, MOTORS, TRICKS
from skiing.finish import EDGE, GLIDE, RELEASE, SENSORS, RunoutHead, transition_features
from skiing.motor import INTENT
from skiing.policy import MODELS, Policy, load_policy
from skiing.runout import ARC, INERTIAL
from skiing.training.finish import Demonstrations, decoder, discriminate, glide_decoder
from skiing.training.merge import merge
from skiing.training.perceive import initial_weights
from skiing.vision import Perception


@pytest.mark.parametrize("robot", ROBOTS)
def test_bundled_policy_uses_learned_exits(robot: str) -> None:
    policy = load_policy(MODELS / f"{robot}.pt")
    assert policy.body.name == robot
    assert isinstance(policy.actor.runout, RunoutHead)
    policy.reset(torch.tensor([[0.0, 0.0, 9.81]]))
    assert policy.steering is None and policy.finish is not None
    for route in (policy.runout, policy.wall_weights):
        assert route is not None
        assert {
            "joints",
            "transition",
            "balance",
            "glide_limit",
            "brake",
        } <= route.keys()
        assert (
            not {"recovery", "steer", "glide", "release", "onset", "across"}
            & route.keys()
        )


def test_decoder_identifies_independent_joint_memory() -> None:
    g = torch.Generator().manual_seed(3)
    readings = torch.randn(512, 10, generator=g)
    readings[:, 1] = readings[:, 0]
    last = torch.randn(512, MOTORS, generator=g)
    last[:, 4] = 0  # Rigid boot.
    lag = torch.linspace(0.0, 0.9, MOTORS)
    target = readings @ torch.randn(10, MOTORS, generator=g) + last * lag + 0.25
    weights = decoder(readings[:384], last[:384], target[:384])
    predicted = readings[384:] @ weights[:-2] + last[384:] * weights[-2] + weights[-1]
    torch.testing.assert_close(predicted, target[384:], atol=2e-6, rtol=1e-5)
    assert weights[-2].abs().max() < 1


def test_saturated_glide_does_not_bias_small_movements() -> None:
    g = torch.Generator().manual_seed(43)
    x = torch.randn(512, 5, generator=g)
    prior = torch.randn(512, MOTORS, generator=g)
    x[::5, 0] *= 12
    target = torch.zeros_like(prior)
    target[:, 0] = (0.04 * x[:, 0]).clamp(-0.13, 0.13)
    weights, limit = glide_decoder(x, prior, target)
    assert limit.item() == pytest.approx(0.13)
    assert weights[0, 0].item() == pytest.approx(0.04)
    assert weights[1:].abs().max() < 1e-6
    with pytest.raises(RuntimeError, match="unsaturated"):
        glide_decoder(x, prior, torch.full_like(target, 0.13))
    with pytest.raises(RuntimeError, match="glide demonstrations"):
        glide_decoder(x[:0], prior[:0], target[:0])


def test_edge_choice_can_distinguish_earlier_gru_history() -> None:
    memory = torch.ones(64, 32)
    memory[::2] *= -1
    impulse = torch.zeros(64, INERTIAL)
    labels = torch.arange(64) % 2
    x = transition_features(memory, impulse)
    weights = discriminate(x, labels, 2)
    assert weights.isfinite().all()
    assert torch.equal((x @ weights[:-1] + weights[-1]).argmax(1), labels)
    with pytest.raises(RuntimeError, match="edge action"):
        discriminate(x, labels, 3)


def test_landing_selection_reuses_only_fitted_responses(
    pytestconfig: pytest.Config, tmp_path: Path
) -> None:
    from skiing.training.select import match_landings

    root = pytestconfig.getoption("--training-dir")
    path = root / "h2/speed.pt" if root else MODELS / "h2.pt"
    source = torch.load(path, weights_only=True, map_location="cpu")
    (winner,) = match_landings([path], tmp_path, 1, 95543)
    result = torch.load(winner, weights_only=True, map_location="cpu")
    before = source["runout"].pop("joints")
    after = result["runout"].pop("joints")
    n = len(TRICKS)
    for row in after[:n]:
        assert any(torch.equal(row, trained) for trained in before[:n])
    assert torch.equal(before[n:], after[n:])
    for key in ("runout", "actor", "front"):
        torch.testing.assert_close(source[key], result[key], atol=0, rtol=0)


def replay(
    policy: Policy,
    seed: int,
    lessons: Demonstrations | None = None,
    *,
    idle: bool = False,
) -> torch.Tensor:
    """A loaded landing, alternating body rates, then a quiet glide."""
    n = policy.count
    device = policy.device
    g = torch.Generator(device=device).manual_seed(seed)
    rest = policy.actor.base.new_tensor([[0.0, 0.0, 9.81]])
    policy.reset(rest.repeat(n, 1), coast=True)
    policy.jump.copy_(torch.arange(n, device=device) % len(TRICKS))
    policy.ctrl.mode.copy_(AERIAL + policy.jump)
    retired = torch.zeros(n, dtype=torch.bool, device=device)
    if lessons is not None:
        lessons.reset(policy)
    targets = []
    for tick in range(230):
        q = policy.actor.base + 0.012 * torch.randn(
            n, MOTORS, generator=g, device=device
        )
        dq = 0.16 * torch.randn(n, MOTORS, generator=g, device=device)
        gyro = 0.012 * torch.randn(n, 3, generator=g, device=device)
        accel = 0.11 * torch.randn(n, 3, generator=g, device=device)
        accel[:, 2] += 19 if tick < 17 else 9.81
        if not idle and 17 <= tick < 136:
            gyro[:, 2] += 1.85 if tick // 34 % 2 == 0 else -1.85
        targets.append(policy.step(q, dq, gyro, accel, None))
        if lessons is not None:
            lessons.observe(policy, retired)
    if lessons is not None:
        lessons.end()
    return torch.stack(targets)


@pytest.mark.parametrize(
    ("device", "count"),
    [
        ("cpu", 64),
        pytest.param(
            "cuda:0",
            4096,
            marks=[
                pytest.mark.gpu,
                pytest.mark.skipif(
                    not torch.cuda.is_available(), reason="CUDA required"
                ),
            ],
        ),
    ],
)
@torch.inference_mode()
def test_learned_runout_needs_no_instructor_at_inference(
    tmp_path: Path, device: str, count: int
) -> None:
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(377)
        bounds = torch.tensor([[-2.0, 2.0]] * MOTORS)
        state = initial_weights(bounds, Perception())
        width = state["width"]
        assert isinstance(width, int)
        detector = torch.zeros(len(TRICKS), width + 1)
        detector[:, -1] = 1
        route = {
            "landing": detector,
            "recovery": torch.randn(len(TRICKS), 32) * 0.12,
            "onset": torch.tensor(12.0),
            "steer": torch.nn.functional.pad(torch.randn(2, ARC) * 0.1, (0, 3)),
            "release": torch.randn(ARC) * 0.1,
            "glide": torch.randn(16) * 0.1,
            "across": torch.tensor(True),
            "brake": torch.zeros(INTENT),
            "threshold": torch.tensor(-1.0),
            "velocity": torch.zeros(INERTIAL + 1),
        }
    start, fitted, final = (
        tmp_path / name for name in ("start.pt", "fit.pt", "final.pt")
    )
    torch.save(dict(state, runout=route), start)
    teacher = load_policy(start, count, device)
    assert teacher.runout is not None
    lessons = Demonstrations(teacher.runout, wall=False)
    replay(teacher, 1, lessons)
    learned = lessons.fit()
    expected = replay(teacher, 2)
    assert all(weight.isfinite().all() for weight in learned.values())
    code = teacher.actor.option.weight[CARVE, :INTENT_CODE]
    with pytest.raises(ValueError, match="joints"):
        RunoutHead(dict(learned, joints=learned["joints"][:, :-1]), carve_code=code)
    with pytest.raises(ValueError, match="glide limit"):
        RunoutHead(dict(learned, glide_limit=-learned["glide_limit"]), carve_code=code)
    # Exercise the real export path. The two sets of exit weights have
    # different numbers of edge choices and share one recurrent motor.
    wall = dict(learned, limits=bounds, steer=route["steer"][0])
    wall["glide_limit"] = 0.5 * learned["glide_limit"]
    wall["projection"] = wall["projection"][: EDGE + 2]
    wall["switch"] = wall["switch"][: EDGE + 2]
    wall["transition"] = wall["transition"][:, :2]
    torch.save(dict(state, runout=route | learned, wall=wall), fitted)
    merge(fitted, final, [("halfpipe", fitted)])
    student = load_policy(final, count, device)
    for group in (student.runout, student.wall_weights):
        assert group is not None
        assert (
            not {"recovery", "steer", "onset", "release", "glide", "across"}
            & group.keys()
        )
    output = replay(student, 2)
    assert student.steering is None and student.finish is not None
    assert isinstance(student.actor.runout, RunoutHead)
    assert (student.finish.token == GLIDE).all()
    assert (output - expected).abs().mean() < 1e-4
    assert (output[:, :, 4:12:6] == -LEAN).all()
    assert not output[:, :, 5:12:6].any()
    if device == "cpu":
        # Merging a new ground turn must preserve the history seen by both
        # learned exit decoders, even when the two turns share a mode.
        ground, combined = tmp_path / "ground.pt", tmp_path / "combined.pt"
        transfer = torch.load(fitted, map_location="cpu", weights_only=True)
        transfer["actor"]["option.weight"][CARVE, :INTENT_CODE] += 1.0
        torch.save(transfer, ground)
        merge(fitted, combined, [("ground", ground)])
        updated = load_policy(combined, count, device)
        torch.testing.assert_close(replay(updated, 2), output, atol=0, rtol=0)
        torch.testing.assert_close(
            updated.ctrl.memory, student.ctrl.memory, atol=0, rtol=0
        )
        assert updated.finish is not None
        updated.finish.active.fill_(True)
        updated.finish.surface[::2] = 1
        updated.finish.active[0] = False
        packets = updated.ctrl.packet[:, None]
        carving = torch.full((count, 1), CARVE)
        old, memory = student.actor(packets, carving, runout=updated.finish)
        new, changed = updated.actor(packets, carving, runout=updated.finish)
        assert not torch.equal(memory[:, 0], changed[:, 0])
        assert not torch.equal(old[0], new[0])
        torch.testing.assert_close(memory[:, 1:], changed[:, 1:], atol=0, rtol=0)
        torch.testing.assert_close(old[1:], new[1:], atol=0, rtol=0)
    assert student.runout is not None
    student.runout["threshold"] = torch.tensor(1.0, device=device)
    replay(student, 3)
    assert (student.brake_tick >= 0).all() and (student.ctrl.mode == BRAKE).all()
    replay(student, 3, idle=True)
    assert (student.finish.token == EDGE).all()
    assert (student.brake_tick < 0).all()
    assert student.actor.runout is not None
    # The padding on the shorter wall exit must not introduce phantom choices.
    head = student.actor.runout
    x = torch.zeros(3, SENSORS, device=device)
    x[:, 0] = 1e4
    response = head(
        x,
        student.ctrl.memory[0, :3],
        torch.zeros(3, MOTORS, device=device),
        torch.tensor([len(TRICKS) + 1, len(TRICKS) + 1, len(TRICKS)], device=device),
        torch.tensor([0, 1, 0], device=device),
    )
    torch.testing.assert_close(response[:2].abs().amax(1), head.glide_limit)
    assert response[2].abs().max() > head.glide_limit.max()
    surface = torch.ones(student.count, dtype=torch.long, device=device)
    choice = head.next_edge(student.ctrl.memory[0], student.finish.impulse, surface)
    assert ((choice == RELEASE) | (choice == EDGE + 1)).all()


def test_recovery_blend_keeps_the_original_motor_for_other_trials(
    pytestconfig: pytest.Config, tmp_path: Path
) -> None:
    from skiing.training.select import _driver, _recovery_trial, trial

    root = pytestconfig.getoption("--training-dir")
    path = root / "g1-base.pt" if root else MODELS / "g1.pt"
    state = torch.load(path, weights_only=True, map_location="cpu")
    learned = state["runout"]["joints"]
    alt = next(
        i for i in range(1, len(TRICKS)) if not torch.equal(learned[0], learned[i])
    )
    speed = float(state["runout"]["threshold"])
    candidate = (path, speed)
    mixed = _recovery_trial((candidate, (0, alt, 0.25), 17, 0.0, True))
    head = _driver(candidate).policy.actor.runout
    assert head is not None and torch.equal(head.joints[0], learned)
    learned[0].lerp_(learned[alt], 0.25)
    check = tmp_path / "mixed.pt"
    torch.save(state, check)
    assert mixed == trial(((check, speed), TRICKS[0], 0.0, 17, 20, 0.0, True, None))
