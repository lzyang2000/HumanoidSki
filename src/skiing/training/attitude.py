"""Calibrate integration drift after two wall hits on paired inertial histories."""

import argparse
from pathlib import Path

import torch
from mjlab.utils.lab_api.math import quat_conjugate, quat_mul

from skiing.course import course_for
from skiing.policy import Policy, load_policy
from skiing.runout import slope_frame
from skiing.sim.batch import Batch
from skiing.training.rider import ridge
from skiing.training.runout import explore_walls


def examples(
    rig: Batch, actor: Policy, seed: int, strength: float, transition: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Label the IMU error at the handoff using the simulated pelvis orientation."""
    n = rig.num_envs
    ids = torch.arange(n, device=rig.device)
    rig.reset(seed, strength, paired=n // 4)
    actor.reset(rig.rest, right=ids % 2)
    wall = actor.wall
    if wall is None or "choice" not in wall.weights:
        raise ValueError("Fit the wall gestures first")
    explore_walls(actor, ids // (n // 4))
    for tick in range(transition):
        frame = rig.capture() if tick % 2 == 0 else None
        rig.move(actor.step(*rig.sensors(), frame))
    estimate = slope_frame(actor.start, actor.ctrl.quat)
    data = rig.sim.data
    # On T2 the free joint belongs to the trunk, above the waist chain.
    model = rig.host.model
    pelvis = model.body_parentid[model.jnt_bodyid[rig.host.joint[0]]]
    actual = data.xquat[:, pelvis]
    sensors = rig.sensors()
    frame = rig.capture() if transition % 2 == 0 else None
    actor.step(*sensors, frame)
    x = torch.cat((estimate[:, 1:], wall.observation), 1)
    good = (
        (actor.carve_tick == transition)
        & (wall.tricks >= 0).all(1)
        & (rig.gap() > 0.02)
        & (data.qvel[:, 0] > 7)
        & x.isfinite().all(1)
        & actual.isfinite().all(1)
    )
    # The original steering gains were learned with the mean error of the
    # first demonstration. Estimate this intercept on the nominal lines.
    anchor = (ids < n // 4) & (ids % 8 < 2)
    group = torch.stack((wall.right, anchor), 1)
    print("aligned exits", good.view(4, -1).sum(1).tolist(), flush=True)
    return x[good].cpu(), estimate[good].cpu(), actual[good].cpu(), group[good].cpu()


def calibration(
    x: torch.Tensor,
    estimated: torch.Tensor,
    actual: torch.Tensor,
    group: torch.Tensor,
    regularization: float,
) -> dict[str, torch.Tensor]:
    """Fit a small quaternion correction from the measured orientation and sensors."""

    right, anchor = group.T
    error = quat_mul(quat_conjugate(actual), estimated)
    error = torch.where(error[:, :1] < 0, -error, error)
    intercept = []
    for side in (False, True):
        selected = anchor & (right == side)
        if not selected.any():
            raise ValueError("Missing a nominal IMU calibration")
        intercept.append(error[selected].mean(0))
    baseline = torch.nn.functional.normalize(torch.stack(intercept), dim=1)[
        right.long()
    ]
    delta = quat_mul(quat_conjugate(error), baseline)[:, 1:]
    use = delta.norm(dim=1) < 0.13
    x, delta = x[use], delta[use]
    if len(x) <= x.size(1):
        raise ValueError("Not enough valid wall exits for inertial calibration")
    mean, scale = x.mean(0), x.std(0).clamp_min(0.002)
    design = torch.nn.functional.pad(
        ((x - mean) / scale).clamp(-3, 3), (0, 1), value=1.0
    )
    coeff = ridge(design, delta, len(x) * regularization)
    print(
        "inertial residual (deg)",
        float(2 * (design @ coeff - delta).norm(dim=1).rad2deg().mean()),
        flush=True,
    )
    return {"offset_mean": mean, "offset_scale": scale, "offset": coeff}


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--envs", type=int, default=4096)
    parser.add_argument("--transition", type=int, default=293)
    parser.add_argument("--strength", type=float, default=0.004)
    parser.add_argument("--seed", type=int, default=414501)
    parser.add_argument("--regularization", type=float, default=0.002)
    a = parser.parse_args()
    if (
        a.envs < 256
        or a.envs % 32
        or a.transition <= 0
        or not 0 < a.strength <= 1
        or a.regularization <= 0
    ):
        parser.error(
            "Use blocks of 32 launches with bounded noise and positive ridge regularization"
        )
    torch.set_num_threads(1)
    actor = load_policy(a.input, a.envs, "cuda:0")
    rig = Batch(
        actor.body.name,
        course_for(actor.body.name, "halfpipe"),
        a.envs,
        actor.device,
        ls_iterations=160,
    )
    x, est, actual, group = examples(rig, actor, a.seed, a.strength, a.transition)
    weights = torch.load(a.input, map_location="cpu", weights_only=True)
    weights["wall"].update(calibration(x, est, actual, group, a.regularization))
    a.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(weights, a.output)


if __name__ == "__main__":
    main()
