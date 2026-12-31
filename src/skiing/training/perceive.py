"""Train terrain recognition on the actual camera and startup IMU from scratch."""

import argparse
import gc
import math
from pathlib import Path

import torch
import torch.nn.functional as F

from skiing.body import Body, motor_names
from skiing.control import CONTROL_DT, JOINT_NAMES, NAMES, STYLES, WAIST
from skiing.course import course_for
from skiing.motor import DirectMotor
from skiing.policy import CAMERA_SHAPE, STYLE_TICK
from skiing.sim.batch import Batch
from skiing.training.calibrate import launch
from skiing.vision import Perception, image_features


@torch.no_grad()
def record(
    robot: str, count: int, seed: int, device: str
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    motion = []
    appearance = []
    body = Body(robot, device)
    scale = {"g1": 1.0, "t2": 1.12, "h2": 1.36}[robot]
    for i, name in enumerate(STYLES):
        rig = Batch(robot, course_for(robot, name), count, device)
        limits = rig.bounds.clone()
        for j, level in enumerate((0.08, 1.0, 2.0)):
            rig.reset(
                seed + i * 37 + j,
                level,
                position=2.6 if rig.jump else 0.14,
                speed=0.034,
            )
            gyro_acc = []
            previous = None
            n = 42 if rig.jump else 14 if name == "moguls" else 8
            for t in range(n):
                if t % 2 == 0:
                    z = rig.capture()
                    features = image_features(z / scale)
                    if t >= 4 and previous is not None:
                        x = rig.sim.data.qpos[:, 0]
                        label = torch.zeros_like(x)
                        phase = torch.zeros_like(x)
                        if name == "moguls":
                            label.fill_(1)
                        elif rig.jump:
                            # Classify the transition in the two recent exposures.
                            # The stage label is discarded after supervised fitting.
                            label = 2 * (x > -11.95).float()
                            phase = ((x + 11.75) / 0.43).clamp(-1.45, 3)
                        sample = torch.cat(
                            (previous, features, label[:, None], phase[:, None]), 1
                        )
                        appearance.append(sample)
                    previous = features
                if t <= STYLE_TICK:
                    _, _, gyro, accel = body.read(*rig.sensors())
                    gyro_acc.append(torch.cat((gyro, accel), 1))
                rig.move(rig.rest_target.expand(count, -1))
            stationary = rig.rest.clone()
            if robot == "t2":
                c, s = math.cos(WAIST), math.sin(WAIST)
                stationary[:, 0] = c * rig.rest[:, 0] + s * rig.rest[:, 2]
                stationary[:, 2] = c * rig.rest[:, 2] - s * rig.rest[:, 0]
            motion.append(
                torch.cat(
                    (
                        stationary,
                        torch.stack(gyro_acc).mean(0),
                        stationary.new_full((count, 1), i),
                    ),
                    1,
                )
            )
        print(
            name,
            "recorded",
            len(appearance),
            "exposure pairs per environment so far",
            flush=True,
        )
        del rig
        gc.collect()
    return torch.cat(motion), torch.cat(appearance), limits


def fit(net: Perception, data: torch.Tensor, steps: int) -> None:
    optimizer = torch.optim.AdamW(
        net.vision.parameters(), lr=0.0025, fused=data.is_cuda
    )
    target = data[:, -2].long()
    weights = data.new_tensor([0.6, 1.0, 1.6])
    for step in range(steps):
        idx = torch.randint(len(data), (1536,), device=data.device)
        sample = data[idx]
        _, y = net.vision(sample[:, :-2])
        classification = F.cross_entropy(y[:, :3], target[idx], weight=weights)
        loss = classification + 0.25 * F.smooth_l1_loss(y[:, 3], sample[:, -1])
        optimizer.param_groups[0]["lr"] = 0.0025 * (
            0.52 + 0.48 * math.cos(math.pi * step / steps)
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if (step + 1) % 500 == 0 or step + 1 == steps:
            print(
                "Terrain",
                step + 1,
                round(loss.item(), 5),
                float((y[:, :3].argmax(1) == target[idx]).float().mean()),
                flush=True,
            )


def initial_weights(bounds: torch.Tensor, net: Perception) -> dict[str, object]:
    """A new motor network with untrained intent codes and zero corrections."""
    actor = DirectMotor(bounds.cpu(), width=256, reliance=0.22, canonical=True)
    with torch.no_grad():
        actor.option.weight[:, 32:].zero_()
    return dict(
        robot="g1",
        encoders=motor_names("g1"),
        front=net.state_dict(),
        format="boot-gru",
        motors=JOINT_NAMES,
        options=NAMES,
        camera=CAMERA_SHAPE,
        dt=CONTROL_DT,
        actor=actor.state_dict(),
        width=actor.width,
        reliance=actor.reliance,
        canonical=True,
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("robot", choices=("g1", "t2", "h2"))
    p.add_argument("output", type=Path)
    p.add_argument("--input", type=Path, help="Initialize transfer from the trained G1")
    p.add_argument("--seed", type=int, default=318986)
    p.add_argument("--envs", type=int, default=4096)
    p.add_argument("--steps", type=int, default=3800)
    args = p.parse_args()
    if args.envs < 1 or args.steps < 1:
        p.error("Use a positive number of steps and environments")
    if args.input is None and args.robot != "g1":
        p.error("Begin with G1 when training from scratch")
    dev = "cuda:0"
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    motion, vision, bounds = record(args.robot, args.envs, args.seed, dev)
    net = Perception().to(dev)
    if args.input is None:
        state = initial_weights(bounds, net)
    else:
        state = torch.load(args.input, weights_only=True, map_location="cpu")
        net.load_state_dict(state["front"])
        margin = 0.055
        state["bounds"] = bounds.cpu() + torch.tensor([margin, -margin])
    launch(net, motion, args.steps)
    fit(net, vision, args.steps)
    state.update(
        robot=args.robot,
        encoders=motor_names(args.robot),
        front=net.cpu().state_dict(),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, args.output)


if __name__ == "__main__":
    main()
