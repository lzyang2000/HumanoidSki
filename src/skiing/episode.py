"""Play a closed-loop run on native MuJoCo and independently grade it."""

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import torch

from skiing.control import CONTROL_DT, STOP_TICK, TRICKS
from skiing.finish import EDGE
from skiing.metrics import Metrics, Track, check_wall_choices, evaluate, flight
from skiing.policy import DepthPolicy
from skiing.sim.audit import Audit
from skiing.sim.clearance import body_clearance
from skiing.sim.depth import DepthCamera, corrupt
from skiing.sim.model import POLE_COM
from skiing.sim.rig import Rig


@dataclass(frozen=True)
class Episode:
    track: Track
    scores: Metrics
    poses: np.ndarray
    packets: dict[str, np.ndarray]

    def save(self, path: Path) -> None:
        """Record only samples available at the policy boundary and its output."""
        np.savez_compressed(path, allow_pickle=False, **self.packets)


@torch.inference_mode()
def rollout(
    rig: Rig,
    driver: DepthPolicy,
    *,
    right: bool = False,
    trick: str | None = None,
    seed: int = 0,
    strength: float = 0.0,
    choice_seed: int | None = None,
    offset: float = 0.0,
    speed: float | None = None,
    stop_tick: int = STOP_TICK,
    through_turn: int | Literal["glide"] | None = None,
) -> Episode:
    course = rig.course
    jump = course.name == "big-air"
    launch = jump or course.pipe is not None
    brake = course.name == "hockey-stop"
    if through_turn is not None and (
        not course.linked or (through_turn != "glide" and through_turn < 1)
    ):
        raise ValueError(
            "Use a positive turn number or glide on the linked jump or halfpipe"
        )
    if brake and not 0 <= stop_tick < round(course.duration / CONTROL_DT):
        raise ValueError("Send the stop command during the run")
    if driver.policy.body.name != rig.name:
        raise ValueError("The checkpoint and robot must match")
    if trick is not None and (not jump or trick not in TRICKS):
        raise ValueError("Trick requests are only available on the jump")
    if not 0 <= strength <= 2 or not 0 <= seed < 2**63:
        raise ValueError("Use a disturbance from 0 to 2 and a nonnegative 63-bit seed")
    if not np.isfinite(offset) or (
        speed is not None and (not np.isfinite(speed) or speed <= 0)
    ):
        raise ValueError("Use a finite offset and a positive finite launch speed")
    if jump and course.start + offset >= course.pieces[1][0]:
        raise ValueError("Start on the straight section before the kicker")
    rig.reset()
    d = rig.data
    camera = DepthCamera(rig.model, course)
    random = np.random.default_rng(seed)
    torch.manual_seed(seed)
    noise = random.uniform(-strength, strength, 10)
    rig.snow.material.numpy()[0] = rig.material + noise[:4] * [
        0.004 if launch else 0.008,
        0.12,
        0.1,
        0.012,
    ]
    stationary = rig.rest + random.normal(size=3) * (0.025 * strength)
    d.qpos[1] = 0.1 * noise[7]
    if jump:
        d.qpos[0] += offset
        d.qpos[2] += offset * course.pieces[0][2]
    else:
        d.qpos[1] += offset
    d.qvel[:3] *= (
        (course.speed if speed is None else speed)
        / course.speed
        * (1 + (0.008 if launch else 0.05) * noise[8])
    )
    if course.pipe and right:
        d.qpos[[4, 6]] *= -1
        d.qvel[1] *= -1
        stationary[1] *= -1
    d.qvel[1] += noise[9] * (0.02 if launch else 0.1)
    rig.forward()
    request = np.zeros(len(TRICKS), np.float32)
    if trick is not None:
        request[TRICKS.index(trick)] = 1
    driver.reset(stationary, right, request, choice_seed=choice_seed, coast=brake)
    audit = Audit(rig)
    # Only the evaluator counts decisions. The motor chooses from sensor history.
    last_edge, switches = -1, 0
    samples, trace, images = [], [], []
    steps = round(course.duration / CONTROL_DT)
    for step in range(steps + 1):
        depth = None
        if step % 2 == 0:
            depth = corrupt(camera.capture(d), strength)[0].numpy()
            images.append(depth)
        angles, rates = rig.encoders()
        q, dq = angles.copy(), rates.copy()
        gyro, accel = np.split(d.sensordata.copy(), 2)
        if strength:
            gyro += 0.005 * noise[4:7] + 0.012 * strength * random.normal(size=3)
            accel += 0.2 * strength * random.normal(size=3)
            q += 0.002 * strength * random.normal(size=q.shape)
            dq += 0.08 * strength * random.normal(size=dq.shape)
        if brake and step == stop_tick:
            driver.request_stop()
        target = driver.step(q, dq, gyro, accel, depth)
        samples.append((q, dq, gyro, accel, target))
        velocity = d.cvel[rig.skis]
        com = d.subtree_com[rig.root].copy()
        bindings = d.xipos[rig.skis]
        trace.append(
            (
                d.time,
                np.r_[d.qpos[:7], angles],
                np.r_[d.qvel[:6], rates],
                com,
                d.xmat[rig.skis].reshape(2, 3, 3),
                bindings,
                velocity[:, 3:] + np.cross(velocity[:, :3], bindings - com),
                d.xmat[rig.torso].reshape(3, 3).copy(),
                rig.loads.copy(),
                d.actuator_force.copy(),
                np.column_stack((d.geom_xpos[rig.geoms], d.geom_xmat[rig.geoms, 2::3])),
                rig.pole_loads.copy(),
                d.xipos[rig.poles]
                + (POLE_COM - course.pole_length)
                * d.xmat[rig.poles].reshape(2, 3, 3)[:, :, 2],
            )
        )
        x, y, z = d.qpos[:3]
        # Training can audit the handoff before learning subsequent turns.
        # End on the observed switch, before applying the next pair's command.
        if through_turn is not None:
            motor, instructor = driver.policy.finish, driver.policy.steering
            if motor is not None:
                edge = int(motor.token[0])
                switches += int(last_edge >= EDGE and edge != last_edge)
                last_edge = edge
                gliding = motor.gliding[0]
            elif instructor is not None:
                switches = int(instructor.turn[0])
                gliding = instructor.gliding[0]
            else:
                raise ValueError("Train the runout before auditing a turn")
            reached = gliding if through_turn == "glide" else switches >= through_turn
            if reached:
                break
        if (
            x >= course.finish
            or z - course.surface(x, y)[0] < 0.22
            or abs(y) > course.width / 2 - 0.5
            or (not brake and not course.linked and d.qvel[0] < 1.2)
            or step == steps
        ):
            break
        rig.move(target, audit.record)
    if not audit.size:
        raise ValueError("Launch outside the course or below the minimum speed")
    columns = [np.asarray(c) for c in zip(*trace, strict=True)]
    columns[10] = body_clearance(rig.model, columns[10], course)
    angles = rig.body.anatomical(torch.from_numpy(columns[1][:, 7:]).float()).numpy()
    columns[1] = np.column_stack((columns[1][:, :7], angles))
    track = Track(
        course,
        driver.choice,
        *columns,
        carve_tick=int(driver.policy.carve_tick[0]) if course.linked else -1,
        brake_tick=int(driver.policy.brake_tick[0]) if course.linked else -1,
        brake_right=bool(driver.policy.right[0]) if course.linked else False,
    )
    scores = evaluate(track, rig.weight)
    if through_turn is not None:
        scores["runout_switches"] = switches
    scores.update(audit.results())
    if track.mode == "tuck" and (interval := flight(track)) is not None:
        scores.update(audit.reach(*interval))
    expected = trick if jump else f"{course.name}-{'right' if right else 'left'}"
    selected = (
        driver.choice in TRICKS if expected is None else driver.choice == expected
    )
    if course.pipe:
        wall = driver.policy.wall
        choices = wall.decisions() if wall is not None else []
        selected = check_wall_choices(track, scores, choices) and selected
    scores.update(
        robot=rig.name,
        seed=seed,
        launch_offset_m=offset,
        entry_speed_m_s=float(np.linalg.norm(track.qvel[0, :3])),
        strength=strength,
        decision_tick=int(driver.policy.committed[0]),
        intent="automatic" if course.pipe else expected or "automatic",
        choice_seed=-1 if choice_seed is None else choice_seed,
        selected=selected,
        passed=bool(selected and scores["success"] and scores["within_limits"]),
    )
    if course.linked:
        scores.update(recovery_tick=int(driver.policy.recovery_tick[0]))
    packets = {
        k: np.stack(v)
        for k, v in zip(
            ("q", "dq", "gyro", "accel", "target"),
            zip(*samples, strict=True),
            strict=True,
        )
    }
    packets.update(
        stationary=stationary,
        request=request,
        right=np.asarray(right),
        # Log external commands only. A post-jump stop is inferred again
        # from the sensor stream during offline verification.
        brake_tick=np.asarray(stop_tick if brake else -1),
        depth=np.stack(images),
        choice_seed=np.asarray(-1 if choice_seed is None else choice_seed),
    )
    return Episode(track, scores, audit.q[: audit.size + 1].copy(), packets)
