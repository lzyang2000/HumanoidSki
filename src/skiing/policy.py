"""Hardware packet interface for a single recurrent all-skills policy."""

from collections import deque
from pathlib import Path

import numpy as np
import torch

from skiing.body import Body, motor_names
from skiing.camera import HEIGHT, WIDTH
from skiing.control import (
    AERIAL,
    BRAKE,
    CARVE,
    CONTROL_DT,
    INTENT_CODE,
    JOINT_NAMES,
    NAMES,
    TRICKS,
    WAIST,
    WAIT,
)
from skiing.finish import RunoutHead, RunoutState
from skiing.motor import DirectMotor, DirectState
from skiing.runout import Steering, compressed, recover, slope_frame, tilt_frame
from skiing.vision import (
    FEATURES,
    LATENT,
    SENSOR_CONTEXT,
    Perception,
    curvature,
    image_features,
)
from skiing.wall import WallRide, wall_features

STYLE_TICK = 5
CAMERA_SHAPE = (HEIGHT, WIDTH)
MODELS = Path(__file__).with_name("models")


class Policy:
    """IMU calibration, terrain recognition, maneuver selection and direct control."""

    def __init__(
        self,
        front: Perception,
        actor: DirectMotor,
        count: int,
        device: str,
        robot: str = "g1",
        bounds: torch.Tensor | None = None,
        runout: dict[str, torch.Tensor] | None = None,
        wall: dict[str, torch.Tensor] | None = None,
    ):
        self.body = Body(robot, device)
        self.bounds = bounds
        self.runout = runout
        self.wall_weights = wall
        self.net = front.eval()
        self.actor = actor.eval()
        self.count = count
        self.device = device
        self.ctrl = DirectState(actor, count, device)
        self.coasting = False
        self.attach_runout()

    def attach_runout(self) -> None:
        """Install calibrated action weights on the shared recurrent motor."""
        if self.runout is not None and "joints" in self.runout:
            self.actor.runout = RunoutHead(
                self.runout,
                self.wall_weights,
                carve_code=self.actor.option.weight[CARVE, :INTENT_CODE].detach(),
            ).eval()

    @torch.inference_mode()
    def reset(
        self,
        stationary: torch.Tensor,
        right: torch.Tensor | None = None,
        request: torch.Tensor | None = None,
        *,
        stationary_gyro: torch.Tensor | None = None,
        extra_depth_frames: int = 0,
        on_arrival: bool = False,
        coast: bool = False,
        choice_seed: int | None = None,
    ) -> None:
        if type(extra_depth_frames) is not int or extra_depth_frames not in (0, 1, 2):
            raise ValueError("Expected a fixed camera delay of 0, 1 or 2 extra frames")
        n, dev = self.count, self.device
        self.ctrl.reset(torch.arange(n, device=dev), torch.full((n,), WAIT, device=dev))
        self.tick = 0
        self.start = stationary.clone()
        if self.body.name == "t2":
            # Neutral initial waist orientation in the calibrated starting stance.
            import math

            c, s = math.cos(WAIST), math.sin(WAIST)
            self.start[:, 0] = c * stationary[:, 0] + s * stationary[:, 2]
            self.start[:, 2] = c * stationary[:, 2] - s * stationary[:, 0]
        self.rest_rate = (
            stationary_gyro.clone() if stationary_gyro is not None else None
        )
        self.right = (
            torch.zeros(n, dtype=torch.long, device=dev)
            if right is None
            else right.long()
        )
        self.request = (
            torch.zeros((n, len(TRICKS)), device=dev)
            if request is None
            else request.clone()
        )
        self.imu_sum = torch.zeros((n, 6), device=dev)
        # The visual phase describes capture time, independent of transport.
        self.lag = 2 * extra_depth_frames
        self.on_arrival = on_arrival
        self.inertial: deque[torch.Tensor] = deque(maxlen=self.lag + 1)
        self.code = torch.zeros((n, LATENT), device=dev)
        self.pending = torch.zeros((n, FEATURES), device=dev)
        self.current = torch.zeros_like(self.pending)
        self.coverage = torch.zeros(n, device=dev)
        self.valid = torch.zeros(n, dtype=torch.bool, device=dev)
        self.bend = torch.zeros_like(self.coverage)
        self.prior_bend = torch.zeros_like(self.coverage)
        self.visual = torch.zeros((n, 4), device=dev)
        self.prior_visual = self.visual
        self.committed = torch.full_like(self.ctrl.mode, -1)
        self.jump = torch.full_like(self.ctrl.mode, -1)
        self.recovery_tick = torch.full_like(self.ctrl.mode, -1)
        self.carve_tick = torch.full_like(self.ctrl.mode, -1)
        self.brake_tick = torch.full_like(self.ctrl.mode, -1)
        self.route = self.runout
        self.wall = None
        self.on_wall = torch.zeros_like(self.valid)
        self.wall_seen = torch.zeros_like(self.valid)
        if self.wall_weights is not None and not coast:
            # Prepare for an oblique start while the first frame is in flight.
            # The near wall must then appear on the corresponding side.
            self.on_wall = self.start[:, 1].abs() > 0.6
            if self.on_wall.any():
                self.wall = WallRide(self.wall_weights, self.start[:, 1] < 0)
        weights = self.wall.weights if self.wall is not None else self.runout
        self.finish = None
        self.steering = None
        if weights is not None and "joints" in weights:
            self.finish = RunoutState(self.actor.base, n, self.body.hip_pitch)
        elif self.runout is not None and "steer" in self.runout:
            self.steering = Steering(self.actor.base, n, self.body.hip_pitch)
        self.fast = torch.zeros_like(self.valid)
        self.context = torch.zeros((n, SENSOR_CONTEXT), device=dev)
        self.visibility = torch.zeros(n, device=dev)
        self.logits = torch.zeros((n, len(TRICKS)), device=dev)
        self.coasting = coast
        self.gumbel = None
        if choice_seed is not None:
            if type(choice_seed) is not int or not 0 <= choice_seed < 2**63:
                raise ValueError("Use a nonnegative signed 64-bit seed")
            generator = torch.Generator().manual_seed(choice_seed)
            # Use a separate CPU generator to make a seed portable and keep
            # simulation noise independent of whether the choice is sampled.
            self.gumbel = (
                -torch.empty(n, len(TRICKS))
                .exponential_(generator=generator)
                .log()
                .to(dev)
            )
            if self.wall is not None:
                self.wall.draw = (
                    -torch.empty(n, 2, 2)
                    .exponential_(generator=generator)
                    .log()
                    .to(dev)
                    * 0.10
                )

    @torch.inference_mode()
    def request_stop(self) -> None:
        """Change the intent of the running GRU without resetting its history."""
        self.coasting = True
        self.ctrl.mode.copy_(BRAKE + self.right)
        self.committed.masked_fill_(self.jump < 0, self.tick)
        self.brake_tick.fill_(self.tick)

    def choose(self) -> torch.Tensor:
        """Sample likely landings and reduce risk on uncertain approaches."""
        utility = self.logits.sigmoid()
        best = utility.amax(1, keepdim=True)
        # When all predictions are poor, avoid sampling a flip or spin over
        # a comparably rated upright landing. Do not explore in this regime.
        upright = utility[:, : TRICKS.index("frontflip")]
        confidence, pose = upright.max(1)
        fallback = torch.where(confidence >= best[:, 0] - 0.10, pose, utility.argmax(1))
        if self.gumbel is None:
            return torch.where(best[:, 0] < 0.50, fallback, utility.argmax(1))
        spread = best - utility.amin(1, keepdim=True)
        temperature = 0.065 + 0.19 * (spread - 0.10).relu()
        score = utility + self.gumbel * temperature
        sampled = score.masked_fill(utility < 0.50, -torch.inf).argmax(1)
        return torch.where(best[:, 0] < 0.50, fallback, sampled)

    @torch.inference_mode()
    def step(
        self,
        q: torch.Tensor,
        dq: torch.Tensor,
        gyro: torch.Tensor,
        accel: torch.Tensor,
        depth: torch.Tensor | None,
    ) -> torch.Tensor:
        """Accept a capture on an even tick or a timestamped delivery on an odd tick."""
        if self.rest_rate is not None:
            gyro = gyro - self.rest_rate
        q, dq, gyro, accel = self.body.read(q, dq, gyro, accel)
        self._camera(depth)
        self.imu_sum = self.imu_sum + torch.cat((gyro, accel), dim=1)
        self.inertial.append(self.imu_sum)
        if not self.coasting and self.tick >= STYLE_TICK and self.tick % 2:
            self._decide()
        previous = self.ctrl.last
        if self.runout is not None and self.tick % 2 == 0:
            landing = compressed(
                self.ctrl.memory[0], self.runout["landing"][self.jump.clamp_min(0)]
            )
            handoff = (
                landing & (self.jump >= 0) & (self.ctrl.mode == self.jump + AERIAL)
            )
            self.recovery_tick.masked_fill_(handoff, self.tick)
            self.ctrl.mode.masked_fill_(handoff, WAIT)

        ride, side = self._wall(q, gyro, accel)
        adjustment, glide, head = self._runout(q, dq, gyro, accel, side)
        command = self.ctrl.act(
            q, dq, gyro, accel, self.code, self.current, adjustment, glide, head
        )
        if self.finish is None and self.runout is not None:
            command = self._instructor(
                command, previous, q, dq, gyro, accel, side, glide
            )
        self.tick += 1
        if self.bounds is not None:
            command = self.body.joints(command).clamp(*self.bounds.T)
        if ride is not None and self.wall is not None:
            active = self.on_wall & (self.carve_tick < 0)
            raw = self.wall.command(ride, self.actor)
            self.ctrl.last = torch.where(active[:, None], raw, self.ctrl.last)
            target = self.body.joints(raw).clamp(*self.wall.weights["limits"].T)
            command = torch.where(active[:, None], target, command)
        return command

    def _camera(self, depth: torch.Tensor | None) -> None:
        """Align depth features with the IMU under the configured transport delay."""
        if self.tick % 2 == int(self.on_arrival):
            self.prior_bend = self.bend
            if depth is None:
                self.bend = torch.zeros_like(self.bend)
                self.pending = torch.zeros_like(self.pending)
                self.coverage.zero_()
            else:
                # A larger platform sees the same planar disparity at proportionally
                # longer range. Preserve holes and compute trigger validity in metres.
                normalized = (
                    depth
                    if self.body.name == "g1"
                    else depth / (1.12 if self.body.name == "t2" else 1.36)
                )
                self.pending = image_features(normalized)
                if self.wall is not None and self.tick == self.lag + int(
                    self.on_arrival
                ):
                    # Compare symmetric rays. A missing stereo pixel on one
                    # side must not create a wall or reverse its direction.
                    left = depth[:, :2, :4]
                    right = depth[:, :2, -4:].flip(2)
                    pairs = (
                        (left >= 0.28) & (right >= 0.28) & (left <= 6) & (right <= 6)
                    )
                    count = pairs.sum((1, 2))
                    diff = torch.where(pairs, right - left, 0.0).sum((1, 2))
                    self.wall_seen = (count >= 4) & (
                        diff * self.start[:, 1].sign() > 0.045 * count
                    )
                self.bend = curvature(depth)
                self.coverage = (
                    ((depth[:, :12] >= 0.28) & (depth[:, :12] <= 6))
                    .float()
                    .mean((1, 2))
                )
        if self.tick % 2:
            self.prior_visual = self.visual
            self.code, self.visual = self.net.vision(
                torch.cat((self.current, self.pending), dim=1)
            )
            self.valid = self.coverage > 0.65
            if self.tick > self.lag:
                self.visibility.lerp_(self.coverage, 2.0 / (self.tick - self.lag + 1))
            self.code = self.code * self.valid[:, None]
            self.current = self.pending
            if self.wall is not None and self.tick == self.lag + 1:
                self.on_wall &= self.wall_seen & self.valid
                self.committed.masked_fill_(self.on_wall, self.tick)
                if self.runout is not None:
                    self.route = self.wall.exit_gains(self.runout, self.on_wall)

    def _wall(
        self, q: torch.Tensor, gyro: torch.Tensor, accel: torch.Tensor
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Select wall gestures and initialize the heading at the final landing."""
        if self.wall is None or self.coasting:
            return None, None
        motion = self.finish or self.steering
        wall = self.wall
        features = wall_features(self.ctrl, q, gyro, accel, self.current, wall.right)
        if self.tick % 2 and "choice" in wall.weights:
            wall.decide(features, self.valid & self.on_wall, self.tick)
        ride = wall.update(features)
        leaving = self.on_wall & (wall.phase == len(wall.weights["events"]))
        descending = self.on_wall & (wall.phase >= len(wall.weights["events"]) - 1)
        self.recovery_tick.masked_fill_(
            descending & (self.recovery_tick < 0), self.tick
        )
        first_turn = leaving & (self.carve_tick < 0)
        if motion is not None:
            rotation = slope_frame(self.start, self.ctrl.quat)
            if self.finish is not None and "offset" in wall.weights:
                rotation = wall.align(rotation, features)
            motion.rotation = torch.where(
                first_turn[:, None],
                rotation,
                motion.rotation,
            )
        self.carve_tick.masked_fill_(first_turn, self.tick)
        self.ctrl.mode.masked_fill_(first_turn, CARVE)
        side = torch.where(self.on_wall & ~wall.right, -1.0, 1.0)
        if self.finish is not None:
            side = torch.where(self.on_wall, side, 0.0)
        return ride, side

    def _runout(
        self,
        q: torch.Tensor,
        dq: torch.Tensor,
        gyro: torch.Tensor,
        accel: torch.Tensor,
        side: torch.Tensor | None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, RunoutState | None]:
        """Update the motor intent, preserving the recurrent history into the stop."""
        motion = self.finish or self.steering
        route = self.route
        if motion is None or route is None:
            return None, None, None
        head = None
        recovering = (
            (self.recovery_tick >= 0) & (self.jump >= 0) & (self.carve_tick < 0)
        )
        if isinstance(motion, RunoutState):
            active = (recovering | (self.carve_tick >= 0)) & (self.brake_tick < 0)
            if active.any():
                head = motion
                assert self.actor.runout is not None
                turn, pivot = motion.observe(
                    self.actor.runout,
                    q,
                    dq,
                    gyro,
                    accel,
                    self.ctrl.memory[0],
                    self.start,
                    self.ctrl.quat,
                    self.jump,
                    active,
                    side,
                    route["velocity"],
                    route["threshold"],
                )
            else:
                turn = pivot = active
        else:
            turn = motion.ready(accel, recovering, route.get("onset"))
            if "onset" in route:
                motion.rotation = torch.where(
                    turn[:, None],
                    tilt_frame(self.start, self.ctrl.quat),
                    motion.rotation,
                )
            pivot = torch.zeros_like(turn)
            if "brake" in route:
                pivot = motion.brake(
                    q,
                    gyro,
                    accel,
                    ((self.carve_tick >= 0) | turn) & (self.brake_tick < 0),
                    route.get("threshold"),
                    route.get("velocity"),
                )
        self.carve_tick.masked_fill_(turn, self.tick)
        self.ctrl.mode.masked_fill_(turn, CARVE)
        if "brake" not in route:
            return None, None, head
        # Commit on the camera cycle to use a complete IMU/depth packet.
        pivot = pivot & (self.tick % 2 == 0)
        if head is not None:
            head.active &= ~pivot
        approach = (self.carve_tick >= 0) & (self.brake_tick < 0)
        glide = motion.gliding & approach & ~pivot
        if self.finish is None:
            decay = torch.where(glide & (motion.steady < 0.44), 0.12, 1.0)
            self.ctrl.memory = self.ctrl.memory * decay[None, :, None]
        self.ctrl.mode.masked_fill_(glide, WAIT)
        self.ctrl.mode.copy_(torch.where(pivot, BRAKE + self.right, self.ctrl.mode))
        self.brake_tick.masked_fill_(pivot, self.tick)
        braking = (self.brake_tick >= 0) & (self.carve_tick >= 0)
        correction = route["brake"].view(-1, 1, route["brake"].size(-1))
        adjustment = braking[:, None, None] * correction
        return adjustment, glide, head

    def _instructor(
        self,
        command: torch.Tensor,
        previous: torch.Tensor,
        q: torch.Tensor,
        dq: torch.Tensor,
        gyro: torch.Tensor,
        accel: torch.Tensor,
        side: torch.Tensor | None,
        glide: torch.Tensor | None,
    ) -> torch.Tensor:
        """Supply training targets and support the original boot checkpoints."""
        route = self.route
        assert self.runout is not None and route is not None
        if (
            self.wall is not None
            and self.steering is not None
            and "offset" in self.wall.weights
        ):
            sensed = wall_features(
                self.ctrl, q, gyro, accel, self.current, self.wall.right
            )
            self.steering.rotation = torch.where(
                (self.carve_tick == self.tick)[:, None],
                self.wall.align(self.steering.rotation, sensed),
                self.steering.rotation,
            )
        recovery = (self.recovery_tick >= 0) & (self.jump >= 0) & (self.carve_tick < 0)
        target = recover(
            self.runout["recovery"][self.jump.clamp_min(0)],
            self.actor.base,
            previous,
            q,
            dq,
            gyro,
            accel,
        )
        active = recovery
        if self.steering is not None:
            carving = (self.carve_tick >= 0) & (self.ctrl.mode == CARVE)
            gains = route["steer"]
            turn = self.steering.act(
                gains if "pairs" in route else gains[None],
                previous,
                q,
                dq,
                gyro,
                accel,
                carving,
                route.get("release"),
                across="across" in route,
                side=side,
                pair_counts=route.get("pairs"),
            )
            target = torch.where(carving[:, None], turn, target)
            active = active | carving
            if glide is not None and "glide" in route:
                steady = self.steering.glide(route["glide"], q, gyro, accel, glide)
                target = torch.where(glide[:, None], steady, target)
                active = active | glide
        self.instructor_target = target
        self.ctrl.last = torch.where(
            active[:, None], target.clamp(*self.actor.limits.T), command
        )
        return self.ctrl.last

    def _decide(self) -> None:
        mode = self.ctrl.mode
        if self.tick == max(STYLE_TICK, self.lag + 3):
            prefix = self.inertial[STYLE_TICK - self.tick - 1]
            style = self.net.ground(self.start, prefix / (STYLE_TICK + 1)).argmax(1)
            # Slow or fast approaches can last arbitrarily long. Require a
            # visible terrain feature before beginning a bump run or a trick.
            self.fast = style == 4
            mode.copy_(
                torch.where((style < 3) & ~self.on_wall, 2 * style + self.right, WAIT)
            )
        probs = self.visual[:, :3].softmax(1)
        phase = self.visual[:, 3]
        idle = (mode == WAIT) & self.valid & (self.jump < 0) & ~self.on_wall
        bumps = idle & ~self.fast & (probs[:, 1] > 0.65)
        mode.copy_(torch.where(bumps, 6 + self.right, mode))
        trigger = (
            idle
            & self.fast
            & (probs[:, 2] >= 0.85)
            & (self.bend >= 0.0035)
            & (self.bend + self.prior_bend >= 0.0044)
            & (phase >= -0.85)
            & (phase < 3.0)
        )
        # The two exposures are time adjacent. No distance-to-lip, elapsed
        # episode time or reference index enters the choice network.
        extra = torch.stack(
            (
                self.visibility,
                self.bend,
                self.prior_bend,
                phase,
                self.prior_visual[:, 3],
                self.coverage,
            ),
            dim=1,
        )
        context = torch.cat(
            (self.code, self.inertial[0] / (self.tick - self.lag + 1), extra), dim=1
        )
        self.context = torch.where(trigger[:, None], context, self.context)
        self.logits = torch.where(
            trigger[:, None], self.net.outcomes(context), self.logits
        )
        trick = torch.where(
            self.request.sum(1) > 0, self.request.argmax(1), self.choose()
        )
        mode.copy_(torch.where(trigger, AERIAL + trick, mode))
        self.jump.copy_(torch.where(trigger, trick, self.jump))
        self.committed.masked_fill_((self.committed < 0) & (mode != WAIT), self.tick)


def load_policy(
    path: Path = MODELS / "g1.pt", count: int = 1, device: str = "cpu"
) -> Policy:
    checkpoint = torch.load(path, weights_only=True, map_location="cpu")
    if (
        checkpoint.get("format") != "boot-gru"
        or checkpoint.get("motors") != JOINT_NAMES
        or checkpoint.get("dt") != CONTROL_DT
        or checkpoint.get("options") != NAMES
        or checkpoint.get("camera") != CAMERA_SHAPE
    ):
        raise ValueError(
            "Expected a recurrent skiing model at 50 Hz with 32 x 18 depth"
        )
    robot = checkpoint["robot"]
    names = motor_names(robot)
    if checkpoint.get("encoders", names) != names:
        raise ValueError("Encoder order does not match the platform")
    bounds = checkpoint.get("bounds")
    if robot != "g1" and bounds is None:
        raise ValueError("Transfer models must specify motor command bounds")
    if bounds is not None and (
        bounds.shape != (len(names), 2)
        or not torch.isfinite(bounds).all()
        or not (bounds[:, 0] < bounds[:, 1]).all()
    ):
        raise ValueError("Expected finite, ordered motor command bounds")
    if "wall" in checkpoint:
        limits = checkpoint["wall"]["limits"]
        if (
            limits.shape != (len(names), 2)
            or not torch.isfinite(limits).all()
            or not (limits[:, 0] < limits[:, 1]).all()
        ):
            raise ValueError("Expected finite, ordered wall command bounds")
    net = Perception()
    net.load_state_dict(checkpoint["front"])
    actor = DirectMotor(
        checkpoint["actor"]["limits"],
        checkpoint["width"],
        checkpoint["reliance"],
        checkpoint["canonical"],
        columns=checkpoint["actor"]["option.weight"].size(1),
    )
    actor.load_state_dict(checkpoint["actor"])
    policy = Policy(
        net.to(device),
        actor.to(device),
        count,
        device,
        robot,
        None if bounds is None else bounds.to(device),
        {k: v.to(device) for k, v in checkpoint["runout"].items()}
        if "runout" in checkpoint
        else None,
        {k: v.to(device) for k, v in checkpoint["wall"].items()}
        if "wall" in checkpoint
        else None,
    )
    return policy


class DepthPolicy:
    """Offline, single-robot packet interface. No actuator or network I/O."""

    def __init__(self, path: Path = MODELS / "g1.pt"):
        self.policy = load_policy(path)
        self.initialized = False

    def reset(
        self,
        stationary_accel: np.ndarray,
        right: bool = False,
        request: np.ndarray | None = None,
        *,
        stationary_gyro: np.ndarray | None = None,
        extra_depth_frames: int = 0,
        on_arrival: bool = False,
        coast: bool = False,
        choice_seed: int | None = None,
    ) -> None:
        """Calibrate before launch. Extra transport is in whole 40 ms camera periods.

        Optionally pass the mean of stationary IMU gyro samples in rad/s.
        With on_arrival, pass an image and its capture_tick together at delivery.
        The fixed delay must be calibrated before the run from sensor timestamps.
        """
        if (
            stationary_accel.shape != (3,)
            or not 9.0 < np.linalg.norm(stationary_accel) < 10.6
        ):
            raise ValueError(
                "Provide an averaged stationary IMU accelerometer sample in m/s²"
            )
        if stationary_gyro is not None and (
            stationary_gyro.shape != (3,) or not np.isfinite(stationary_gyro).all()
        ):
            raise ValueError("Provide a finite stationary IMU gyro mean in rad/s")
        if not isinstance(right, (bool, np.bool_)):
            raise ValueError("Opening direction must be boolean")
        if not isinstance(on_arrival, bool):
            raise ValueError("on_arrival must be boolean")
        command = np.zeros(len(TRICKS), np.float32) if request is None else request
        if (
            command.shape != (len(TRICKS),)
            or not np.isin(command, (0, 1)).all()
            or command.sum() > 1
        ):
            raise ValueError(
                "Expected all zeros (auto) or a one-hot vector of length 8"
            )
        self.policy.reset(
            torch.as_tensor(stationary_accel[None], dtype=torch.float32),
            torch.tensor([right]),
            torch.as_tensor(command[None], dtype=torch.float32),
            stationary_gyro=torch.as_tensor(stationary_gyro[None], dtype=torch.float32)
            if stationary_gyro is not None
            else None,
            extra_depth_frames=extra_depth_frames,
            on_arrival=on_arrival,
            coast=coast,
            choice_seed=choice_seed,
        )
        self.initialized = True

    def request_stop(self) -> None:
        """Request a hockey stop on the selected side during the glide."""
        if not self.initialized:
            raise RuntimeError("Reset and calibrate the policy before a new run")
        self.policy.request_stop()

    @property
    def choice(self) -> str:
        if self.policy.wall is not None and bool(self.policy.on_wall[0]):
            return "halfpipe-right" if self.policy.wall.right[0] else "halfpipe-left"
        if int(self.policy.jump.item()) >= 0:
            return TRICKS[int(self.policy.jump.item())]
        return NAMES[int(self.policy.ctrl.mode.item())]

    def step(
        self,
        q: np.ndarray,
        dq: np.ndarray,
        gyro: np.ndarray,
        accel: np.ndarray,
        depth: np.ndarray | None = None,
        *,
        capture_tick: int | None = None,
    ) -> np.ndarray:
        if not self.initialized:
            raise RuntimeError("Reset and calibrate the policy before a new run")
        samples = q, dq, gyro, accel
        if any(
            v.shape != (n,) or not np.isfinite(v).all()
            for v, n in zip(
                samples,
                (len(self.policy.body.names), len(self.policy.body.names), 3, 3),
                strict=True,
            )
        ):
            raise ValueError("Expected finite motor encoder and 3-axis IMU readings")
        if self.policy.on_arrival:
            if (depth is None) != (capture_tick is None):
                raise ValueError("An arriving image needs its capture_tick")
            if capture_tick is not None and (
                capture_tick < 0
                or capture_tick % 2
                or capture_tick != self.policy.tick - 1 - self.policy.lag
            ):
                raise ValueError("Depth timestamp does not match the calibrated delay")
        elif capture_tick is not None or (
            depth is not None
            and (self.policy.tick % 2 or self.policy.tick < self.policy.lag)
        ):
            raise ValueError("Provide depth on even ticks after the configured delay")
        if depth is not None and depth.shape != CAMERA_SHAPE:
            raise ValueError("Provide an 18 x 32 depth frame in metres")
        target = self.policy.step(
            *(torch.as_tensor(v[None], dtype=torch.float32) for v in samples),
            depth=None
            if depth is None
            else torch.as_tensor(depth[None], dtype=torch.float32),
        )
        return target[0].numpy()
