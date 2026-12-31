"""Assemble the stock mjlab G1, fixed ski bindings and course visuals."""

import math
from dataclasses import replace
from functools import partial
from pathlib import Path

import mujoco
import numpy as np
from mjlab.asset_zoo.robots.unitree_g1 import g1_constants as g1
from mjlab.entity import EntityCfg
from mjlab.scene import SceneCfg
from mjlab.sim import MujocoCfg
from scipy.spatial.transform import Rotation

from skiing.body import motor_names
from skiing.camera import FX, FY, HEIGHT, WIDTH
from skiing.control import BASE, CONTROL_DT, JOINT_NAMES
from skiing.course import Course
from skiing.sim.optics import add_depth_camera
from skiing.skis import (
    LOCK_WIDTH,
    PLATE_WIDTH,
    SKI_HALF_THICKNESS,
    collision_sections,
    ski_layer,
)

DT = 0.002
DECIMATION = round(CONTROL_DT / DT)
POLE_COM = 0.242
POLE_MASS = 0.095
SIDES = ("left", "right")
# The feet are parallel in the crouch. Positive pitch leans forward.
STANCE = dict(zip(JOINT_NAMES, BASE, strict=True))
ICE = (0.775, 0.807, 0.87, 1)
INK = (0.025, 0.060, 0.11, 1)
ORANGE = (1.0, 0.22, 0.035, 1)
BLUE = (0.03, 0.42, 0.92, 1)


def robot_geoms(model: mujoco.MjModel) -> np.ndarray:
    return np.array(
        [
            i
            for i in range(model.ngeom)
            if model.geom_contype[i]
            and not any(tag in model.geom(i).name for tag in ("_rail", "_pole"))
        ]
    )


def visual_meshes(model: mujoco.MjModel) -> np.ndarray:
    """Robot meshes only. Equipment poses are available on their own bodies."""
    equipment = [
        model.body(f"robot/{side}_{part}").id
        for part in ("pole", "ski")
        for side in SIDES
    ]
    return np.flatnonzero(
        np.isin(model.geom_group, (1, 2))
        & (model.geom_type == mujoco.mjtGeom.mjGEOM_MESH)
        & (model.geom_bodyid > 0)
        & ~np.isin(model.geom_bodyid, equipment)
    )


def _pole(spec: mujoco.MjSpec, side: str, length: float, robot: str) -> None:
    """A light carbon pole in a fixed palm adapter on the stock rubber hand."""
    sign = 1 if side == "left" else -1
    pitch, roll = 0.685, 0.20 * sign
    ca, sa = math.cos(pitch / 2), math.sin(pitch / 2)
    cb, sb = math.cos(roll / 2), math.sin(roll / 2)
    palm = f"{side}_wrist_yaw_link"
    quat = [ca * cb, ca * sb, sa * cb, -sa * sb]
    offset = (
        [0.124, -0.030 * sign, 0.0] if robot == "g1" else [0.132, -0.01 * sign, 0.0]
    )
    if robot == "t2":
        palm = f"{side}_wrist_roll_link"
        offset = [0.0, 0.07 * sign, -0.01]
        basis = Rotation.from_euler("XZ", [-sign * math.pi / 2] * 2)
        transform = basis.inv() * Rotation.from_quat(quat, scalar_first=True)
        assert isinstance(transform, Rotation)
        quat = transform.as_quat(scalar_first=True).tolist()
    pole = spec.body(palm).add_body(
        name=f"{side}_pole",
        pos=offset,
        quat=quat,
        explicitinertial=1,
        mass=POLE_MASS,
        ipos=[0, 0, -POLE_COM],
        inertia=[
            0.0070 * (length / 0.79) ** 2,
            0.0070 * (length / 0.79) ** 2,
            0.000018,
        ],
    )
    pole.add_geom(
        name=f"{side}_pole_collision",
        type=mujoco.mjtGeom.mjGEOM_CAPSULE,
        fromto=[0, 0, -length + 0.007, 0, 0, -0.065],
        size=[0.007],
        group=3,
    )
    for z, radius, half, color in (
        (-length / 2 - 0.016, 0.007, length / 2 - 0.047, INK),
        (-0.14, 0.0075, 0.067, ORANGE),
        (0.0, 0.017, 0.072, INK),
        (0.073, 0.019, 0.009, ORANGE),
        (-length + 0.052, 0.032, 0.005, ORANGE),
        (-length + 0.018, 0.004, 0.018, INK),
    ):
        pole.add_geom(
            type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            pos=[0, 0, z],
            size=[radius, half],
            rgba=color,
            group=2,
            contype=0,
            conaffinity=0,
            density=0,
        )


def _ski_spec(length: float) -> mujoco.MjSpec:
    spec = g1.get_spec()
    add_depth_camera(spec)
    # Remove the ideal velocimeter, global attitude and momentum sensors.
    # Only the two physical IMU channels remain in the MJCF.
    for sensor in list(spec.sensors):
        if sensor.name not in ("imu_ang_vel", "imu_lin_acc"):
            spec.delete(sensor)
    return mount(spec, length, "g1")


def mount(spec: mujoco.MjSpec, length: float, robot: str) -> mujoco.MjSpec:
    for name, bottom, top, inset in (
        ("ski_base", -SKI_HALF_THICKNESS, SKI_HALF_THICKNESS, 0.0),
        ("ski_deck", 0.010, 0.014, 0.004),
    ):
        vertices, quads = ski_layer(bottom, top, inset=inset)
        spec.add_mesh(
            name=name,
            uservert=vertices.ravel().tolist(),
            userface=quads[:, [0, 1, 2, 0, 2, 3]].ravel().tolist(),
        )
    sections = collision_sections()
    for i, vertices in enumerate(sections):
        spec.add_mesh(name=f"ski_section_{i}", uservert=vertices.ravel().tolist())
    for side in SIDES:
        _pole(spec, side, length, robot)
        sign = 1 if side == "left" else -1
        foot = spec.body(
            f"{side}_ankle_pitch_link" if robot == "h2" else f"{side}_ankle_roll_link"
        )
        shoe = {
            "g1": [0.038, 0.0, -0.069],
            "t2": [0.042485, 0.0, -0.062506],
            "h2": [0.04, 0.037 * sign, -0.078],
        }[robot]
        for index in range(1, 8):
            spec.delete(spec.geom(f"{side}_foot{index}_collision"))
        ski = foot.add_body(
            name=f"{side}_ski",
            pos=shoe,
            explicitinertial=1,
            mass=1.30,
            ipos=[0, 0, 0],
            inertia=[0.0016, 0.160, 0.161],
        )
        # Only robot/equipment collisions use the convex spans. The snow
        # callback applies the pressure and friction at the running edges.
        for i in range(len(sections)):
            ski.add_geom(
                name=f"{side}_rail{i}_collision",
                type=mujoco.mjtGeom.mjGEOM_MESH,
                meshname=f"ski_section_{i}",
                group=3,
                rgba=[0.2, 0.6, 0.2, 0.3],
            )
        for name, color in (("ski_base", INK), ("ski_deck", ORANGE)):
            ski.add_geom(
                name=f"{side}_{name}",
                type=mujoco.mjtGeom.mjGEOM_MESH,
                meshname=name,
                rgba=color,
                group=2,
                contype=0,
                conaffinity=0,
                density=0,
            )
        _box(ski, [0, 0, 0.022], [0.118, PLATE_WIDTH / 2, 0.010], INK)
        for sign in (-1, 1):
            _box(ski, [0.107 * sign, 0, 0.038], [0.018, LOCK_WIDTH / 2, 0.021], BLUE)
            _box(ski, [0.34 * sign, 0, 0.014], [0.09, 0.035, 0.001], ICE)
    return spec


def _box(
    body: mujoco.MjsBody,
    pos: list[float],
    size: list[float],
    color: tuple[float, ...],
    pitch: float = 0.0,
) -> None:
    body.add_geom(
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=pos,
        size=size,
        quat=[math.cos(pitch / 2), 0, math.sin(pitch / 2), 0],
        rgba=color,
        group=2,
        contype=0,
        conaffinity=0,
        density=0,
    )


def _course_spec(spec: mujoco.MjSpec, course: Course, scenic: bool = False) -> None:
    if scenic:
        from skiing.scenery import backdrop

        backdrop(spec, course)
    world = spec.worldbody
    if course.bumps[0]:
        # Render a sampled version of the analytic pressure surface. Native
        # height-field contacts are disabled so the snow is only counted once.
        x = np.arange(course.start - 6, course.finish + 10.025, 0.05)
        y = np.arange(-course.width / 2, course.width / 2 + 0.025, 0.05)
        z = course.snow(*np.meshgrid(x, y))[0]
        spec.add_hfield(
            name="bumps",
            nrow=len(y),
            ncol=len(x),
            size=[np.ptp(x) / 2, np.ptp(y) / 2, np.ptp(z), 0.15],
            userdata=z.ravel().tolist(),
        )
        world.add_geom(
            name="mogul_snow",
            type=mujoco.mjtGeom.mjGEOM_HFIELD,
            hfieldname="bumps",
            pos=[x.mean(), y.mean(), z.min()],
            group=2,
            rgba=ICE,
            contype=0,
            conaffinity=0,
        )
    nodes = (
        course.samples() if not (course.bumps[0] or course.pipe) else np.empty((0, 2))
    )
    for (x, z), (end, height) in zip(nodes[:-1], nodes[1:], strict=True):
        pitch = math.atan2(z - height, end - x)
        length = math.hypot(end - x, height - z)
        depth = 0.16
        _box(
            world,
            [
                0.5 * (x + end) - depth * math.sin(pitch),
                0,
                0.5 * (z + height) - depth * math.cos(pitch),
            ],
            [0.5 * length, course.width * 0.5, depth],
            ICE,
            pitch,
        )
    if scenic and course.name == "big-air":
        for x in (-0.32, 6.0, 13.94):
            height, gradient = course.profile(x)
            _box(
                world,
                [x, 0, height + 0.002],
                [0.085, course.width / 2, 0.002],
                (0.08, 0.30, 0.61, 1),
                -math.atan(gradient),
            )
    for x in range(course.start, course.finish + 1, 5):
        for sign in (-1, 1):
            y = sign * (course.width / 2 - 0.25)
            z, _ = course.surface(x, y)
            _box(world, [x, y, z + 0.45], [0.022, 0.022, 0.49], INK)
            _box(
                world,
                [x, y - 0.19 * sign, z + 0.79],
                [0.015, 0.19, 0.14],
                ORANGE if sign == 1 else BLUE,
            )
    spec.add_texture(
        type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
        width=256,
        height=1536,
        rgb1=[0.08, 0.25, 0.49],
        rgb2=[0.71, 0.86, 0.99],
    )
    world.add_light(
        type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
        pos=[0, 0, 10],
        dir=[-0.16, 0.70, -1],
        diffuse=[0.65, 0.62, 0.59],
        specular=[0.055, 0.055, 0.055],
        castshadow=1,
    )
    spec.visual.headlight.ambient[:] = [0.41, 0.45, 0.52]
    spec.visual.headlight.diffuse[:] = [0.24, 0.24, 0.24]
    spec.visual.headlight.specular[:] = [0.028, 0.028, 0.028]
    spec.visual.quality.shadowsize = 2048
    spec.visual.map.znear = 0.01
    spec.visual.map.zfar = 60.0


def scene_cfg(course: Course, num_envs: int = 1, *, scenic: bool = False) -> SceneCfg:
    robot = g1.get_g1_robot_cfg()
    robot.spec_fn = partial(_ski_spec, length=course.pole_length)
    robot.collisions = (
        replace(g1.FULL_COLLISION, condim=1, priority=0, friction=None),
    )
    # Preserve mjlab's reflected inertia and motor torque limits. Use firmer
    # support gains at bent knees. The boots replace the ankle drives at compile time.
    gains = ((50, 2.5), (255, 10.0), (330, 12.0), (12, 0.6), (215, 9.0), (210, 8.0))
    actuators = tuple(
        replace(act, stiffness=kp, damping=kd)
        for act, (kp, kd) in zip(g1.G1_ARTICULATION.actuators, gains, strict=True)
    )
    robot.articulation = replace(g1.G1_ARTICULATION, actuators=actuators)
    z, grade = course.surface(course.start)
    pitch = -math.atan(grade)
    robot.init_state = EntityCfg.InitialStateCfg(
        pos=(course.start, 0, z + 0.77),
        rot=(math.cos(pitch / 2), 0, math.sin(pitch / 2), 0),
        joint_pos=STANCE.copy(),
        joint_vel={".*": 0.0},
    )
    return SceneCfg(
        num_envs=num_envs,
        entities={"robot": robot},
        extent=4.0,
        spec_fn=partial(_course_spec, course=course, scenic=scenic),
    )


def physics_cfg() -> MujocoCfg:
    return MujocoCfg(
        timestep=DT, integrator="implicitfast", iterations=6, ls_iterations=45
    )


def limits(robot: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Rotor inertia, peak torque, velocity rating and knee speed in motor order."""
    if robot == "t2":
        armature = [0.0281] * 4 + [0.0358941096, 0.01333560603]
        armature = (
            armature * 2
            + [0.0281, 0.0524116653, 0.0395142798]
            + ([0.017] + [0.0137] * 3 + [0.007209] * 3) * 2
            + [0.007209] * 2
        )
        effort = [135] * 4 + [132, 72]
        effort = (
            effort * 2 + [135, 144, 138] + [74, 60, 60, 60, 22, 22, 22] * 2 + [22, 22]
        )

        # Booster B7629-22, B6025-24, B6030-24 and B4522-35. The parallel
        # ankle and waist ratings include the serial-coordinate speed ratios.
        def speeds(
            hip: float, ankle: float, shoulder: float, small: float
        ) -> np.ndarray:
            rpm = (
                ([hip] * 4 + [0.7 * ankle, ankle]) * 2
                + [hip, 0.4 * ankle, 0.5 * ankle]
                + ([shoulder] + [ankle] * 3 + [small] * 3) * 2
                + [small] * 2
            )
            return np.array(rpm) * math.pi / 30

        rate = speeds(200, 227, 224, 177)
        knee = speeds(59, 123, 110, 122)
    elif robot == "h2":
        a, b, c, d = 0.025101925, 0.01017752, 0.003609725, 0.00425
        armature = (
            [a, a, b, a, 2 * c, 2 * c] * 2 + [b, 2 * c, 2 * c] + ([c] * 5 + [d, d]) * 2
        )
        # Use the smaller effort where SONIC and the manufacturer URDF
        # disagree, especially for the pitch and roll ankle drives.
        effort = (
            [360, 360, 264, 360, 66.88, 19] * 2
            + [120, 150, 150]
            + [75, 60, 60, 60, 60, 10, 10] * 2
        )
        rate = np.array([20] * 4 + [28.61, 100.7])
        rate = np.r_[rate, rate, [28.375] * 3, ([21.9] + [18.7] * 4 + [37.7, 37.7]) * 2]
        knee = rate.copy()
    else:
        raise ValueError("Expected a T2 or H2 serial articulation")
    return np.asarray(armature), np.asarray(effort), rate, knee


def serial_model(
    robot: str, course: Course, *, scenic: bool = False
) -> tuple[mujoco.MjSpec, mujoco.MjModel]:
    """Attach UniMorph's capsule model with its original mass properties and joint axes."""
    directory = Path(__file__).parents[1] / "assets" / robot
    spec = mujoco.MjSpec.from_file(str(directory / f"{robot}.xml"))
    spec.meshdir = str(directory / "assets")
    for item in [*spec.keys, *spec.sensors]:
        spec.delete(item)
    mount(spec, course.pole_length, robot)
    for geom in spec.geoms:
        if geom.group == 3:
            geom.condim = 1
            geom.priority = 0
            geom.conaffinity = 1
            geom.contype = 1
    for sensor, channel in (
        (mujoco.mjtSensor.mjSENS_GYRO, "imu_ang_vel"),
        (mujoco.mjtSensor.mjSENS_ACCELEROMETER, "imu_lin_acc"),
    ):
        spec.add_sensor(
            name=channel, type=sensor, objtype=mujoco.mjtObj.mjOBJ_SITE, objname="imu"
        )
    # The stock visual meshes close the visor over each nominal lens.
    # Model external standoffs so every depth ray clears the actual STL.
    # Both offsets are in the moving link frame, in metres.
    if robot == "t2":
        head = "head_pitch_link"
        # UniMorph measured T2 extrinsics rounded to mm + 32 mm forward.
        lens = [0.076 + 0.032, 0.041, 0.104]
        tilt = math.radians(48)
    else:
        head = "head_yaw_link"
        # Fixed-head H2 with a 6 mm extension from its URDF camera joint.
        lens = [0.08667 + 0.006, 0.03, 0.0099]
        tilt = math.radians(48)
    spec.body(head).add_camera(
        name="depth",
        pos=lens,
        xyaxes=(0, -1, 0, math.sin(tilt), 0, math.cos(tilt)),
        resolution=(WIDTH, HEIGHT),
        sensor_size=(WIDTH, HEIGHT),
        focal_pixel=(FX, FY),
        output=mujoco.mjtCamOutBit.mjCAMOUT_DEPTH,
    )
    inertia, force, _, _ = limits(robot)
    # Scale support impedance with the larger gravity and inertia loads.
    gain = 1.46 if robot == "t2" else 3.05
    kp = (
        np.asarray(
            [255, 330, 255, 330, 210, 210] * 2
            + [255, 215, 215]
            + [50] * 5
            + [12] * 2
            + [50] * 5
            + [12] * 2,
            dtype=float,
        )
        * gain
    )
    kd = (
        np.asarray(
            [10, 12, 10, 12, 8, 8] * 2
            + [10, 9, 9]
            + [2.5] * 5
            + [0.6] * 2
            + [2.5] * 5
            + [0.6] * 2
        )
        * gain**1.12
    )
    if robot == "t2":
        kp = np.r_[kp, 30.0, 30.0]
        kd = np.r_[kd, 1.9, 1.9]
    for i, name in enumerate(motor_names(robot)):
        joint = spec.joint(name)
        joint.armature = inertia[i]
        joint.actfrcrange = np.array([-force[i], force[i]])
        joint.actfrclimited = 1
        actuator = spec.add_actuator(
            name=name,
            target=name,
            trntype=mujoco.mjtTrn.mjTRN_JOINT,
            forcelimited=1,
            forcerange=[-force[i], force[i]],
        )
        actuator.set_to_position(kp=float(kp[i]), kv=float(kd[i]))
    world = mujoco.MjSpec()
    spec.option.timestep = DT
    spec.option.tolerance = world.option.tolerance
    spec.option.impratio = world.option.impratio
    world.compiler.degree = False
    world.attach(spec, prefix="robot/", frame=world.worldbody.add_frame())
    _course_spec(world, course, scenic)
    model = world.compile()
    physics_cfg().apply(model)
    model.opt.integrator = mujoco.mjtIntegrator.mjINT_DISCRETE
    model.opt.iterations = 40
    model.opt.jacobian = mujoco.mjtJacobian.mjJAC_DENSE
    return world, model
