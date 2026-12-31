"""Rigid ski boots. Preserve the G1 crank inertias at the closed linkage angles."""

from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from skiing.sim.model import BLUE, INK, SIDES, physics_cfg
from skiing.skis import boot_cuff

ANKLES = np.array([4, 5, 10, 11])


ANKLE_XML = Path(__file__).parents[1] / "assets" / "ankle" / "tendon_motors.xml"


def crank_angles(model: mujoco.MjModel, angles: np.ndarray) -> np.ndarray:
    """Close the G1 push rods at the fixed pitch and roll of each boot."""
    pitch, roll = angles.T
    ry = Rotation.from_euler("y", pitch[:, None])
    rx = Rotation.from_euler("x", roll[:, None])
    hip = model.body("left_ankle_pitch_link").pos
    offset = model.body("left_ankle_roll_link").pos
    motors = []
    for name, side in (("A", 1), ("B", -1)):
        key = f"left_ankle_{name}"
        crank = model.body(key + "_link")
        local = Rotation.from_quat(crank.quat, scalar_first=True)
        radius = model.site(key + "_rod").pos
        site = model.site(key + "_site").pos
        length = model.tendon_length0[model.tendon(key + "_pushrod").id]
        rolled = rx.apply(site)
        foot = ry.apply(rolled + offset)
        # In the crank frame the tip sweeps a circle in the yz plane.
        anchor = local.inv().apply(hip + foot - crank.pos)
        a = anchor @ radius
        b = anchor @ np.cross([1, 0, 0], radius)
        c = (np.sum(anchor**2, axis=1) + radius @ radius - length**2) / 2
        cosine = c / np.hypot(a, b)
        if np.any(abs(cosine) > 1 + 1e-10):
            raise ValueError(f"{key} cannot close at sample {np.argmax(abs(cosine))}")
        motor = np.arctan2(b, a) + side * np.arccos(cosine.clip(-1, 1))
        motor = np.arctan2(np.sin(motor), np.cos(motor))
        tip = Rotation.from_euler("x", motor[:, None]).apply(radius)
        rod = tip - anchor
        np.testing.assert_allclose(
            np.linalg.norm(rod, axis=1), length, rtol=0, atol=1e-10
        )
        motors.append(motor)
    return np.stack(motors, axis=1)


def add_cranks(spec: mujoco.MjSpec, pose: np.ndarray) -> None:
    """Mount the four crank bodies on the shin, with the right side mirrored."""
    source = mujoco.MjModel.from_xml_path(str(ANKLE_XML))
    angles = crank_angles(source, pose[ANKLES].reshape(2, 2) * [[1, 1], [1, -1]])
    for side, sign, leg in zip(SIDES, (1, -1), angles, strict=True):
        shin = spec.body(f"robot/{side}_knee_link")
        for name, angle in zip("AB", leg, strict=True):
            src = f"left_ankle_{name}"
            crank = source.body(src + "_link")
            low, high = source.joint(src + "_joint").range
            if not low <= angle <= high:
                raise ValueError(
                    f"The boot angle exceeds travel of {side} crank {name}"
                )
            local = Rotation.from_quat(crank.quat, scalar_first=True)
            rotation = local * Rotation.from_rotvec([angle * sign, 0, 0])
            assert isinstance(rotation, Rotation)
            shin.add_body(
                name=f"robot/{side}_ankle_{name}_link",
                pos=crank.pos * [1, sign, 1],
                quat=rotation.as_quat(scalar_first=True),
                explicitinertial=1,
                mass=crank.mass[0],
                inertia=crank.inertia,
                ipos=crank.ipos,
            )


def boot_shells(spec: mujoco.MjSpec, robot: str) -> None:
    """Show the fixed connection between each ski and shin in playback."""
    for part, color in (("shell", INK), ("strap", BLUE)):
        vertices, faces = boot_cuff(robot, strap=part == "strap")
        spec.add_mesh(
            name=part,
            uservert=vertices.ravel().tolist(),
            userface=faces.ravel().tolist(),
        )
        for side in SIDES:
            spec.body(f"robot/{side}_ski").add_geom(
                name=f"robot/{side}_boot_{part}",
                type=mujoco.mjtGeom.mjGEOM_MESH,
                meshname=part,
                rgba=color,
                group=2,
                contype=0,
                conaffinity=0,
                density=0,
            )


def brace(
    spec: mujoco.MjSpec, model: mujoco.MjModel, stance: np.ndarray
) -> mujoco.MjModel:
    """Fuse feet, ankle carriers and crank masses to the shin at the boot angle."""
    # The serial G1 uses unnamed linear tendons for coupled ankle limits.
    for i, tendon in enumerate(list(spec.tendons)):
        start = model.tendon_adr[i]
        ids = range(start, start + model.tendon_num[i])
        if all(
            model.wrap_type[k] == mujoco.mjtWrap.mjWRAP_JOINT
            and "_ankle_" in model.joint(model.wrap_objid[k]).name
            for k in ids
        ):
            spec.delete(tendon)
    for key in list(spec.keys):
        spec.delete(key)
    for actuator in list(spec.actuators):
        if "_ankle_" in actuator.target:
            spec.delete(actuator)
    for joint in list(spec.joints):
        if "_ankle_" not in joint.name:
            continue
        j = model.joint(joint.name)
        q = j.qposadr[0]
        a = stance[q]
        if not j.range[0] <= a <= j.range[1] or np.any(j.pos):
            raise ValueError(f"Invalid fixed angle or noncentral pivot at {joint.name}")
        body = spec.body(model.body(j.bodyid[0]).name)
        local = Rotation.from_quat(model.body_quat[j.bodyid[0]], scalar_first=True)
        rotation = local * Rotation.from_rotvec((a - model.qpos0[q]) * j.axis)
        assert isinstance(rotation, Rotation)
        body.quat = rotation.as_quat(scalar_first=True)
        spec.delete(joint)
    fixed = spec.compile()
    physics_cfg().apply(fixed)
    fixed.opt.integrator = mujoco.mjtIntegrator.mjINT_DISCRETE
    fixed.opt.iterations = 40
    fixed.opt.jacobian = mujoco.mjtJacobian.mjJAC_DENSE
    return fixed
