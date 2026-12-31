"""Native 500 Hz checks, independent of the actor and learning objective."""

import mujoco
import numpy as np

from skiing.metrics import Metrics
from skiing.sim.clearance import body_clearance
from skiing.sim.model import DECIMATION, DT
from skiing.sim.rig import Rig


class Audit:
    def __init__(self, rig: Rig):
        self.rig = rig
        m, d = rig.model, rig.data
        n = round(rig.course.duration / DT)
        self.size = 0
        self.q = np.empty((n + 1, m.nq))
        self.v = np.empty((n + 1, m.nv))
        self.q[0], self.v[0] = d.qpos, d.qvel
        self.force = np.empty((n, m.nu))
        self.geo = np.empty((n, len(rig.geoms), 6))
        self.contact = np.zeros(n)
        self.reaction = np.empty((n, 2, 6))
        self.arm = np.empty((n, 2, 3))
        self.axes = np.empty((n, 2, 3, 3))
        self.load = np.empty((n, 2))
        self.poles = np.empty((n, 2))
        self.wanted = np.empty((n, m.nu))

    def record(self) -> None:
        # After mj_step2 the new state is available. Force, constraint and
        # geometry quantities still describe the step's starting configuration.
        rig, i = self.rig, self.size
        d = rig.data
        self.q[i + 1], self.v[i + 1] = d.qpos, d.qvel
        self.force[i] = d.actuator_force
        # The IMU accelerometer requests MuJoCo's post-constraint wrench.
        # Its moment is about the subtree COM in world axes.
        self.reaction[i] = d.cfrc_int[rig.pivots]
        self.arm[i] = d.xpos[rig.pivots] - d.subtree_com[rig.root]
        self.axes[i] = d.xmat[rig.skis].reshape(2, 3, 3)
        self.geo[i, :, :3] = d.geom_xpos[rig.geoms]
        self.geo[i, :, 3:] = d.geom_xmat[rig.geoms, 2::3]
        if d.ncon:
            self.contact[i] = max(0.0, -d.contact.dist.min())
        self.load[i] = rig.loads
        self.poles[i] = rig.pole_loads
        self.wanted[i] = rig.requested
        self.size += 1

    def reach(self, start: int, end: int) -> Metrics:
        """Check the palm against each convex span throughout the airborne tuck."""
        model = self.rig.model
        data = mujoco.MjData(model)
        palm = model.geom("robot/left_hand_collision").id
        rails = [
            i
            for i in range(model.ngeom)
            if model.geom(i).name.startswith("robot/left_rail")
        ]
        distances, angles = [], []
        for pose in self.q[start * DECIMATION : end * DECIMATION]:
            data.qpos[:] = pose
            mujoco.mj_fwdPosition(model, data)
            distances.append(
                min(
                    mujoco.mj_geomDistance(model, data, palm, rail, 1.0, None)
                    for rail in rails
                )
            )
            left, right = data.xmat[self.rig.skis, ::3]
            angles.append(np.degrees(np.arccos(np.clip(left @ right, -1.0, 1.0))))
        return {
            "palm_gap_mm": 1000 * min(distances),
            "reach_s": DT * int(np.count_nonzero(np.asarray(distances) < 0.025)),
            "ski_cross_deg": float(max(angles)),
            "cross_at_reach_deg": float(angles[np.argmin(distances)]),
        }

    def results(self) -> Metrics:
        rig, n = self.rig, self.size
        m = rig.model
        q = self.q[: n + 1, 7:]
        low, high = m.jnt_range[1:].T
        margin = np.minimum(q - low, high - q).min(0)
        speed = np.abs(self.v[: n + 1, 6:]) / rig.rates
        force = self.force[:n]
        effort = abs(force) / rig.effort
        penetration = self.contact[:n].max()
        clearance = body_clearance(m, self.geo[:n], rig.course).min()
        ok = (
            margin.min() >= 0
            and speed.max() <= 1
            and effort.max() <= 1.00001
            and penetration == 0
            and clearance > 0
        )
        # Shift each wrench to the upper ankle pivot, then resolve it in
        # ski axes. An ideal rigid cuff has no specified failure envelope.
        moment, load = np.split(self.reaction[:n], 2, axis=-1)
        torque = moment - np.cross(self.arm[:n], load)
        local = np.einsum("nsij,nsi->nsj", self.axes[:n], torque)
        result: Metrics = dict(
            peak_boot_force_n=float(np.linalg.norm(load, axis=-1).max()),
            peak_boot_moment_nm=float(np.linalg.norm(torque, axis=-1).max()),
            peak_boot_roll_nm=float(abs(local[..., 0]).max()),
            peak_boot_pitch_nm=float(abs(local[..., 1]).max()),
            physics_steps=n,
            min_joint_margin_deg=float(np.rad2deg(margin.min())),
            nearest_joint_limit=m.joint(1 + int(margin.argmin())).name.removeprefix(
                "robot/"
            ),
            fastest_joint=m.joint(1 + int(speed.max(0).argmax())).name.removeprefix(
                "robot/"
            ),
            physics_peak_speed_pct=float(100 * speed.max()),
            physics_peak_effort_pct=float(100 * effort.max()),
            saturated_time_s=float((effort.max(1) >= 0.99999).sum() * DT),
            deepest_self_contact_mm=float(1000 * penetration),
            physics_min_clearance_m=float(clearance),
            physics_peak_normal_bw=float(self.load[:n].sum(1).max() / rig.weight),
            peak_pole_load_n=float(self.poles[:n].max()),
        )
        if rig.name == "t2":
            rating = rig.rates[rig.v - 6]
            cap = rig.effort * (
                (rating - abs(self.v[:n, rig.v])) / (rating - rig.knee)
            ).clip(0, 1)
            error = abs(force - self.wanted[:n].clip(-cap, cap)).max()
            result["torque_speed_error_nm"] = float(error)
            result["saturated_time_s"] = float(
                (abs(self.wanted[:n]) > cap).any(1).sum() * DT
            )
            ok = ok and error < 1e-6
        result["within_limits"] = bool(ok)
        return {
            k: round(v, 6) if isinstance(v, float) else v for k, v in result.items()
        }
