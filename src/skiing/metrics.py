"""Independent motion checks in physical units. No policy or reward calls."""

import math
from dataclasses import dataclass

import numpy as np
from scipy.signal import savgol_filter

from skiing.control import (
    CONTROL_DT,
    HOLD_FROM,
    SETTLED_SECONDS,
    SETTLED_TRAVEL,
)
from skiing.course import BIG_AIR, CARVING, MOGULS, SLALOM, Course
from skiing.skis import SHOULDER_X

SPINS = ("360", "720")


@dataclass(frozen=True)
class Track:
    course: Course
    mode: str
    time: np.ndarray
    qpos: np.ndarray
    qvel: np.ndarray
    com: np.ndarray
    skis: np.ndarray
    bindings: np.ndarray
    velocity: np.ndarray
    torso: np.ndarray
    loads: np.ndarray
    torque: np.ndarray
    clearance: np.ndarray
    poles: np.ndarray
    tips: np.ndarray
    carve_tick: int = -1
    brake_tick: int = -1
    brake_right: bool = False

    @property
    def finished(self) -> bool:
        if self.course.linked or self.course.name == "hockey-stop":
            return bool(
                self.time[-1] >= self.course.duration - 0.001
                and self.clearance.min() > 0
                and np.all(abs(self.qpos[:, 1]) < self.course.width / 2)
            )
        return bool(
            self.qpos[-1, 0] >= self.course.finish
            and np.all(abs(self.qpos[:, 1]) <= self.course.width / 2 - 0.5)
            and np.all(self.qvel[:, 0] >= 1.2)
            and np.all(self.clearance > 0)
        )

    def segment(self, course: Course, span: slice) -> "Track":
        """View a continuous part of the track in the local piste frame."""
        return Track(
            course,
            self.mode,
            self.time[span],
            self.qpos[span],
            self.qvel[span],
            self.com[span],
            self.skis[span],
            self.bindings[span],
            self.velocity[span],
            self.torso[span],
            self.loads[span],
            self.torque[span],
            self.clearance[span],
            self.poles[span],
            self.tips[span],
        )


type Metrics = dict[str, float | int | str | bool]


@dataclass(frozen=True)
class Turns:
    # Angles are in degrees. Positive means turning left.
    edge: np.ndarray
    heading: np.ndarray
    slip: np.ndarray
    torso: np.ndarray
    forward: np.ndarray
    right_load: np.ndarray
    knee_diff: np.ndarray
    path_heading: np.ndarray
    radius: np.ndarray

    @property
    def mean_edge(self) -> np.ndarray:
        return self.edge.mean(1)


def turns(r: Track) -> Turns:
    """Project the actual velocity of each binding onto its local snow plane."""
    grade = r.course.pieces[0][2]
    norm = math.hypot(grade, 1)
    normal = np.array([-grade, 0, 1]) / norm
    fall_line = np.array([1, 0, grade]) / norm
    torso = np.arctan2(-r.torso[:, :, 1] @ normal, r.torso[:, :, 2] @ normal)
    forward = np.arcsin((-r.torso[:, :, 0] @ normal).clip(-1, 1))
    heading = np.arctan2(r.skis[:, :, 1, 0], r.skis[:, :, :, 0] @ fall_line)
    # The torso and track use the overall fall line. Each binding may be
    # crossing a different face of a bump, with its own longitudinal slope.
    local = normal
    if r.course.bumps[0] or r.course.linked:
        _, gx, gy = r.course.snow(r.bindings[:, :, 0], r.bindings[:, :, 1])
        local = np.stack((-gx, -gy, np.ones_like(gx)), axis=-1)
        local /= np.linalg.norm(local, axis=-1, keepdims=True)
    edge = np.arctan2(-(r.skis[..., 1] * local).sum(2), (r.skis[..., 2] * local).sum(2))
    lateral = np.cross(local, r.skis[..., 0])
    tangent = np.cross(lateral, local)
    slip = np.arctan2((r.velocity * lateral).sum(2), (r.velocity * tangent).sum(2))
    down, across = r.velocity @ fall_line, r.velocity[:, :, 1]
    path = np.unwrap(np.arctan2(across.mean(1), down.mean(1)))
    speed = np.hypot(across.mean(1), down.mean(1))
    if len(path) > 16:
        rate = savgol_filter(path, 17, 2, deriv=1, delta=CONTROL_DT)
    elif len(path) > 1:
        rate = np.gradient(path, CONTROL_DT)
    else:
        rate = np.zeros_like(path)
    return Turns(
        np.rad2deg(edge),
        np.rad2deg(heading),
        np.rad2deg(slip),
        np.rad2deg(torso),
        np.rad2deg(forward),
        r.loads[:, 1] / r.loads.sum(1).clip(min=1),
        np.rad2deg(r.qpos[:, 10] - r.qpos[:, 16]),
        np.rad2deg(path),
        speed / np.maximum(abs(rate), 1e-5),
    )


def edge_changes(time: np.ndarray, edge: np.ndarray) -> np.ndarray:
    """Find sustained edge reversals and the new inside ski at each switch."""
    # Hysteresis excludes momentary sign reversals on rough snow.
    tilted = np.flatnonzero(abs(edge) >= 12)
    switches = np.flatnonzero(np.diff(np.signbit(edge[tilted])))
    windows = []
    for i in switches:
        a, b = tilted[i : i + 2]
        k = a + np.argmin(abs(edge[a : b + 1]))
        if time[k] < 0.25 or time[-1] - time[k] < 0.24:
            continue
        windows.append((k, int(edge[b] < 0)))
    return np.asarray(windows, dtype=int).reshape(-1, 2)


def pole_plants(r: Track, edge: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Match single, released pole touches to measured, sustained edge changes.

    A left turn is initiated by a left pole touch. Reject plants on the
    wrong side of the skis, drags, and flickers around a flat base.
    """
    windows = edge_changes(r.time, edge)
    matches = []
    # Collect each contact once. The tip must land outboard of its binding.
    for side in (0, 1):
        active = r.poles[:, side] >= 1
        begin, end = (
            np.flatnonzero(np.diff(np.r_[False, active, False])).reshape(-1, 2).T
        )
        for a, b in zip(begin, end, strict=True):
            if a == 0 or b == len(active) or not 1 <= b - a <= 11:
                continue
            k = a + int(r.poles[a:b, side].argmax())
            idx = min(
                (i for i, (_, s) in enumerate(windows) if side == s),
                key=lambda i: abs(k - windows[i][0]),
                default=None,
            )
            if idx is None:
                continue
            delay = r.time[k] - r.time[windows[idx][0]]
            tip = r.tips[k, side] - r.bindings[k, side]
            x_axis = r.skis[k, side, :, 0]
            outward = np.cross([0, 0, 1], x_axis) * (1 - 2 * side)
            if (
                abs(delay) <= 0.24 + 1e-9
                and tip @ outward > 0.06
                and tip @ x_axis > -0.38
                and r.poles[k, side] >= 2
                and not any(j[0] == idx for j in matches)
            ):
                matches.append((idx, k, side))
    return windows, np.asarray(sorted(matches), dtype=int).reshape(-1, 3)


def _turn_metrics(r: Track) -> Metrics:
    t = turns(r)
    carve = r.course.name == CARVING.name
    short = r.course.name == SLALOM.name
    bumps = r.course.name == MOGULS.name
    threshold = 35 if carve else 23 if short else 8
    loaded = r.loads > 15
    edged = (abs(t.mean_edge) >= threshold) & loaded.any(1)
    sign = np.sign(t.mean_edge)
    outside = 0.5 + sign * (t.right_load - 0.5)
    # Count alternating, sustained turns where travel actually changes
    # direction. A rocking robot with straight tracks should score zero.
    boundaries = np.flatnonzero(np.diff(np.signbit(t.mean_edge))) + 1
    arcs = []
    changes = []
    for indices in np.split(np.arange(len(sign)), boundaries):
        high = indices[edged[indices]]
        if len(high) < (7 if short or bumps else 12):
            continue
        sweep = t.path_heading[indices[-1]] - t.path_heading[indices[0]]
        if sweep * sign[high[0]] < (20 if carve else 16 if short else 4):
            continue
        if arcs and sign[arcs[-1][-1]] == sign[high[0]]:
            continue
        if arcs:
            changes.append(r.time[high[0]] - r.time[arcs[-1][-1]])
        arcs.append(high)

    def mean(a: np.ndarray) -> float:
        return float(a[edged].mean()) if edged.any() else 0.0

    slip = abs(t.slip[loaded])
    slip_mean = float(slip.mean()) if len(slip) else 180.0
    outside_pct = 100 * mean(outside)
    apex = []
    for arc in arcs:
        # Average the most inclined fifth of each accepted turn equally.
        peak = abs(t.mean_edge[arc])
        apex.append(outside[arc[peak >= np.quantile(peak, 0.8)]].mean())
    radius = float(np.median(t.radius[edged])) if edged.any() else 0.0
    windows, plants = pole_plants(r, t.mean_edge)
    stamps = r.time[windows[:, 0]]
    timing = r.time[plants[:, 1]] - stamps[plants[:, 0]]
    period = float(np.median(np.diff(stamps))) if len(stamps) > 1 else 0
    heading = np.rad2deg(np.arctan2(r.torso[:, 1, 0], r.torso[:, 0, 0]))
    chest_rms = float(np.mean(heading**2) ** 0.5)
    pressure = r.poles[plants[:, 1], plants[:, 2]]
    contact = r.poles >= 1
    events = int(np.count_nonzero(contact & ~np.vstack(([False, False], contact[:-1]))))
    extra: Metrics = {
        "edge_changes": len(windows),
        "pole_contacts": events,
        "pole_plants": len(plants),
        "left_plants": int((plants[:, 2] == 0).sum()),
        "right_plants": int((plants[:, 2] == 1).sum()),
        "plant_rate_pct": 100 * len(plants) / max(len(windows), 1),
        "plant_precision_pct": 100 * len(plants) / max(events, 1),
        "plant_bias_s": float(timing.mean()) if len(timing) else 0.0,
        "plant_timing_mae_s": float(abs(timing).mean()) if len(timing) else 0.0,
        "median_plant_n": float(np.median(pressure)) if len(pressure) else 0.0,
        "turn_period_s": period,
        "chest_yaw_rms_deg": chest_rms,
    }
    quality = slip_mean < 3 and loaded.all(1).mean() > 0.90
    if carve:
        quality = (
            quality
            and len(arcs) >= 5
            and outside_pct >= 65
            and min(apex) >= 0.50
            and np.mean(apex) >= 0.65
            and mean(t.knee_diff * sign) >= 30
            and mean(abs(t.edge[:, 0] - t.edge[:, 1])) < 8
            and abs(t.mean_edge).max() >= 45
        )
    elif short:
        quality = (
            quality
            and len(arcs) >= 8
            and 0.48 <= period <= 1.05
            and 0 < radius < 8.4
            and abs(t.mean_edge).max() >= 35
            and outside_pct >= 60
            and mean(t.knee_diff * sign) >= 19
            and mean(abs(t.edge[:, 0] - t.edge[:, 1])) < 10
            and chest_rms < 18
            and abs(r.qpos[:, 1]).max() < 4
        )
    elif bumps:
        extra.update(_bump_metrics(r))
        quality = bool(extra["absorbed"]) and len(arcs) >= 5 and chest_rms < 24
    else:
        quality = (
            quality
            and len(arcs) >= 3
            and mean(t.forward) >= 25
            and np.linalg.norm(r.qvel[-1, :3]) >= 13.89
        )
    return {
        "success": r.finished and bool(quality),
        "linked_turns": len(arcs),
        "edge_change_s": float(np.median(changes)) if changes else 0.0,
        "edge_peak_deg": float(abs(t.mean_edge).max()),
        "edge_mean_deg": mean(abs(t.mean_edge)),
        "edge_difference_deg": mean(abs(t.edge[:, 0] - t.edge[:, 1])),
        "chest_lean_deg": mean(t.torso * sign),
        "chest_forward_deg": mean(t.forward),
        "knee_difference_deg": mean(t.knee_diff * sign),
        "outside_load_pct": outside_pct,
        "apex_outside_load_pct": float(100 * np.mean(apex)) if apex else 0.0,
        "weakest_apex_pct": float(100 * min(apex)) if apex else 0.0,
        "slip_mean_deg": slip_mean,
        "slip_p95_deg": float(np.percentile(slip, 95)) if len(slip) else 180.0,
        "ski_divergence_deg": float(abs(t.heading[:, 0] - t.heading[:, 1]).mean()),
        "both_loaded_pct": float(100 * loaded.all(1).mean()),
        "heading_range_deg": float(np.ptp(t.path_heading)),
        "radius_m": radius,
        **extra,
    }


def _bump_metrics(r: Track) -> Metrics:
    """Measure flexion over successive rows in the actual line, not the cue."""
    _, length, _, onset = r.course.bumps
    x = r.bindings[:, :, 0].mean(1)
    z = r.bindings[:, :, 2].mean(1) - r.course.pieces[0][2] * x
    knees = np.rad2deg(r.qpos[:, [10, 16]].mean(1))
    peaks, absorption, travel, changes = [], [], [], []
    for left in np.arange(onset, r.course.finish - length / 2, length):
        ids = np.flatnonzero((x >= left) & (x < left + length))
        if len(ids) < 8 or x[ids[-1]] < left + 0.87 * length:
            continue
        crest = ids[z[ids] >= np.quantile(z[ids], 0.75)]
        low = ids[z[ids] <= np.quantile(z[ids], 0.25)]
        peaks.append(z[crest].mean() - z[low].mean())
        absorption.append(knees[crest].mean() - knees[low].mean())
        travel.append(np.ptp(knees[ids]))
        changes.append(r.time[ids[0]])
    _, length, width, onset = r.course.bumps
    row = np.arange(onset + length / 2, min(x[-1], r.course.finish), length)
    center = np.interp(row, x, r.bindings[:, :, 1].mean(1))
    distance = abs(
        (center - width / 4 * (-1.0) ** np.arange(len(row)) + width / 2) % width
        - width / 2
    )
    shift = np.diff(center)
    contact = r.loads.sum(1) >= 15
    gaps = np.diff(np.flatnonzero(np.r_[True, contact, True])) - 1
    longest = float(gaps.max() * CONTROL_DT)
    flex = float(np.median(absorption)) if peaks else 0.0
    delta = float(np.median(travel)) if peaks else 0.0
    relief = float(np.median(peaks)) if peaks else 0.0
    ok = (
        len(peaks) >= 8
        and relief > 0.075
        and delta > 12
        and flex > 5
        and contact.mean() > 0.90
        and longest <= 0.2
        and abs(r.qpos[:, 1]).max() < 3
    )
    return {
        "absorbed": bool(ok),
        "crest_line_samples": len(row),
        "line_changes": int(np.count_nonzero(shift[:-1] * shift[1:] < 0)),
        "mean_row_shift_m": float(abs(shift).mean()) if shift.size else 0.0,
        "min_crest_offset_m": float(distance.min()) if distance.size else 0.0,
        "mean_crest_offset_m": float(distance.mean()) if distance.size else 0.0,
        "bump_rows": len(peaks),
        "median_bump_rise_m": relief,
        "crest_knee_flexion_deg": flex,
        "knee_travel_deg": delta,
        "any_ski_loaded_pct": float(100 * contact.mean()),
        "longest_airborne_s": longest,
        "bump_period_s": float(np.median(np.diff(changes)))
        if len(changes) > 1
        else 0.0,
    }


def flight(r: Track) -> tuple[int, int] | None:
    """Uninterrupted flight over the deck, ending at first ski contact."""
    x = r.qpos[:, 0]
    if x[-1] < 4:
        return None
    middle = int(np.argmax(x >= 4))
    contact = r.loads.sum(1) >= 5
    before = np.flatnonzero(contact[:middle])
    after = np.flatnonzero(contact[middle:])
    if contact[middle] or not len(before) or not len(after):
        return None
    return int(before[-1] + 1), int(after[0] + middle)


def _air_metrics(r: Track) -> Metrics:
    interval = flight(r)
    if interval is None:
        return {"success": False, "air_time_s": 0.0}
    i, j = interval
    time = r.time[j] - r.time[i]
    x = r.qpos[j, 0]
    _, grade = r.course.surface(x)
    pitch = np.unwrap(np.arctan2(-r.skis[:, :, 2, 0], r.skis[:, :, 0, 0]), axis=0)
    yaw = np.unwrap(np.arctan2(r.skis[:, :, 1, 0], r.skis[:, :, 0, 0]), axis=0)
    target = {"frontflip": 360, "backflip": -360}.get(r.mode, 0)
    spin = int(r.mode) if r.mode in SPINS else 0
    # Subtract the landing grade so even a full flip can land base-flat.
    # Projected pitch crosses a singularity as a spinning ski points
    # across the hill. Only unwrap the pitch of a commanded flip.
    landing_pitch = pitch[j] if target else np.arcsin((-r.skis[j, :, 2, 0]).clip(-1, 1))
    slope_pitch = np.rad2deg(landing_pitch + math.atan(grade))
    # During inversion, world yaw is singular. At touchdown use the
    # heading of each ski, and reserve unwrapped yaw for actual spins.
    landing_yaw = yaw[j] if spin else np.arctan2(r.skis[j, :, 1, 0], r.skis[j, :, 0, 0])
    aligned_yaw = np.rad2deg(landing_yaw)
    tilt_error = float(abs(slope_pitch - target).max())
    yaw_error = float(abs(aligned_yaw - spin).max())
    bilateral = (r.loads[j : j + 11].min(1) > 15).any()
    q = r.qpos[i:j, 7:]
    pose = {
        "tuck": q[:, [3, 9]].min(1).max() > 1.55,
        "spread": ((q[:, 1] - q[:, 7] > 1) & (q[:, 16] - q[:, 23] > 2)).any(),
        "shifty": abs(q[:, 12]).max() > 0.8,
    }.get(r.mode, True)
    ride = r.time[-1] - r.time[j]
    final_grade = r.course.surface(r.qpos[-1, 0])[1]
    normal = np.array([-final_grade, 0, 1]) / math.hypot(1, final_grade)
    chest_up = float(r.torso[-1, :, 2] @ normal)
    heading = np.arctan2(r.skis[-1, :, 1, 0], r.skis[-1, :, 0, 0])
    stable = chest_up > 0.75 and abs(heading).max() < math.radians(35)
    # In the last half second, project the front and rear running ends onto
    # the direction across the two skis. Keep the 100 mm stance criterion
    # comparable across skis. The 500 Hz audit separately rejects any overlap.
    tail = slice(max(j, len(r.time) - 25), None)
    axes = r.skis[tail, :, :, 0]
    across = np.cross(normal, axes.mean(1))
    across /= np.linalg.norm(across, axis=1, keepdims=True).clip(min=1e-6)
    spacing = ((r.bindings[tail, 0] - r.bindings[tail, 1]) * across).sum(1)
    angle = ((axes[:, 0] - axes[:, 1]) * across).sum(1)
    running_width = spacing - SHOULDER_X * abs(angle)
    clear = (running_width > 0.10).mean()
    supported = (r.loads[tail].min(1) > 15).mean()
    success = (
        r.finished
        and time >= 0.8
        and 10.5 < x < 21.5
        and bilateral
        and tilt_error < 26
        and yaw_error < 26
        and pose
        and ride >= 0.7
        and stable
        and clear >= 0.8
        and supported >= 0.7
    )
    axis = pitch if target else yaw
    return {
        "success": bool(success),
        "air_time_s": float(time),
        "takeoff_x_m": float(r.qpos[i, 0]),
        "touchdown_x_m": float(x),
        "ride_out_s": float(ride),
        "stable_exit": bool(stable),
        "exit_separated_pct": float(100 * clear),
        "exit_supported_pct": float(100 * supported),
        "exit_spacing_m": float(np.median(spacing)),
        "both_skis_landed": bool(bilateral),
        "pose_reached": bool(pose),
        "air_rotation_deg": float(np.rad2deg((axis[j] - axis[i]).mean())),
        "slope_corrected_pitch_deg": float(slope_pitch.mean()),
        "yaw_at_touchdown_deg": float(aligned_yaw.mean()),
        "pitch_error_deg": tilt_error,
        "yaw_error_deg": yaw_error,
        "knee_peak_deg": float(np.rad2deg(q[:, [3, 9]].mean(1).max())),
        "hip_spread_deg": float(np.rad2deg((q[:, 1] - q[:, 7]).max())),
        "waist_twist_deg": float(np.rad2deg(abs(q[:, 12]).max())),
    }


def evaluate(r: Track, weight: float) -> Metrics:
    """Measure motion separately from the substep mechanical audit."""
    values: Metrics = {
        "task": r.course.name,
        "mode": r.mode,
        "finished": r.finished,
        "duration_s": float(r.time[-1]),
        "peak_speed_kmh": float(3.6 * np.linalg.norm(r.qvel[:, :3], axis=1).max()),
        "exit_speed_kmh": float(3.6 * np.linalg.norm(r.qvel[-1, :3])),
        "end_x_m": float(r.qpos[-1, 0]),
        "end_y_m": float(r.qpos[-1, 1]),
        "max_lateral_m": float(abs(r.qpos[:, 1]).max()),
        "clearance_m": float(r.clearance.min()),
        "peak_normal_bw": float(r.loads.sum(1).max() / weight),
    }
    if r.course.linked:
        values.update(_linked_metrics(r, weight))
    elif r.course.name == "hockey-stop":
        values.update(
            _stop_metrics(r, weight, 0.0, r.mode.endswith("right"), HOLD_FROM)
        )
    else:
        values.update(
            _air_metrics(r) if r.course.name == BIG_AIR.name else _turn_metrics(r)
        )
    return {k: round(v, 4) if isinstance(v, float) else v for k, v in values.items()}


def _stop_metrics(
    r: Track, weight: float, approach_deg: float, right: bool, settling: float
) -> Metrics:
    """Check both skis against their own positions at the start of the hold."""
    tail = r.time >= r.course.duration - SETTLED_SECONDS - 1e-8
    grade = r.course.pieces[-1][2]
    downhill = np.array([1, 0, grade]) / math.hypot(1, grade)
    locations = np.stack((r.bindings @ downhill, r.bindings[..., 1]), axis=2)

    def travel(mask: np.ndarray) -> float:
        # Include any slide that reverses before the end. The torso can
        # sway over still skis.
        if not mask.any():
            return 0.0
        xy = locations[mask]
        return float(np.linalg.norm(xy - xy[0], axis=2).max())

    final_drift = travel(tail)
    heading = np.rad2deg(np.arctan2(r.skis[:, :, 1, 0], r.skis[:, :, :, 0] @ downhill))
    intended = approach_deg + (-90 if right else 90)
    error = abs((heading - intended + 180) % 360 - 180)
    peak = float(
        np.linalg.norm(r.qvel[tail if tail.any() else slice(None), :3], axis=1).max()
    )
    across = float(error[tail].max()) if tail.any() else 180.0
    stop = (
        r.finished
        and peak < 0.35
        and final_drift < SETTLED_TRAVEL
        and across < 15
        and np.min(r.torso[tail, 2, 2]) > 0.85
        and np.min(r.loads[tail].sum(1)) > 0.5 * weight
    )
    return dict(
        success=bool(stop),
        hold_duration_s=max(
            float(r.time[-1]) - r.course.duration + SETTLED_SECONDS, 0.0
        ),
        stop_speed_m_s=round(peak, 4),
        settling_travel_mm=1000 * travel(r.time >= settling - 1e-8),
        settled_travel_mm=1000 * final_drift,
        cross_slope_error_deg=round(across, 2),
    )


def wall_flights(r: Track) -> list[tuple[int, int]]:
    """Find sustained flights with takeoff and re-entry on the same wall."""
    pipe = r.course.pipe
    if pipe is None:
        return []
    free = (r.loads.sum(1) < 5) & (r.poles.sum(1) < 5)
    changes = np.flatnonzero(free[:-1] != free[1:]) + 1
    flights = []
    for start, end in zip(changes[:-1], changes[1:], strict=True):
        if not free[start] or r.time[end] - r.time[start] < 0.45:
            continue
        y = r.com[start : end + 1, 1]
        if np.min(y * np.sign(y[0])) > pipe.half_flat and r.com[end, 0] < pipe.exit:
            flights.append((int(start), int(end)))
    return flights


def check_wall_choices(
    track: Track, scores: Metrics, decisions: list[tuple[str, int]]
) -> bool:
    """Match both observed aerials to decisions made on their own approaches."""
    hits = wall_flights(track)
    matched = len(hits) == len(decisions) == 2
    for i, (name, tick) in enumerate(decisions):
        if tick >= len(track.time):
            # A completed GPU lane can keep receiving packets as its peers finish.
            name, tick = "none", -1
        label = ("first", "second")[i]
        scores[f"{label}_choice"] = name
        scores[f"{label}_decision_tick"] = tick
        matched = (
            matched
            and name != "none"
            and scores.get(f"{label}_trick") == name
            and (hits[0][1] if i else 0) < tick < hits[i][0]
        )
    return matched


def _wall_metrics(r: Track, flights: list[tuple[int, int]]) -> Metrics:
    pipe = r.course.pipe
    assert pipe is not None
    if len(flights) != 2:
        return {"success": False, "wall_hits": len(flights)}
    (a, b), (c, d) = flights
    # Height above the local lip at each binding. Both boots must clear it.
    grade = r.course.pieces[0][2]
    height = r.bindings[..., 2] - grade * r.bindings[..., 0] - pipe.height
    first = float(height[a:b].min(1).max())
    second = float(height[c:d].min(1).max())
    axis = r.skis[a:b, :, :, 1].mean(1)
    width = ((r.bindings[a:b, 0] - r.bindings[a:b, 1]) * axis).sum(1)
    hips = r.qpos[a:b, 7:]
    split = np.rad2deg(np.abs(hips[:, 0] - hips[:, 6]))
    along = r.skis[a:b, :, :, 0].mean(1)
    stride = np.abs(((r.bindings[a:b, 0] - r.bindings[a:b, 1]) * along).sum(1))
    knees = np.rad2deg(r.qpos[c:d, [7 + 3, 7 + 9]]).mean(1)
    waist = np.rad2deg(np.abs(r.qpos[c:d, 7 + 12]))
    cosine = (r.skis[c:d, :, :, 0] * r.torso[c:d, None, :, 0]).sum(2)
    twist = np.rad2deg(np.arccos(cosine.clip(-1, 1))).mean(1)
    opposite = r.com[a, 1] * r.com[c, 1] < 0
    durations = r.time[[b, d]] - r.time[[a, c]]
    # Classify the observed motion independently of the two decisions.
    first_trick = second_trick = "none"
    if np.sum((split > 60) & (stride > 0.38)) * CONTROL_DT >= 0.12:
        first_trick = "daffy"
    elif np.sum(width > 0.8) * CONTROL_DT >= 0.12:
        first_trick = "spread"
    if np.sum((knees > 89) & (waist < 50)) * CONTROL_DT >= 0.12:
        second_trick = "tuck"
    elif np.sum((waist > 55) & (twist > 35)) * CONTROL_DT >= 0.12:
        second_trick = "shifty"
    landed = (
        opposite
        and min(first, second) > 0
        and min(durations) > 0.55
        and first_trick != "none"
        and second_trick != "none"
        and np.all(r.clearance[: d + 1] > 0)
    )
    return dict(
        success=bool(landed),
        wall_hits=len(flights),
        opposite_walls=bool(opposite),
        first_air_s=float(durations[0]),
        second_air_s=float(durations[1]),
        first_lip_m=first,
        second_lip_m=second,
        peak_spread_m=float(width.max()),
        first_trick=first_trick,
        second_trick=second_trick,
        hip_split_deg=float(split.max()),
        fore_aft_split_m=float(stride.max()),
        knee_tuck_deg=float(knees.max()),
        waist_twist_deg=float(waist.max()),
        ski_twist_deg=float(twist.max()),
    )


def _linked_metrics(r: Track, weight: float) -> Metrics:
    """Grade the aerials, then the carved runout and the final pivot."""
    if r.course.pipe:
        hits = wall_flights(r)
        values = _wall_metrics(r, hits)
        interval = hits[-1] if len(hits) == 2 else None
        end = np.flatnonzero(r.com[:, 0] >= r.course.pipe.exit)
    else:
        end = np.flatnonzero(r.qpos[:, 0] >= BIG_AIR.finish)
        air = r.segment(BIG_AIR, slice(0, int(end[0]) + 1 if len(end) else None))
        values = _air_metrics(air)
        interval = flight(air)
    start, stop = r.carve_tick, r.brake_tick
    values.update(
        landed=values["success"],
        success=False,
        carve_tick=start,
        brake_tick=stop,
        carved=False,
        stopped=False,
    )
    if (
        interval is None
        or not len(end)
        or not interval[1] < start < stop < len(r.time)
        or stop - start < 50
    ):
        return values
    # The first turn can start on the concave transition while the robot
    # is still under load. Require the pivot and hold to be on the flat.
    run = r.segment(r.course, slice(start, stop + 1))
    t = turns(run)
    # Follow the mean velocity of the two bindings. A sideways hip swing
    # does not count as steering. Suppress transient reversals under load.
    velocity = run.velocity.mean(1)[:, :2]
    path = np.rad2deg(np.unwrap(np.arctan2(velocity[:, 1], velocity[:, 0])))
    path = savgol_filter(path, 21, 2)
    speed = np.linalg.norm(run.velocity.mean(1), axis=1)
    before = float(np.mean(speed[:10]))
    after = float(np.mean(speed[-10:]))
    loaded = run.loads.sum(1) > 0.35 * weight
    edge = savgol_filter(t.mean_edge, 15, 2)
    split = np.flatnonzero(np.diff(np.signbit(edge))) + 1
    arcs = []
    engaged = []
    for idx in np.split(np.arange(len(edge)), split):
        sign = 1 if edge[idx[0]] > 0 else -1
        turn = (path[idx[-1]] - path[idx[0]]) * sign
        if np.sum((abs(edge[idx]) >= 12) & loaded[idx]) < 10:
            continue
        # A short alignment turn still holds an edge. Measure the glide
        # from its release even if the heading changed by less than 15°.
        engaged.extend(idx[(abs(edge[idx]) >= 8) & loaded[idx]])
        if turn >= 15 and (not arcs or arcs[-1] != sign):
            arcs.append(sign)
    sweep = float(np.ptp(path))
    slip = abs(t.slip[run.loads > 15])
    skid = float(np.median(slip)) if slip.size else 180.0
    carved = (
        len(arcs) >= 2
        and sweep >= 40
        and np.max(abs(edge)) >= 25
        and skid < 10
        and before - after > 2
        and after > 2
        and np.min(r.bindings[stop:, :, 0]) >= r.course.pieces[-1][0]
    )
    # Level snow has no fall line. Use the measured direction of approach
    # immediately before the brake command as the local forward axis.
    direction = float(np.mean(path[-8:]))
    parking = _stop_metrics(
        r, weight, direction, r.brake_right, float(r.time[stop]) + 2
    )
    values.update(parking)
    if engaged:
        values.update(
            first_edge_s=float(run.time[engaged[0]] - r.time[interval[1]]),
            glide_before_brake_s=float(r.time[stop] - run.time[engaged[-1]]),
        )
    values.update(
        success=bool(values["landed"] and carved and parking["success"]),
        carved=bool(carved),
        stopped=parking["success"],
        runout_turns=len(arcs),
        runout_heading_range_deg=sweep,
        runout_slip_deg=skid,
        runout_peak_edge_deg=float(np.max(abs(edge))),
        carve_speed_m_s=before,
        brake_speed_m_s=after,
        brake_direction_deg=direction,
        brake_right=r.brake_right,
        braking_start_s=float(r.time[stop]),
        carving_start_s=float(r.time[start]),
        touchdown_to_carve_s=float(r.time[start] - r.time[interval[1]]),
    )
    return values
