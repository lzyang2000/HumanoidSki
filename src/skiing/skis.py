"""Ski planform shared by the snow solver, MuJoCo, depth camera and Blender."""

import numpy as np

# Lengths are in metres in the ski frame. The binding is the origin.
HALF_WAIST = 0.039
HALF_SHOULDER = 0.051
SHOULDER_X = 0.57
HALF_LENGTH = 0.72
SKI_HALF_THICKNESS = 0.012
PLATE_WIDTH = 0.072
LOCK_WIDTH = 0.076
ROCKER_X = (SHOULDER_X, 0.61, 0.66, 0.702, HALF_LENGTH)
RUNNING_JOINTS = (-0.36, -0.18, 0.0, 0.18, 0.36)


def ski_profile(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Half-width and rocker rise along the symmetric 102–78–102 mm ski."""
    distance = np.abs(x)
    depth = HALF_SHOULDER - HALF_WAIST
    radius = (SHOULDER_X**2 + depth**2) / (2 * depth)
    arc = HALF_WAIST + distance**2 / (radius + np.sqrt(radius**2 - distance**2))
    tip = np.interp(
        distance,
        [SHOULDER_X, 0.66, 0.702, HALF_LENGTH],
        [HALF_SHOULDER, 0.05, 0.042, 0.028],
    )
    rise = np.interp(distance, ROCKER_X, [0, 0.008, 0.019, 0.035, 0.045])
    return np.where(distance < SHOULDER_X, arc, tip), rise


def _mesh_x() -> np.ndarray:
    tips = np.array((*ROCKER_X[1:], 0.645))
    arc = np.linspace(-SHOULDER_X, SHOULDER_X, 49)
    return np.unique(np.r_[-tips, arc, RUNNING_JOINTS, tips])


def running_edge() -> np.ndarray:
    """One continuous underside rail of the ski mesh. Mirror y for the other."""
    x = _mesh_x()
    half, rise = ski_profile(x)
    return np.column_stack((x, half, rise - SKI_HALF_THICKNESS))


def _rings(x: np.ndarray, bottom: float, top: float, inset: float) -> np.ndarray:
    half, rise = ski_profile(x)
    return np.column_stack(
        (
            np.repeat(x, 4),
            ((half - inset)[:, None] * [-1, 1, 1, -1]).ravel(),
            (rise[:, None] + [bottom, bottom, top, top]).ravel(),
        )
    )


def collision_sections() -> np.ndarray:
    """Separate convex spans keep the concave waist out of a single hull.

    Split on the rocker bends and running surface. The longest circular
    chord is 210 mm, keeping the maximum lateral error below 0.41 mm.
    """
    tip = np.asarray(ROCKER_X)
    x = np.r_[-tip[::-1], RUNNING_JOINTS, tip]
    rings = _rings(x, -SKI_HALF_THICKNESS, SKI_HALF_THICKNESS, 0.0).reshape(-1, 4, 3)
    return np.concatenate((rings[:-1], rings[1:]), axis=1)


def ski_layer(
    bottom: float, top: float, *, inset: float = 0.0
) -> tuple[np.ndarray, np.ndarray]:
    """Return a closed mesh sharing the snow solver's running edges."""
    vertices = _rings(_mesh_x(), bottom, top, inset)
    rings = np.arange(len(vertices)).reshape(-1, 4)
    i = rings[:-1].ravel()
    j = np.roll(rings[:-1], -1, axis=1).ravel()
    sides = np.column_stack((i, j, j + 4, i + 4))
    return vertices, np.vstack((sides, rings[0, ::-1], rings[-1]))


def boot_cuff(robot: str, strap: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Fitted shin shell or top strap in binding coordinates."""
    from skiing.control import LEAN

    x, z, height, width, flare = {
        "g1": (-0.038, 0.086558, 0.180, 0.036, 0.040),
        "t2": (-0.042485, 0.070506, 0.194, 0.043, 0.050),
        "h2": (-0.040, 0.078, 0.218, 0.039, 0.042),
    }[robot]
    # The lower shell overlaps the heel. The top follows the braced shin.
    rings = (
        [(height - 0.026, flare + 0.003), (height - 0.010, flare + 0.004)]
        if strap
        else [
            (0.051, width * 1.12),
            (z + 0.017, width * 1.14),
            (height - 0.052, width),
            (height - 0.008, flare),
            (height, flare - 0.002),
        ]
    )
    angle = np.arange(24) * (2 * np.pi / 24)
    vertices = []
    for level, radius in rings:
        center = x + np.tan(LEAN) * (level - z) + 0.011
        vertices.extend(
            (center + 1.27 * radius * np.cos(a), radius * np.sin(a), level)
            for a in angle
        )
    ids = np.arange(len(vertices)).reshape(-1, len(angle))
    next_ids = np.roll(ids, -1, axis=1)
    a, b = ids[:-1].ravel(), next_ids[:-1].ravel()
    c, d = next_ids[1:].ravel(), ids[1:].ravel()
    sides = np.column_stack((a, b, c, a, c, d)).reshape(-1, 3)
    caps = [
        np.column_stack((np.full(len(row) - 2, row[0]), row[1:-1], row[2:]))
        for row in (ids[0, ::-1], ids[-1])
    ]
    return np.asarray(vertices), np.vstack((sides, *caps))
