"""Static, visual-only geometry for native playback."""

import mujoco
import numpy as np
from scipy.ndimage import gaussian_filter1d

from skiing.course import Course


def backdrop(spec: mujoco.MjSpec, course: Course) -> None:
    """Keep all terrain outside the piste out of collision and depth queries."""
    rng = np.random.default_rng(28)
    start, end = course.start - 6, course.finish + 10
    edge = course.width / 2

    def mesh(
        name: str, xyz: np.ndarray, faces: np.ndarray, rgb: tuple[float, ...]
    ) -> None:
        spec.add_mesh(
            name=name,
            uservert=xyz.ravel().tolist(),
            userface=faces.ravel().tolist(),
            inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL,
            needhull=0,
        )
        spec.worldbody.add_geom(
            type=mujoco.mjtGeom.mjGEOM_MESH,
            meshname=name,
            group=1,
            rgba=(*rgb, 1),
            contype=0,
            conaffinity=0,
            density=0,
        )

    jump = course.name == "big-air"

    if course.pipe:
        pipe = course.pipe
        # Sample in wall angle so the steep lip gets as much detail as the
        # flat bottom. The long straight section needs only two cross sections.
        end_flare = pipe.exit + np.ceil(np.sqrt((edge - pipe.half_flat) / 0.05))
        x = np.r_[start, pipe.exit, np.arange(pipe.exit + 0.1, end_flare + 0.05, 0.1)]
        bottom = pipe.half_flat + 0.05 * np.maximum(0, x - pipe.exit) ** 2
        span = pipe.radius * np.sin(
            np.linspace(0, np.arccos(1 - pipe.height / pipe.radius), 72)
        )
        side = np.column_stack(
            (bottom[:, None] + span, np.maximum(bottom + pipe.span + 1, edge + 1))
        )
        y = np.column_stack((-side[:, ::-1], side))
        xx = np.broadcast_to(x[:, None], y.shape)
        z = course.snow(xx, y)[0]
        grid = np.arange(xx.size).reshape(xx.shape)
        a = grid[:-1, :-1].ravel()
        b = a + y.shape[1]
        faces = np.column_stack((a, b, a + 1, b, b + 1, a + 1))
        mesh("pipe_snow", np.stack((xx, y, z), axis=2), faces, (0.78, 0.84, 0.91))
        for sign in (-1, 1):
            lip = sign * (bottom + pipe.span + 0.12)
            rim = np.column_stack((lip - 0.11, lip + 0.11))
            u = np.broadcast_to(x[:, None], rim.shape)
            height = course.snow(u, rim)[0] + 0.009
            a = np.arange(len(x) - 1) * 2
            mesh(
                f"rim_{sign}",
                np.stack((u, rim, height), axis=2),
                np.column_stack((a, a + 2, a + 1, a + 2, a + 3, a + 1)),
                (0.04, 0.34, 0.76),
            )
        floor = course.profile(end_flare)[0]
        spec.worldbody.add_geom(
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[0.5 * (end + end_flare), 0, floor - 0.1],
            size=[0.5 * (end - end_flare), edge, 0.1],
            group=1,
            rgba=(0.78, 0.84, 0.91, 1),
            contype=0,
            conaffinity=0,
            density=0,
        )

    def base(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        snow = (
            course.snow(
                x.clip(start, end),
                np.full_like(x, edge) if course.pipe else np.zeros_like(x),
            )[0]
            - 0.23
        )
        distance = (abs(y) - edge).clip(min=0)
        if jump:
            # Grade the outrun into a wider valley outside the flags.
            hill = np.interp(
                x, [start, -11, 0, 12, 25, end], [2, -1.3, -3.5, -7.1, -15.5, -21]
            )
            snow = snow + (hill - snow) * (distance / 9).clip(max=1)
        return snow + distance**1.18 * 0.035

    columns = np.r_[
        start - 170,
        start - 70,
        start - 30,
        start - 5,
        np.arange(start, end, 0.5),
        end,
        end + 6,
        end + 30,
        end + 70,
        end + 170,
    ]
    side = np.array([edge, edge + 3, edge + 10, edge + 23, edge + 55, edge + 130])
    xx, yy = np.meshgrid(columns, np.r_[-side[::-1], side])
    zz = base(xx, yy)
    grid = np.arange(xx.size).reshape(xx.shape)
    bands = grid[:-1, :-1]
    if course.pipe:
        # The two banks rise above the channel. A face joining them would
        # hide the skier whenever the drone climbed above the lip.
        bands = bands[yy[:-1, 0] * yy[1:, 0] > 0]
    a = bands.ravel()
    b = a + len(columns)
    mesh(
        "valley",
        np.stack((xx, yy, zz), 2),
        np.column_stack((a, a + 1, b, b, a + 1, b + 1)),
        (0.66, 0.77, 0.87),
    )

    # Irregular radial folds give the distant ridges different silhouettes
    # and lighting as a chase camera moves along the run.
    n = 672
    angle = np.arange(n) * 2 * np.pi / n
    radius = (
        max(143, 88 + np.hypot((end - start) / 2, edge))
        + 12 * np.sin(7 * angle)
        + gaussian_filter1d(rng.normal(0, 8, n), 2, mode="wrap")
    )
    crest = (
        14
        + 8 * np.sin(5 * angle)
        + 6 * np.sin(13 * angle)
        + 3 * np.cos(26 * angle)
        + gaussian_filter1d(rng.normal(0, 5, n), 0.8, mode="wrap")
    )
    t = np.linspace(0, 1, 12)[:, None]
    r = radius - (1 - t) * 58
    z = -15 + (crest + 15) * t + rng.normal(0, 0.85, r.shape)
    xyz = np.stack(
        (r * np.cos(angle) + (start + end) / 2, r * np.sin(angle), z), axis=-1
    )
    a = np.arange(n * (len(t) - 1)).reshape(-1, n)
    b = np.roll(a, -1, axis=1)
    faces = np.stack((a, a + n, b, b, a + n, b + n), axis=-1)
    mesh("ridges", xyz, faces, (0.59, 0.69, 0.79))

    # Each tree uses the same radial topology. Batch all the crowns of a
    # given color in a single mesh.
    count = 286
    x = rng.uniform(start - 23, end + 24, count)
    y = rng.choice([-1, 1], count) * (edge + rng.uniform(3.4, 37, count))
    if jump:
        y += np.sign(y) * np.interp(x, [-15, -2, 20, 32], [0, 19, 19, 0])
    heights = rng.uniform(2.2, 6.9, count)
    roots = np.stack((x, y, base(x, y) - 0.3), axis=-1)
    n = 14
    angle = 2 * np.pi * np.arange(n) / n + rng.uniform(0, 1, (count, 1, 1))
    a = np.arange(count * 7 * 2 * n).reshape(count, 7, 2, n)[:, :, 0, :]
    b = np.roll(a, -1, axis=-1)
    faces = np.stack((a, b, a + n, b, b + n, a + n), axis=-1)
    levels = np.arange(7)[None, :, None]
    spread = (
        heights[:, None, None]
        * (0.20 - 0.023 * levels)
        * rng.uniform(0.54, 1.10, (count, 7, n))
    )
    for name, offset, rgb in [
        ("pine", 0.0, (0.102, 0.205, 0.25)),
        ("frost", 0.021, (0.62, 0.74, 0.84)),
    ]:
        radius = spread * (1 - offset * 1.8)
        h = heights[:, None, None]
        z = h * (
            0.12 + 0.115 * levels + offset + rng.uniform(-0.049, 0.049, radius.shape)
        )
        tip = h * (0.50 + 0.085 * levels + offset)
        skirt = np.stack((radius * np.cos(angle), radius * np.sin(angle), z), axis=-1)
        top = np.stack(
            (
                0.04 * radius * np.cos(angle),
                0.04 * radius * np.sin(angle),
                np.broadcast_to(tip, radius.shape),
            ),
            axis=-1,
        )
        xyz = roots[:, None, None, None, :] + np.stack((skirt, top), axis=2)
        mesh(name, xyz, faces, rgb)


def lighting(model: mujoco.MjModel, robot: str) -> None:
    from skiing.sim.model import visual_meshes

    # Keep the camera clip planes independent of the panorama radius.
    model.stat.extent = 4.0
    model.vis.map.znear = 0.012
    model.vis.map.zfar = 80
    model.vis.map.fogstart = 2.8
    model.vis.map.fogend = 43
    model.vis.map.shadowclip = 8.0
    model.vis.rgba.fog[:] = [0.72, 0.84, 0.95, 1]
    if robot == "g1":
        # mjlab adds a lab spotlight near the origin of the jump.
        model.light_active[model.light_type == mujoco.mjtLightType.mjLIGHT_SPOT] = False
        return
    # H2's yaw and elbow meshes include the full shells of the head, thighs
    # and arms. Reserve the dark finish for the short exposed joints.
    graphite = (
        ("wrist_pitch", "waist", "ankle_roll", "hip_roll")
        if robot == "h2"
        else (
            "wrist",
            "hip_roll",
            "shoulder_roll",
            "elbow_yaw",
            "ankle_roll",
            "waist",
            "head",
        )
    )
    shell = (0.92, 0.92, 0.94) if robot == "h2" else (0.53, 0.61, 0.70)
    for i in visual_meshes(model):
        mesh = model.mesh(model.geom_dataid[i]).name
        dark = any(key in mesh for key in graphite)
        model.geom_rgba[i, :3] = (0.11, 0.14, 0.19) if dark else shell
        if mesh.endswith("/logo"):
            model.geom_rgba[i, :3] = (0.95, 0.97, 1.0)
