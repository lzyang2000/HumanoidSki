"""Render a recorded run at real speed. Camera motion never enters control."""

import time
from pathlib import Path

import mujoco
import numpy as np
from scipy.ndimage import gaussian_filter1d

from skiing.camera import FAR, HEIGHT, NEAR, WIDTH
from skiing.control import CONTROL_DT, SETTLED_TRAVEL
from skiing.episode import Episode
from skiing.metrics import SPINS, Track, flight
from skiing.sim.model import DECIMATION
from skiing.sim.rig import Rig

CAMERAS = ("drone", "follow", "front", "side", "aerial")


def tracks(scene: mujoco.MjvScene, points: np.ndarray, loads: np.ndarray) -> None:
    """Draw only segments that carried weight at both ends."""
    kind = mujoco.mjtGeom.mjGEOM_CAPSULE
    blue = np.array([0.29, 0.54, 0.75, 1], np.float32)
    zero, identity = np.zeros(3), np.eye(3).ravel()
    for i in range(1, len(points)):
        for j in (0, 1):
            load = min(loads[i - 1, j], loads[i, j])
            if load < 15 or scene.ngeom >= scene.maxgeom:
                continue
            geom = scene.geoms[scene.ngeom]
            mujoco.mjv_initGeom(geom, kind, zero, zero, identity, blue)
            mujoco.mjv_connector(
                geom,
                kind,
                0.009 + min(float(load) / 20000, 0.018),
                points[i - 1, j],
                points[i, j],
            )
            scene.ngeom += 1


def jump_orbit(run: Track) -> np.ndarray:
    """Time an observer's flyby to actual liftoff and landing in the recording."""
    length = len(run.time)
    start, end = flight(run) or (0.38 * length, 0.70 * length)
    frames = [0, start, (start + end) / 2, end, length - 1]
    # Azimuth, elevation and range in metres relative to the center of mass.
    # A high view keeps both skis visible during spins. Inversions read
    # most clearly in profile against the sky.
    if run.mode in SPINS:
        path = (
            (30, -18, 6.1),
            (12, -12, 4.8),
            (-16, -32, 4.5),
            (-48, -35, 5.5),
            (-51, -43, 7.8),
        )
    elif run.mode == "backflip":
        path = (
            (143, -19, 5.7),
            (122, -9, 5.0),
            (91, 13, 4.8),
            (46, -19, 5.5),
            (14, -29, 6.6),
        )
    else:
        path = (
            (-8, -24, 6.3),
            (-47, -9, 5.0),
            (-86, 4, 4.6),
            (-131, -19, 5.4),
            (-151, -17, 6.2),
        )
    keys = np.array(path, dtype=float)
    if end < run.carve_tick < length - 1:
        # Rise above the S bends, then drop to a three-quarter view of the
        # braking edges. Keep the horizon still once both skis settle.
        frames[-1] = run.carve_tick
        braking = run.carve_tick < run.brake_tick < length - 1
        pivot = run.brake_tick if braking else length - 1
        frames.extend([(run.carve_tick + pivot) / 2, pivot])
        yaw = np.rad2deg(np.arctan2(*run.qvel[pivot, 1::-1]))
        side = -1 if run.brake_right else 1
        keys = np.vstack((keys, (-28, -52, 13.0), (yaw + side * 29, -23, 6.4)))
        if braking:
            frames.append(min(pivot + 110, length - 1))
            keys = np.vstack((keys, (yaw + side * 55, -13, 4.5)))
        keys[:, 0] = np.unwrap(keys[:, 0], period=360)
    orbit = np.column_stack(
        [np.interp(np.arange(length), frames, key) for key in keys.T]
    )
    return gaussian_filter1d(orbit, 7, axis=0, mode="nearest")


def pipe_orbit(run: Track, view: str) -> np.ndarray:
    """Keep the lens inside the channel as the skier changes walls."""
    pipe = run.course.pipe
    assert pipe is not None
    x, y, _ = gaussian_filter1d(run.com, 5, axis=0, mode="nearest").T
    wall = np.clip(y / (pipe.half_flat + pipe.span - 0.9), -1, 1)
    exit_fraction = np.clip((x - pipe.exit - 2) / 23, 0, 1)
    weight = exit_fraction**2 * (3 - 2 * exit_fraction)
    height = np.abs(wall)
    if view == "aerial":
        return np.column_stack((wall * 22 - 180, height * 7 - 73, 15 - 3 * height))
    if view == "side":
        direction = np.where(y < 0, -1.0, 1.0)
        return np.column_stack((direction * 90, height * 12 - 18, 5.3 - 0.5 * height))
    front = view == "front"
    angle = 180 - 46 * wall if front else 38 * wall
    elevation = -23 + 18 * height
    distance = 6.5 - 1.8 * height
    if view == "drone":
        near = np.clip((run.time[-1] - run.time) / 2, 0, 1)
        if run.brake_tick >= 0:
            near = np.clip((run.time[run.brake_tick] + 0.75 - run.time) / 2.7, 0, 1)
        near = near**2 * (3 - 2 * near)
        brake = -1 if run.brake_right else 1
        angle = 65 * wall * (1 - weight) + weight * brake * (60 - 87 * near)
        elevation = (-30 + 33 * height) * (1 - weight) - weight * (14 + 28 * near)
        distance = (7.1 - 2.85 * height) * (1 - weight) + weight * (4.4 + 5.6 * near)
    return np.column_stack((angle, elevation, distance))


class Camera:
    """Use the same viewing distances for all robots to preserve relative size."""

    def __init__(self, rig: Rig, run: Track, view: str):
        self.name = view
        self.jump = rig.course.name == "big-air"
        self.pipe = rig.course.pipe is not None
        self.bumps = rig.course.name == "moguls"
        self.brake = rig.course.name == "hockey-stop"
        self.centers = gaussian_filter1d(run.com, 3, axis=0, mode="nearest")
        self.line = run.bindings.copy()
        self.line[:, :, 2] = (
            rig.course.snow(self.line[:, :, 0], self.line[:, :, 1])[0] + 0.002
        )
        self.loads = run.loads
        if (self.brake or run.brake_tick >= 0) and view == "drone":
            # Keep a fixed snow landmark in view throughout the hold.
            settle = 0.85 if self.brake else run.time[run.brake_tick] + 0.85
            blend = np.clip((run.time - settle) / 1.35, 0, 1)
            blend = (blend**2 * (3 - 2 * blend))[:, None]
            self.centers += blend * (self.centers[-1] - self.centers)
        if self.pipe:
            self.orbit = pipe_orbit(run, view)
        if self.jump and view == "drone":
            self.orbit = jump_orbit(run)
        if self.bumps and view == "drone":
            self.centers[:, 1] = gaussian_filter1d(
                self.centers[:, 1], 22, mode="nearest"
            )
            self.centers[:, 2] = gaussian_filter1d(
                self.centers[:, 2], 5, mode="nearest"
            )

    def aim(self, cam: mujoco.MjvCamera, i: int) -> None:
        cam.lookat[:] = self.centers[i]
        if self.pipe:
            cam.azimuth, cam.elevation, cam.distance = self.orbit[i]
        elif self.name == "drone":
            u = i / max(1, len(self.centers) - 1)
            v = 0.5 - 0.5 * np.cos(np.pi * u)
            if self.jump:
                cam.azimuth, cam.elevation, cam.distance = self.orbit[i]
            elif self.brake:
                cam.azimuth, cam.elevation, cam.distance = 152, -16, 4.1
            elif self.bumps:
                cam.azimuth = 22 + 124 * v
                cam.elevation = -43 + 32 * v
                cam.distance = 7.8 - 3.0 * v
            else:
                cam.azimuth = 160 + 24 * np.sin(2 * np.pi * v)
                cam.elevation = -6 - 10 * np.sin(v * np.pi)
                cam.distance = 4.6 + 0.8 * v
        else:
            cam.azimuth, cam.elevation, cam.distance = {
                "follow": (14, -17, 5.5 if self.jump else 4.6),
                "front": (166, -7, 6.6 if self.jump else 5.2),
                "side": (92, -8, 5.1 if self.jump else 4.5),
                "aerial": (0, -66, 16.0),
            }[self.name]
            if self.name == "aerial":
                cam.lookat[0] -= 2.5

    def trail(self, scene: mujoco.MjvScene, i: int) -> None:
        scene.flags[mujoco.mjtRndFlag.mjRND_FOG] = 1
        # Move only the shadow map with the skier. Directional illumination
        # stays fixed in the world, including through an orbit.
        for light in scene.lights[: scene.nlight]:
            if light.castshadow:
                light.pos[:] = self.centers[i] - 7 * light.dir
        start = max(0, i - (240 if self.name == "aerial" else 90))
        if self.brake:
            start = 0
        tracks(scene, self.line[start : i + 1], self.loads[start : i + 1])


def visibility(opt: mujoco.MjvOption) -> None:
    opt.geomgroup[3] = 0
    opt.sitegroup[:] = 0
    opt.flags[mujoco.mjtVisFlag.mjVIS_TENDON] = 0
    opt.flags[mujoco.mjtVisFlag.mjVIS_CONSTRAINT] = 0


def depth_panel(episode: Episode, tick: int, height: int) -> np.ndarray:
    """Show the latest optical-Z packet received by the controller."""
    from PIL import Image, ImageDraw, ImageFont

    # A capture arrives one control tick later. The second tick following
    # capture still uses that frame, even though the next one is in transit.
    frames = episode.packets["depth"]
    z = frames[(tick - 1) // 2] if tick else np.zeros_like(frames[0])
    stops = [NEAR, 0.75, 1.3, 2.2, 3.6, FAR]
    colors = [
        (255, 236, 143),
        (253, 141, 63),
        (205, 72, 91),
        (102, 62, 137),
        (43, 112, 154),
        (62, 207, 220),
    ]
    rgb = np.stack(
        [np.interp(z, stops, channel) for channel in zip(*colors, strict=True)], -1
    )
    rgb[(z < NEAR) | (z > FAR)] = (9, 19, 30)
    scale = max(4, round(height / 112))
    width, rows = WIDTH * scale, HEIGHT * scale
    bar = 5 * scale
    panel = Image.new("RGB", (width, rows + 2 * bar), (9, 23, 38))
    panel.paste(
        Image.fromarray(rgb.astype(np.uint8)).resize(
            (width, rows), Image.Resampling.NEAREST
        ),
        (0, bar),
    )
    pen = ImageDraw.Draw(panel)
    font = ImageFont.load_default(size=round(2.1 * scale))
    decision = int(episode.scores["decision_tick"])
    label = episode.track.mode if 0 <= decision <= tick else "glide"
    if episode.track.course.pipe:
        for i, wall in enumerate(("first", "second"), 1):
            if 0 <= int(episode.scores.get(f"{wall}_decision_tick", -1)) <= tick:
                label = f"{i}  {episode.scores[f'{wall}_choice']}"
    if 0 <= episode.track.brake_tick <= tick:
        label = "hockey stop"
    elif 0 <= episode.track.carve_tick <= tick:
        label = "carving"
    pen.text(
        (scale, bar // 2),
        str(episode.scores["robot"]).upper(),
        font=font,
        anchor="lm",
        fill=(255, 160, 86),
    )
    pen.text((width - scale, bar // 2), label.upper(), font=font, anchor="rm")
    pen.text((scale, rows + bar + bar // 2), "DEPTH", font=font, anchor="lm")
    pen.text(
        (width - scale, rows + bar + bar // 2),
        "25 Hz",
        font=font,
        anchor="rm",
        fill=(126, 218, 232),
    )
    return np.asarray(panel)


def playback_ticks(episode: Episode, *, highlights: bool = False) -> np.ndarray:
    """Keep the run continuous and optionally trim the stationary tail."""
    run = episode.track
    ticks = np.arange(len(run.time))
    if not highlights or not run.course.linked or not episode.scores["passed"]:
        return ticks
    if not 0 < run.carve_tick < run.brake_tick < len(ticks):
        return ticks

    # Keep one second after both skis settle. The torso can still sway.
    xy = run.bindings[:, :, :2]
    travel = np.linalg.norm(xy - xy[-1], axis=2).max(axis=1)
    moving = np.flatnonzero(travel > SETTLED_TRAVEL)
    end = int(moving[-1]) + 1 + round(1 / CONTROL_DT) if moving.size else len(ticks)
    return ticks[:end]


def render(
    rig: Rig,
    episode: Episode,
    path: Path,
    view: str = "drone",
    height: int = 720,
    *,
    show_depth: bool = False,
    highlights: bool = False,
) -> None:
    """Encode actual 50 Hz poses with no interpolation, retries or time warp."""
    import imageio_ffmpeg

    if path.suffix.lower() != ".mp4":
        raise ValueError("Video output must end in .mp4")
    width = height * 16 // 9
    path.parent.mkdir(parents=True, exist_ok=True)
    model = rig.model
    model.vis.global_.offwidth = width
    model.vis.global_.offheight = height
    model.vis.global_.fovy = 36
    model.vis.quality.offsamples = 4
    cam = mujoco.MjvCamera()
    opt = mujoco.MjvOption()
    visibility(opt)
    camera = Camera(rig, episode.track, view)
    d = mujoco.MjData(model)
    writer = imageio_ffmpeg.write_frames(
        str(path),
        size=(width, height),
        fps=1 / CONTROL_DT,
        codec="libx264",
        quality=8,
        macro_block_size=1,
        output_params=["-movflags", "+faststart"],
    )
    with mujoco.Renderer(model, height, width, max_geom=2000) as renderer:
        writer.send(None)
        try:
            for i in playback_ticks(episode, highlights=highlights):
                d.qpos[:] = episode.poses[i * DECIMATION]
                mujoco.mj_forward(model, d)
                camera.aim(cam, i)
                renderer.update_scene(d, camera=cam, scene_option=opt)
                camera.trail(renderer.scene, i)
                frame = renderer.render()
                if show_depth:
                    panel = depth_panel(episode, i, height)
                    h, w = panel.shape[:2]
                    pad = round(0.03 * height)
                    frame[pad : pad + h, width - pad - w : width - pad] = panel
                writer.send(frame)
        finally:
            writer.close()


def view_run(
    rig: Rig,
    episode: Episode,
    view: str = "drone",
    *,
    show_depth: bool = False,
    highlights: bool = False,
) -> bool:
    """Play the run on the main thread. Space pauses, C orbits through cameras."""
    from contextlib import ExitStack

    import glfw

    model = rig.model
    model.vis.global_.fovy = 36
    data = mujoco.MjData(model)
    options, cam = mujoco.MjvOption(), mujoco.MjvCamera()
    visibility(options)
    scene = mujoco.MjvScene(model, maxgeom=2000)
    camera = Camera(rig, episode.track, view)
    ticks = playback_ticks(episode, highlights=highlights)
    paused = False
    elapsed = 0.0
    label = f"{rig.name.upper()}  /  {rig.course.name}     •     Space  pause     C  camera     D  depth     R  replay     Esc  exit"

    with ExitStack() as stack:
        if not glfw.init():
            raise RuntimeError(
                "Unable to open an OpenGL display. Use --headless or --video."
            )
        stack.callback(glfw.terminate)
        window = glfw.create_window(1280, 720, label, None, None)
        if not window:
            raise RuntimeError("GLFW could not create the playback window")
        stack.callback(glfw.destroy_window, window)
        glfw.make_context_current(window)
        glfw.swap_interval(1)
        context = mujoco.MjrContext(model, mujoco.mjtFontScale.mjFONTSCALE_100.value)
        stack.callback(context.free)
        mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_WINDOW.value, context)

        def keypress(
            _window: object, key: int, _scan: int, action: int, _mod: int
        ) -> None:
            nonlocal paused, elapsed, camera, show_depth
            if action != glfw.PRESS:
                return
            if key == glfw.KEY_ESCAPE:
                glfw.set_window_should_close(window, True)
            if key == glfw.KEY_SPACE:
                paused = not paused
            if key == glfw.KEY_D:
                show_depth = not show_depth
            if key == glfw.KEY_R:
                elapsed = 0.0
                paused = False
            if key == glfw.KEY_C:
                mode = CAMERAS[(CAMERAS.index(camera.name) + 1) % len(CAMERAS)]
                camera = Camera(rig, episode.track, mode)

        glfw.set_key_callback(window, keypress)
        previous = time.monotonic()
        while not glfw.window_should_close(window):
            now = time.monotonic()
            if not paused:
                elapsed += now - previous
            previous = now
            glfw.poll_events()
            frame = min(round(elapsed / CONTROL_DT), len(ticks) - 1)
            i = ticks[frame]
            data.qpos[:] = episode.poses[i * DECIMATION]
            mujoco.mj_forward(model, data)
            camera.aim(cam, i)
            mujoco.mjv_updateScene(
                model, data, options, None, cam, mujoco.mjtCatBit.mjCAT_ALL.value, scene
            )
            camera.trail(scene, i)
            viewport = mujoco.MjrRect(0, 0, *glfw.get_framebuffer_size(window))
            mujoco.mjr_render(viewport, scene, context)
            if show_depth and viewport.height >= 150 and viewport.width >= 160:
                panel = depth_panel(episode, i, viewport.height)
                h, w = panel.shape[:2]
                pad = round(0.03 * viewport.height)
                rect = mujoco.MjrRect(
                    viewport.width - w - pad, viewport.height - h - pad, w, h
                )
                mujoco.mjr_drawPixels(panel[::-1].copy().ravel(), None, rect, context)
            glfw.swap_buffers(window)
            if frame == len(ticks) - 1:
                return True
            if paused:
                glfw.wait_events_timeout(0.05)
            else:
                time.sleep(
                    max(0, now + (frame + 1) * CONTROL_DT - elapsed - time.monotonic())
                )
    return False
