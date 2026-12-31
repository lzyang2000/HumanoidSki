"""Analytic piste profiles. SI units, +X down the course."""

from dataclasses import dataclass, replace

import numpy as np


@dataclass(frozen=True)
class Halfpipe:
    """Flat bottom and two circular transitions opening into the runout."""

    half_flat: float
    radius: float
    height: float
    exit: float

    @property
    def span(self) -> float:
        return (self.height * (2 * self.radius - self.height)) ** 0.5


@dataclass(frozen=True)
class Course:
    name: str
    start: int
    speed: float
    finish: int
    width: float
    duration: float
    # (start x, start z, dz/dx, d²z/dx²), with the first/last pieces extended.
    pieces: tuple[tuple[float, float, float, float], ...]

    # Effective flex and steering gain in 1/m. All courses share the 78 mm waist.
    sidecut: float = 0.135
    pole_length: float = 0.79  # grip centre to tip in metres
    # Crest height, longitudinal and transverse pitches, and start of bump field.
    bumps: tuple[float, float, float, float] = (0.0, 1.0, 1.0, 0.0)
    pipe: Halfpipe | None = None
    entry_angle: float = 0.0

    @property
    def linked(self) -> bool:
        return self.pipe is not None or (
            self.name == "big-air" and self.finish > BIG_AIR.finish
        )

    def surface(self, x: float, y: float = 0.0) -> tuple[float, float]:
        if self.bumps[0] or self.pipe:
            height, slope, _ = self.snow(np.asarray(x), np.asarray(y))
            return float(height), float(slope)
        return self.profile(x)

    def profile(self, x: float) -> tuple[float, float]:
        """Return height and signed grade at a horizontal coordinate."""
        for piece in reversed(self.pieces):
            if x >= piece[0]:
                break
        x0, z, grade, curvature = piece
        dx = x - x0
        return z + dx * (grade + 0.5 * curvature * dx), grade + curvature * dx

    def snow(
        self, x: np.ndarray, y: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Height and both partial derivatives. Supports batched points."""
        pieces = np.asarray(self.pieces)
        i = np.searchsorted(pieces[1:, 0], x, side="right")
        x0, z0, g, k = np.moveaxis(pieces[i], -1, 0)
        dx = x - x0
        z = z0 + dx * (g + 0.5 * k * dx)
        gx = g + k * dx
        if self.pipe:
            wall = self.pipe
            # Flare the walls outwards at the exit without a step at the join.
            exit_dx = np.maximum(x - wall.exit, 0.0)
            s = abs(y) - wall.half_flat - 0.05 * exit_dx**2
            offset = np.clip(s, 0, wall.span)
            dz = np.sqrt(wall.radius**2 - offset**2)
            slope = np.where(s < wall.span, offset / dz, 0.0)
            return (
                z + (wall.radius - dz),
                gx - 0.1 * exit_dx * slope,
                np.sign(y) * slope,
            )
        if not self.bumps[0]:
            return z, gx, np.zeros_like(z)
        h, length, width, onset = self.bumps
        a = (np.pi / length) * np.maximum(x - onset, 0)
        s = np.sin(a)
        # A raised cosine in each direction. The ridge line shifts by half
        # a lateral period on alternate rows. The run-in joins at zero slope.
        b = (2 * np.pi / width) * y - (np.pi / 2) * s
        row = 0.58 + 0.42 * np.cos(b)
        ds = (np.pi / length) * np.cos(a)
        gx = gx + h * ds * s * (2 * row + (np.pi * 0.21) * s * np.sin(b))
        gy = -h * (0.84 * np.pi / width) * np.square(s) * np.sin(b)
        return z + h * np.square(s) * row, gx, gy

    def samples(self) -> np.ndarray:
        """Polyline used to draw the same surface as the dynamics kernel."""
        if self.bumps[0]:
            x = np.arange(self.start - 6, self.finish + 10.05, 0.10)
            return np.column_stack((x, self.snow(x, np.zeros_like(x))[0]))
        nodes = [self.start - 6]
        for index, (x, _, _, curvature) in enumerate(self.pieces):
            end = (
                self.pieces[index + 1][0]
                if index + 1 < len(self.pieces)
                else self.finish + 10
            )
            if curvature:
                nodes.extend(np.arange(x + 0.5, end, 0.5))
            nodes.append(end)
        return np.array([(x, self.surface(x)[0]) for x in nodes])


DOWNHILL = Course(
    name="downhill",
    start=0,
    speed=6.5,
    finish=110,
    width=22,
    duration=11.0,
    pieces=((0.0, 0.0, -0.205, 0.0),),
)

# The lip is the origin. The in-run curves continuously into a 19.8° kicker.
# Behind its trailing face there is a deck, a rounded knuckle and a steep
# landing, then a concave transition to the outrun.
BIG_AIR = Course(
    name="big-air",
    start=-18,
    speed=12.0,
    finish=30,
    width=12,
    duration=5.5,
    pieces=(
        (-18.0, 0.84, -0.25, 0.0),
        (-11.0, -0.91, -0.25, 0.061),
        (-1.0, -0.36, 0.36, 0.0),
        (0.0, 0.0, -2.1, 0.0),
        (0.5, -1.05, 0.0, 0.0),
        # Blend the deck into a 38.66° landing over eight metres. Near
        # x=14.75 m the surface is 4.90 m below the lip. This keeps the
        # component of the approach velocity normal to the snow small.
        (5.9375, -1.05, 0.0, -0.10),
        (13.9375, -4.25, -0.80, 0.0),
        (21.5, -10.30, -0.80, 0.62 / 12),
        (33.5, -16.18, -0.18, 0.0),
    ),
)

CARVING = Course(
    name="carving",
    start=0,
    speed=10.0,
    finish=84,
    width=30,
    duration=11.0,
    pieces=((0.0, 0.0, -0.105, 0.0),),
    pole_length=0.88,
)

SLALOM = Course(
    name="slalom",
    start=0,
    speed=6.9,
    finish=69,
    width=16,
    duration=11.5,
    pieces=((0.0, 0.0, -0.083, 0.0),),
    sidecut=0.250,
    pole_length=0.875,
)

MOGULS = Course(
    name="moguls",
    start=0,
    speed=5.3,
    finish=44,
    width=12,
    duration=12.0,
    pieces=((0.0, 0.0, -0.125, 0.0),),
    sidecut=0.195,
    pole_length=0.85,
    bumps=(0.28, 4.5, 3.4, 1.75),
)

STOP = Course(
    name="hockey-stop",
    start=0,
    speed=5.2,
    finish=22,
    width=16,
    duration=6.0,
    pieces=SLALOM.pieces,
    sidecut=SLALOM.sidecut,
    pole_length=SLALOM.pole_length,
)

HALFPIPE = Course(
    name="halfpipe",
    start=0,
    speed=14.3,
    finish=230,
    width=100,
    duration=23.0,
    pieces=(
        (0.0, 0.0, -0.16, 0.0),
        (61.0, -9.76, -0.16, 0.01),
        (77.0, -11.04, 0.0, 0.0),
    ),
    pipe=Halfpipe(1.6, 6.0, 4.5, 56.0),
    entry_angle=47.0,
    sidecut=0.165,
)
COURSES = {
    c.name: c for c in (DOWNHILL, CARVING, SLALOM, MOGULS, BIG_AIR, STOP, HALFPIPE)
}


def runout(course: Course) -> Course:
    """Continue the landing through a tangent transition onto level snow."""
    if course.name != "big-air" or course.finish != BIG_AIR.finish:
        raise ValueError("Extend an unmodified jump course")
    x, z, slope, _ = course.pieces[-1]
    length = 10.0
    pieces = (
        *course.pieces[:-1],
        (x, z, slope, -slope / length),
        (x + length, z + 0.5 * length * slope, 0.0, 0.0),
    )
    return replace(course, pieces=pieces, width=112, duration=24.0, finish=240)


def play_noise(name: str) -> float:
    """Use the same launch disturbances in playback and checkpoint selection."""
    return {"big-air": 0.01, "halfpipe": 0.001}.get(name, 0.12)


def course_for(robot: str, name: str, *, complete: bool = False) -> Course:
    """Fit the grip-to-tip length to the standing height of the skier."""
    base = COURSES[name]
    if complete and name == BIG_AIR.name:
        base = runout(base)
    length = base.pole_length * {"g1": 1.0, "t2": 1.10, "h2": 1.38}[robot]
    if robot == "h2" and name == "moguls":
        length = 1.25
    return replace(base, pole_length=length)
