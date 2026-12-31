"""Shared motor coordinates, control rate and options, in SI units."""

CONTROL_DT = 0.02
MOTORS = 29
INTENT_CODE = 32
LEG = ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")
ARM = (
    "shoulder_pitch",
    "shoulder_roll",
    "shoulder_yaw",
    "elbow",
    "wrist_roll",
    "wrist_pitch",
    "wrist_yaw",
)
JOINT_NAMES = tuple(
    f"{side}_{name}_joint"
    for names, sides in [
        (LEG, ("left", "right")),
        (("yaw", "roll", "pitch"), ("waist",)),
        (ARM, ("left", "right")),
    ]
    for side in sides
    for name in names
)
MIRROR_JOINTS = (*range(6, 12), *range(6), 12, 13, 14, *range(22, 29), *range(15, 22))
MIRROR_SIGNS = tuple(-1 if "roll" in s or "yaw" in s else 1 for s in JOINT_NAMES)
TRICKS = ("straight", "tuck", "spread", "shifty", "frontflip", "backflip", "360", "720")
# 15 degrees of forward lean. The pelvis is level with the running surface.
LEAN = 0.2617993877991494
WAIST = 0.24
KNEE = 0.68
BASE = (
    *((LEAN - KNEE, 0.0, 0.0, KNEE, -LEAN, 0.0) * 2),
    0.0,
    0.0,
    WAIST,
    -0.18,
    0.42,
    0.0,
    0.25,
    0.0,
    0.0,
    0.0,
    -0.18,
    -0.42,
    0.0,
    0.25,
    0.0,
    0.0,
    0.0,
)

STYLES = ("downhill", "carving", "slalom", "moguls", "big-air")
AERIAL = 8
WAIT = AERIAL + len(TRICKS)
BRAKE = WAIT + 1
STOP_TICK = 20
HOLD_FROM = 2.4
SETTLED_SECONDS = 2.0
HOLD_TRAVEL = 0.01
SETTLED_TRAVEL = 0.0025
NAMES = (
    tuple(f"{style}-{side}" for style in STYLES[:-1] for side in ("left", "right"))
    + TRICKS
    + ("glide", "hockey-stop-left", "hockey-stop-right")
)
CARVE = NAMES.index("carving-left")
