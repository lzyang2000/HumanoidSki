"""Apply separately optimized rows of one common policy's intent embedding."""

import argparse
from pathlib import Path

import torch

from skiing.body import motor_names
from skiing.control import AERIAL, BRAKE, CARVE, INTENT_CODE, NAMES, TRICKS
from skiing.finish import RELEASE
from skiing.policy import load_policy


def limit_adduction(robot: str, bounds: torch.Tensor | None, limit: float) -> None:
    """Leave room to decelerate the inward hip swing at high angular rates."""
    if robot != "h2" or bounds is None or not 0 < limit < 0.47:
        raise ValueError("Expected an H2 hip adduction limit in (0, 0.47) rad")
    encoders = motor_names(robot)
    bounds[encoders.index("left_hip_roll_joint"), 0].clamp_min_(-limit)
    bounds[encoders.index("right_hip_roll_joint"), 1].clamp_max_(limit)


def merge(
    base: Path,
    output: Path,
    updates: list[tuple[str, Path]],
    *,
    adduction_limit: float | None = None,
    recovery_mix: float = 1.0,
    intent_mix: float = 1.0,
) -> None:
    """Reject mismatched bodies or motor backbones, keeping one shared GRU."""
    if not 0 < recovery_mix <= 1:
        raise ValueError("Blend recovery gains with a weight in (0, 1]")
    if not 0 < intent_mix <= 1:
        raise ValueError("Blend intent weights with a fraction in (0, 1]")
    state = torch.load(base, weights_only=True, map_location="cpu")
    rows = state["actor"]["option.weight"]
    for spec, path in updates:
        source = torch.load(path, weights_only=True, map_location="cpu")
        if spec == "wall-steer":
            # pipe_turns exports only the gains of the fitted pair of arcs.
            prior = state.get("wall", {}).get("steer")
            if (
                prior is None
                or not isinstance(source, torch.Tensor)
                or source.shape != prior.shape
                or source.dtype != prior.dtype
                or not source.isfinite().all()
            ):
                raise ValueError("Expected compatible halfpipe steering gains")
            state["wall"]["steer"] = source
            continue
        if source["robot"] != state["robot"] or source["options"] != NAMES:
            raise ValueError(f"Wrong platform or options in {path}")
        if any(
            source[k] != state[k]
            for k in ("canonical", "reliance", "width", "dt", "motors", "camera")
        ):
            raise ValueError(f"Motor configuration differs in {path}")
        # The launch and choice heads can be calibrated separately. The
        # visual code consumed by the GRU must have the same meaning.
        if any(
            not torch.equal(w, source["front"][key])
            for key, w in state["front"].items()
            if key.startswith("vision.")
        ):
            raise ValueError(f"Shared visual weights differ in {path}")
        for key, w in state["actor"].items():
            if key != "option.weight" and not torch.equal(w, source["actor"][key]):
                raise ValueError(f"Shared motor weights differ in {path}")
        if state["robot"] != "g1" and not torch.equal(
            source["bounds"], state["bounds"]
        ):
            raise ValueError("Platform command ranges must match")
        if spec == "release":
            runout = state.get("runout", {})
            if "steer" not in runout or "release" not in source.get("runout", {}):
                raise ValueError("Expected trained steering and an edge release")
            runout["release"] = source["runout"]["release"]
            if "across" in source["runout"]:
                runout["across"] = source["runout"]["across"]
            else:
                runout.pop("across", None)
            continue
        if spec == "recovery" or spec.startswith("recovery:"):
            if "recovery" not in source.get("runout", {}):
                raise ValueError("Expected trained landing recovery")
            runout = state.setdefault("runout", {})
            if "landing" in runout and not torch.equal(
                runout["landing"], source["runout"]["landing"]
            ):
                raise ValueError("Landing detectors must match")
            if spec == "recovery":
                for key in ("landing", "recovery"):
                    runout[key] = source["runout"][key]
                continue
            if "recovery" not in runout:
                raise ValueError("Train a recovery response for every jump first")
            for name in spec.split(":", 1)[1].split(","):
                index = TRICKS.index(name)
                runout["recovery"][index].lerp_(
                    source["runout"]["recovery"][index], recovery_mix
                )
            continue
        incoming = source["actor"]["option.weight"]
        if incoming.size(1) > rows.size(1):
            extra = incoming.size(1) - rows.size(1)
            rows = torch.nn.functional.pad(rows, (0, extra))
            state["actor"]["option.weight"] = rows
            for route in ("runout", "wall"):
                if "brake" in state.get(route, {}):
                    state[route]["brake"] = torch.nn.functional.pad(
                        state[route]["brake"], (0, extra)
                    )
        if spec in ("wall-release", "wall-brake"):
            key = spec.removeprefix("wall-")
            wall = state.get("wall", {})
            if "steer" not in wall or key not in source.get("wall", {}):
                raise ValueError(f"Expected a trained halfpipe exit and {key} gains")
            gain = source["wall"][key]
            if key == "brake":
                # Corrections are relative to the shared hockey-stop intent.
                extra = rows.size(1) - incoming.size(1)
                adjustment = (
                    torch.nn.functional.pad(incoming[BRAKE], (0, extra)) - rows[BRAKE]
                )
                gain = torch.nn.functional.pad(gain, (0, extra)) + adjustment
            if key == "release" and "projection" in wall:
                wall["projection"][RELEASE] = gain
            wall[key] = gain
            continue
        if spec == "halfpipe":
            if "wall" not in source or "steer" not in state.get("runout", {}):
                raise ValueError("Expected a wall policy and a trained runout")
            extra = rows.size(1) - incoming.size(1)
            if not torch.equal(
                rows[BRAKE], torch.nn.functional.pad(incoming[BRAKE], (0, extra))
            ):
                raise ValueError(
                    "Match the brake intent before transferring the halfpipe"
                )
            state["wall"] = source["wall"]
            if extra and "brake" in state["wall"]:
                state["wall"]["brake"] = torch.nn.functional.pad(
                    state["wall"]["brake"], (0, extra)
                )
            continue
        if spec == "runout-stop":
            if "release" not in state.get("runout", {}):
                raise ValueError("Train the carving exit before attaching its brake")
            # Both the flat-speed curriculum and a later refinement on
            # complete landings can supply the high-speed brake readout.
            correction = source.get("runout", {}).get("brake", 0)
            full = torch.nn.functional.pad(
                incoming[BRAKE] + correction, (0, rows.size(1) - incoming.size(1))
            )
            state["runout"]["brake"] = full - rows[BRAKE]
            continue
        if spec == "big-air":
            selected = list(TRICKS)
        elif spec == "ground":
            selected = [*NAMES[:AERIAL], *NAMES[BRAKE:]]
        elif spec in ("carving", "slalom", "downhill", "moguls", "hockey-stop"):
            selected = [s for s in NAMES if s.startswith(spec + "-")]
        else:
            selected = spec.split(",")
        for name in selected:
            idx = NAMES.index(name)
            if idx == CARVE:
                # The exit decoder learned its GRU history with this embedding.
                # Ground carving can be optimized independently after transfer.
                for route in ("runout", "wall"):
                    if "joints" in state.get(route, {}):
                        state[route].setdefault(
                            "carve_code", rows[idx, :INTENT_CODE].clone()
                        )
            previous = rows[idx].clone() if idx == BRAKE else None
            values = torch.nn.functional.pad(
                incoming[idx], (0, rows.size(1) - incoming.size(1))
            )
            rows[idx].lerp_(values, intent_mix)
            if previous is not None:
                for route in ("runout", "wall"):
                    if "brake" in state.get(route, {}):
                        state[route]["brake"] += previous
                        state[route]["brake"] -= rows[idx]
    # The full policy has no use for instructor gains after the two
    # recurrent readouts have been fit and the wall policy is attached.
    if any(name == "halfpipe" for name, _ in updates) and "joints" in state["runout"]:
        if "joints" not in state["wall"]:
            raise ValueError("Fit the recurrent halfpipe exit before export")
        for route in (state["runout"], state["wall"]):
            for key in ("recovery", "onset", "steer", "release", "glide", "across"):
                route.pop(key, None)
    state["encoders"] = motor_names(state["robot"])
    if adduction_limit is not None:
        limit_adduction(state["robot"], state.get("bounds"), adduction_limit)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, output)
    load_policy(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--recovery-mix",
        type=float,
        default=1.0,
        help="Fraction of incoming recovery gains for named aerials",
    )
    parser.add_argument(
        "--adduction-limit", type=float, help="Cap H2 hip adduction targets in radians"
    )
    parser.add_argument(
        "--take",
        nargs=2,
        metavar=("OPTIONS", "CHECKPOINT"),
        action="append",
        required=True,
        help="Use ground, a course, recovery[:TRICKS], release, runout-stop, wall-{steer,release,brake} or comma-separated intents.",
    )
    args = parser.parse_args()
    merge(
        args.base,
        args.output,
        [(group, Path(path)) for group, path in args.take],
        adduction_limit=args.adduction_limit,
        recovery_mix=args.recovery_mix,
    )


if __name__ == "__main__":
    main()
