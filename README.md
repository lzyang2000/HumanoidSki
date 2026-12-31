# Humanoid skiing

[Website and interactive demo](https://humanoidski.github.io/)

![Me on snow alongside simulated G1, T2 and H2 robots carving at 1×](docs/comparison.gif)

[G1](src/skiing/models/g1.pt?raw=true), [T2](src/skiing/models/t2.pt?raw=true) and [H2](src/skiing/models/h2.pt?raw=true) each use one policy to ski and choose tricks autonomously from depth, IMU and joint readings. After landing, the policy carves to slow down, glides and brakes.

## Play

Use [uv](https://docs.astral.sh/uv/) on x86-64 Linux. Add `--seed 42` to repeat a run.

```bash
uv run --locked --extra cpu ski play --runs 5 --show-depth --highlights
```

## Train

Train G1 from scratch in 4,096 parallel environments, then transfer to T2 and H2. Use a fresh output directory.

```bash
uv run --locked --extra cu130 bash scripts/train.sh outputs/ski
uv run --locked --extra cu130 ski play g1 --input outputs/ski/g1.pt
```

For CUDA 12.6, replace `cu130` with `cu126` (untested).

## Skills

Each row shows three autonomous runs at 1×. The insets show the depth frames each policy used.

The snow kernel integrates pressure and friction along both curved ski edges. MuJoCo runs at 500 Hz with checks for joint limits, speed, torque and collisions.

**Carving**

![G1, T2 and H2 carving](docs/skills/carving.gif)

**Downhill**

![G1, T2 and H2 skiing downhill](docs/skills/downhill.gif)

**Short turns**

![G1, T2 and H2 linking short turns](docs/skills/short-turns.gif)

**Moguls**

![G1, T2 and H2 weaving through moguls](docs/skills/moguls.gif)

**Halfpipe**

![G1, T2 and H2 on opposite walls of a halfpipe](docs/skills/halfpipe.gif)

**Straight air**

![G1, T2 and H2 jumping straight](docs/skills/straight.gif)

**Tuck**

![G1, T2 and H2 tucking in flight](docs/skills/cross-tuck.gif)

**Spread eagle**

![G1, T2 and H2 spreading their skis in flight](docs/skills/spread.gif)

**Shifty**

![G1, T2 and H2 twisting their skis across the flight path](docs/skills/shifty.gif)

**Front flip**

![G1, T2 and H2 flipping forward](docs/skills/frontflip.gif)

**Backflip**

![G1, T2 and H2 flipping backward](docs/skills/backflip.gif)

**360°**

![G1, T2 and H2 spinning once](docs/skills/360.gif)

**720°**

![G1, T2 and H2 spinning twice](docs/skills/720.gif)
