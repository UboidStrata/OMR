# OMR

**OMR** studies off-road assumption monitoring and response. It is a research simulator for off-road navigation under uncertain terrain. A simulated Husky uses range, terrain-appearance, attitude, and wheel-slip observations to track a planned route. It can continue, revise the route, or return to an earlier decision point when the assumptions behind that route break down.

OMR runs headless in PyBullet. The same engine supports navigation, matched comparisons, terrain scouting, and optional traction experiments.

## Quickstart

From the repository root on Linux or Ubuntu WSL, use Python 3.11 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync --locked --python 3.11
uv run --locked python -m omr mission --list
uv run --locked python -m omr run --kind feshfesh --seed 101 --out results/first-run
```

The mission list runs zero simulations. The last command attempts one mission and writes the outcome to `results/first-run_summary.json`. A mission that fails to reach its goal is a valid result and returns exit code 1. Use a fresh output prefix for each independent run.

For the Combined Escape candidate, see the [test guide](docs/COMBINED_ESCAPE.md).

## What you can do

| Task | Command | Output |
| --- | --- | --- |
| Run an exact saved mission | `python -m omr mission --mission 0 --out results/saved-0` | Mission result and timing |
| Record a demo | `python -m omr video --mission 0 --out results/saved-0.mp4` | Map, telemetry, and camera video |
| Compare hypotheses on paired cases | `python -m omr compare --help` | Frozen case design, episode results, and paired summary |
| Scout terrain and assess contact memory | `python -m omr profile --help` | Spatial contact profiles and paired deliveries |
| Evaluate or tune policies | `python -m omr --help` | Benchmarks, diagnostics, calibration, and optional learning |

Use the project environment for these commands, for example `uv run --locked python -m omr compare --help`.

## Learn more

- [Using OMR](docs/USAGE.md) covers profiles, matched comparisons, and recording.
- [Architecture](docs/ARCHITECTURE.md) describes data flow, model assumptions, and recovery.
- [Reproducibility](docs/REPRODUCIBILITY.md) gives evidence boundaries and archive requirements.

## Development

```bash
uv run --locked python -m unittest discover -s tests
```

The repository contains the active code, small configuration and test fixtures, and the robot assets. Private research artifacts include archived benchmark source, raw trajectories, and release records. The Husky description carries the Clearpath Robotics BSD notice in its URDF files. The supplied OMR source has no project-level license file.
