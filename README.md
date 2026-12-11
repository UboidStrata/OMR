# OMR · Slip-aware off-road navigation

OMR (Online Monitoring, Reverting and Revising) is a PyBullet research simulator for a Husky-class rover. It estimates terrain support from synthetic range, appearance and wheel-slip observations. It can continue its route, plan from its current position, return to a previously reached waypoint, or recover traction with a bounded physical retreat.

This project includes 60 sand maps, several navigation profiles, persistent terrain mapping across drives, and tools for plotting distance and mechanical wheel work. [Project website](https://uboidstrata.github.io/OMR-research/)

## Try one mission

From this repository's root on Linux or Ubuntu WSL, install Python 3.11 and [uv](https://docs.astral.sh/uv/), then run:

```bash
uv sync --locked --python 3.11
uv run --locked python -m omr terrain-bank --check --all
uv run --locked python -m omr terrain-bank --maps L4_03 --out results/first-drive
```

The check validates all 60 maps without launching the simulator. The last command runs one Graded Continue mission. Open `results/first-drive/mission_results.csv` for the outcome, or add `--videos` to render a trajectory replay with FFmpeg. Use a fresh output directory when changing profiles, maps or seed.

## Pick a workflow

| Task | Command after `uv run --locked python -m omr` |
| --- | --- |
| List available commands | `--help` |
| Run OMR-B on severe sand | `terrain-bank --profile omr_b --maps L3_01 --out results/severe` |
| Run the four-pass profile | `escape heterogeneous-sweep --local-detours --out results/four-pass` |
| Check the Level 1–4 roaming setup | `roam --stage check --limit 1 --out results/roam-check` |
| Check the Level 5 held-out setup | `roam-level5 --check --limit 1 --out results/level5-check` |
| Preview a matched OMR/Nav2 comparison | `nav2-bank --plan --maps L4_06 --out results/nav2-plan` |

Use the [run guide](docs/USAGE.md) for output files, simulation costs, test commands and optional ROS 2 setup. The [architecture notes](docs/ARCHITECTURE.md) explain the differences between route revision, physical recovery, contact profiling and across-mission learning.

The optional evidence package has the same code and docs plus the experiment records indexed in the [evidence guide](docs/EVIDENCE.md). Generated run outputs go under `results/`.

Developed at Khalifa University by Ali Al-Behadili, Tasneem Ahmad and Mohammed Alameri. The Husky URDF files include Clearpath Robotics notices. See [LICENSE](LICENSE).
