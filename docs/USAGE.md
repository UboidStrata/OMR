# Running OMR

Run these commands from the repository root after `uv sync --locked --python 3.11`. Linux or Ubuntu WSL is the supported environment. Install FFmpeg if you want replays. Simulation runs headless by default. For offline checks on an installed environment, `python -m omr …` also works.

## Sand bank

The bank has 12 maps per level. Levels 1–3 progress from mild to severe single patches. Level 4 mixes patch severities and shapes. Level 5 uses multiple dense hazards.

```bash
uv run --locked python -m omr terrain-bank --check --all
uv run --locked python -m omr terrain-bank --maps L4_03 --out results/l4-graded --videos
uv run --locked python -m omr terrain-bank --maps L4_03 --profile omr_b --out results/l4-omrb
```

The last two commands make a two-mission comparison on the same map, endpoints and sensor seed. Graded Continue can keep moving through supported sand while measured speed and slip remain stable and its continuation budget allows it. OMR-B is a separate comparator and a useful starting point for severe Level 3. The bank also exposes `combined_escape`, `goal_directed` and `graded_goal`. The ordinary `run` and `escape` commands use the main OMR runtime.

Select maps with `--maps`, entire levels with `--levels`, or all 60 with `--all`. The map arrays stay fixed when changing `--seed`. Choose `--mode crossing` for endpoints whose direct segment intersects a patch, `random` for endpoint sampling without that constraint, or `mixed` for a combination. Repeat the same command to resume verified runs. Use a fresh directory for different settings.

- `mission_results.csv` records one row per mission, including outcome, critical ticks, time, wheel work and distance.
- `level_summary.csv` aggregates by terrain level and across the selected maps.
- `missions/<map>/<profile>/` holds result, trace and checksum receipt. With `--videos` the rendered replay is under the map directory. `--camera` additionally captures and encodes the simulated chase view.
- A completed navigation failure remains an outcome. Worker or setup errors are recorded separately.

## Four-pass profiling and contact memory

```bash
uv run --locked python -m omr escape heterogeneous-sweep --local-detours --out results/four-pass
uv run --locked python -m omr escape plot-sweep --run results/four-pass
```

The first command is one continuous simulated mission with four alternating legs. The second redraws the saved run with zero new missions. The mission folder contains `pose_work.csv`, `contact_profile.csv.gz`, `result.json` and `trajectory_work.png`. The plot links pass changes, retreats and bypasses between panels. Positive wheel shaft work measures positive mechanical power integrated over time. It excludes battery and auxiliary loads. Use `python -m omr profile --help` for controlled scout-to-delivery experiments that isolate contact-memory reuse.

## Learning across missions

```bash
uv run --locked python -m omr roam --stage check --limit 1 --out results/roam-check
uv run --locked python -m omr roam --stage run --limit 1 --min-roams 2 --max-roams 2 --finals 1 --jobs 1 --no-videos --out results/roam-demo
uv run --locked python -m omr roam-level5 --check --limit 1 --out results/level5-check
uv run --locked python -m omr roam-level5 --limit 1 --jobs 1 --minutes 15 --no-videos --out results/level5-demo
```

Set an explicit map limit with `--limit` for larger roaming runs. The Level 1–4 example has two exploration runs and two execution arms for one held-out endpoint pair. It retains observations per map and admits limited local inference. The Level 5 example schedules five exploration runs and one held-out mission. It keeps direct evidence and requires support at both endpoints and across a connected corridor to follow a frozen route. If that search fails, the vehicle uses guarded online navigation initialized with retained memory. Progress and completed maps are written under `maps/`; the Level 5 command also writes aggregate CSVs. The wall-clock cap reserves time to collect results. Remove `--no-videos` to render replays.

## Matching against Nav2

```bash
uv run --locked python -m omr nav2-bank --plan --levels 3 4 --out results/nav2-plan
```

The plan enumerates 24 maps and 72 episodes without ROS or simulation. For a live comparison on Ubuntu, install ROS 2 Jazzy, Nav2 and PyYAML, source the ROS environment, then use a single map first:

```bash
source /opt/ros/jazzy/setup.bash
uv run --locked --with pyyaml python -m omr nav2-bank --maps L4_06 --out results/nav2-one
```

The bridge uses ROS's system Python while simulation uses the project environment. The independent Nav2 arm uses Regulated Pure Pursuit with 2.0 m/s desired speed and observation-derived terrain costs. The harness checks common terrain, simulator identity, initial sensor observations, schedules and command envelopes. A regenerated run is a new evaluation.

## Mobility prediction

```bash
uv run --locked python -m omr transition-study --stage plan --out results/transition-plan
uv run --locked python -m omr predictive-navigation --stage plan --out results/predictive-plan
```

Planning costs zero simulated trials. `traction-study --stage calibrate` collects and labels controlled slip/progress trials. To fit and validate the transition model from an existing complete calibration archive, use `transition-study --stage develop --history PATH_TO_CALIBRATION_ZIP --out results/transition-fit`. Fresh evaluation and predictive navigation are research workflows. Use their `--help` options for the protocol and inputs. Controlled predictor scores describe the specified forecast targets and do not measure navigation success.

## Tests

```bash
uv run --locked python -m unittest discover -s tests
uv run --locked python scripts/test_terrain.py
```

The unit suites use small fixtures. The terrain command isolates the benchmark runtime in separate test processes. Run the one-map smoke commands above to exercise PyBullet and the selected controller end to end. Larger campaigns require explicit map or level selection.
