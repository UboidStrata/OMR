# Architecture

The simulator advances physics at 120 Hz and runs the control loop at 10 Hz. LiDAR and terrain-appearance fusion run at 5 Hz. These are simulation rates.

```mermaid
flowchart TD
  S["Simulated sensors"] --> B["Belief and contact memory"]
  S --> F["Optional mobility forecast"]
  B --> P["Planner and commitment monitor"]
  P --> D["Continue, revise, or strategic return"]
  F --> D
  B --> R["Physical recovery supervisor"]
  R --> C["Checked command dispatch"]
  D --> C
  F --> C
  C --> S
```

- `omr/runner.py` owns the episode loop, command order, and evaluator. Ground truth is reserved for scoring in normal mode.
- `omr/mapping.py`, `traction.py`, and `profiling.py` hold geometry, slip evidence, and repeat-traverse contact memory.
- `omr/planner.py` searches by route cost. `monitor.py` and `strategies.py` compare the current commitment to revision and return options.
- `omr/control.py`, `mobility.py`, and `executive.py` track the path and check overrides against observed geometry. Physical recovery can take control independently of a strategic return. The estimated time reserve ranks observed reverse paths and does not certify that the vehicle can drive them.
- `omr/prediction.py` uses five consecutive eligible observations, ending at the current tick, to estimate deterioration over a 0.6-second horizon. It reads the previous dispatched command and measured signals. Its weights come from the archived controlled trials.
- `scripts/` contains entry points and research workflows. `configs/` contains experiment settings and small frozen inputs. Tests cover the active engine and reproducible contracts.

The original fixed and adaptive speed, local severity, forward and reverse recovery variants used different simulator, map, or controller revisions. The active profiles express related mechanisms on the common engine. Their mission scores require new matched evaluation.

The wheel-contact simulator represents traction with friction and drag. It does not model deformable sand or establish hardware safety.
