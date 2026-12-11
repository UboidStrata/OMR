"""
OMR — Online Monitoring, Reverting and Revising of robot decisions
for off-road autonomous driving (ROBO 755 project, Khalifa University).

Package layout
  terrain.py     procedural desert terrain, hidden hazards, scenario generators
  sim.py         PyBullet software-in-the-loop world: UGV, LiDAR, camera, IMU, slip
  mapping.py     uncertainty-aware belief map (geometry + terrain class + proprioception)
  planner.py     risk-aware A* global planner, diverse alternatives, decision points,
                 pure-pursuit / MPPI local tracker
  monitor.py     plan-assumption snapshots, CUSUM sequential evidence, meta-decision
  strategies.py  decision policies: periodic replanning, fixed threshold, reactive, OMR
  runner.py      episode loop, logging, metrics
  viz.py         frames, video, plots
"""
__version__ = "0.1.0"

# Reuse the bundled policy helpers for world generation.
from pathlib import Path
__path__.append(str(Path(__file__).resolve().parents[2] / "decision/omr"))
