#!/usr/bin/env python3
"""Shared Nov16 OMR sensor fusion for a Nav2 *augmented* baseline.

Consumes exclusively the same native OffroadSim 3-D LiDAR, semantic reports,
wheel odometry and IMU that the original OMR policy consumes. Does not read
Terrain.soft/H/rock/hidden or simulator's evaluation truth. The simulator's
synthetic semantic sensor itself uses physical truth, exactly as in OMR.

This shared map is a comparison control, NOT an independent Nav2 algorithm.
The reduction to OccupancyGrid costs is explicitly parameterized, not identical
to OMR's route-risk scoring. No OMR supervisor, monitor-triggered spatial
hypothesis, strategic return, or controller is transferred.
"""
from __future__ import annotations
import math
import numpy as np


N_BEAMS = 181
RANGE_MAX = 25.0


def project_terrain_costs(belief):
    """No truth-based cells; 0..89 traversable soft cost, 100 measured geometry.

    Nav2 trinary_costmap=false converts [0..99] into graded traversal costs and
    100 into lethal. This is a deterministic engineering projection of the
    *same* posterior consumed by OMR, not a claim of identical planner scores.
    """
    mean, std, lethal, bog = belief.cost_maps()
    mean = np.asarray(mean, dtype=float)
    std = np.asarray(std, dtype=float)
    bog = np.asarray(bog, dtype=float)
    lethal = np.asarray(lethal, dtype=bool)
    if mean.ndim != 2 or any(a.shape != mean.shape for a in (std, bog, lethal)):
        raise ValueError('Belief arrays must share a two-dimensional grid')
    # 0.35 s per 0.5 m at nominal conditions (fixed calibration; no per-world truth).
    # Density captures additional expected time, uncertainty and bogging risk.
    extra = np.maximum(0.0, mean / 0.35 - 1.0)
    score = 6.0 + 22.0 * np.clip(extra, 0.0, 3.3)
    score += 8.0 * np.clip(std / np.maximum(mean, .1), 0.0, 1.0)
    score += 15.0 * np.clip(bog, 0.0, 1.0)
    out = np.clip(np.rint(np.nan_to_num(score, nan=20.0, posinf=89.0)), 0, 89).astype(np.int8)
    out[lethal] = 100
    return out


def scan_from_shared_cloud(points_world, pose, measured_obstacles, N, resolution,
                           *, range_max=RANGE_MAX):
    """Project the *same* 3-D laser returns to a 2-D obstacle scan.

    Returns only measured positive-relief cells as 2-D obstacles. Ordinary
    terrain-ground returns MUST NOT become walls. Unobserved directions are
    reported as > range_max, not invented free-space measurements.
    """
    pts = np.asarray(points_world, dtype=float)
    result = np.full(N_BEAMS, range_max + 1.0)
    if len(pts) == 0:
        return result.tolist()
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError('Expected M x 3 laser points')
    x, y, yaw = [float(v) for v in pose]
    dx, dy = pts[:, 0] - x, pts[:, 1] - y
    dist = np.hypot(dx, dy)
    in_range = (dist > .15) & (dist < range_max)
    half = (N - 1) * resolution / 2
    ix = np.rint((pts[:, 0] + half) / resolution).astype(int)
    iy = np.rint((pts[:, 1] + half) / resolution).astype(int)
    in_grid = (ix >= 0) & (ix < N) & (iy >= 0) & (iy < N)
    ok = in_range & in_grid
    if not np.any(ok):
        return result.tolist()
    ids = np.flatnonzero(ok)
    ids = ids[np.asarray(measured_obstacles, dtype=bool)[iy[ids], ix[ids]]]
    if len(ids) == 0:
        return result.tolist()
    angle = (np.arctan2(dy[ids], dx[ids]) - yaw + np.pi) % (2 * np.pi) - np.pi
    bins = np.rint((angle + np.pi) * (N_BEAMS - 1) / (2 * np.pi)).astype(int)
    np.minimum.at(result, np.clip(bins, 0, N_BEAMS - 1), dist[ids])
    return result.tolist()


class SharedPerception:
    """Faithfully reuse the base OMR LiDAR/semantics/contact update schedule."""

    def __init__(self, sim, old_root=None):
        # Caller adds the original repository to sys.path before creating us.
        from omr.mapping import BeliefMap
        from pathlib import Path
        import json
        if old_root:
            cfg = json.loads((Path(old_root) / 'configs/repaired_default.json').read_text())
        else:
            from omr.configuration import load
            cfg = load()
        self.sim, self.cfg = sim, cfg
        self.belief = BeliefMap(sim.t.N, sim.t.res,
                                v_max=cfg.get('v_max', 2.0), cfg=cfg)
        self.scans = 0
        self.contact_updates = 0
        self.semantic_reports = 0
        self.map_updates = 0
        self.last_cloud = np.empty((0, 3))
        self.last_scan = [RANGE_MAX + 1.0] * N_BEAMS
        self.last_proprio = None
        self.new_scan()

    def new_scan(self):
        points, origin = self.sim.lidar()
        # The original OMR sensor sees the same cloud + semantic reports.
        self.belief.update_lidar(points, origin)
        sem = self.sim.semantic_obs(points, origin)
        self.belief.update_semantic(*sem)
        self.scans += 1
        self.semantic_reports += len(sem[0])
        self.last_cloud = np.asarray(points, dtype=float)
        self.belief.refresh()
        self.last_scan = scan_from_shared_cloud(
            points, self.sim.state(), self.belief.measured_obstacles(),
            self.sim.t.N, self.sim.t.res)

    def step_sensors(self, step_number):
        prop = self.sim.proprio()
        self.last_proprio = prop
        if step_number % self.sim.lidar_every == 0:
            self.new_scan()
        # Mirror the native update_proprio eligibility; no hidden terrain truth.
        if prop['v_wheel'] > 0.3:
            pose = self.sim.state()
            self.belief.update_proprio(pose[0], pose[1], prop['slip_ema'])
            self.contact_updates += 1
        return prop

    def message(self, kind='step', goal=None):
        vx, _, wz = self.sim.body_velocity()
        result = dict(kind=kind, pose=[float(x) for x in self.sim.state()],
                      linear=float(vx), angular=float(wz),
                      scan=self.last_scan,
                      map_seq=int(self.scans + self.contact_updates),
                      lidar_seq=int(self.scans),sim_t=float(self.sim.time),
                      risk_map=project_terrain_costs(self.belief).ravel(order='C').tolist(),
                      cloud=self.last_cloud.tolist(),
                      contact={k:(bool(v) if isinstance(v,(bool,np.bool_))
                                  else float(v)) for k,v in (self.last_proprio or {}).items()})
        result['contact']['slip_valid']=bool(self.last_proprio and self.last_proprio['v_wheel']>0.3)
        if kind == 'init':
            result.update(goal=[float(x) for x in goal],
                          size=int(self.sim.t.N), resolution=float(self.sim.t.res))
        self.map_updates += 1
        return result

    def counters(self):
        return dict(lidar_3d_scans=int(self.scans),
                    semantic_reports=int(self.semantic_reports),
                    valid_contact_updates=int(self.contact_updates),
                    terrain_maps_sent=int(self.map_updates))
