"""Evaluator-only, sampled terrain exposure of a conservative vehicle disc.

This compares a disc with grid cell squares. It is a spatial exposure proxy,
not a physical collision measurement or a continuous swept-path certificate.
Keep instances outside the policy/learner observation projection.
"""
import math
import numpy as np


class FootprintExposure:
    def __init__(self, terrain, radius_m=.75):
        if not math.isfinite(radius_m) or radius_m <= 0:
            raise ValueError("Footprint radius must be positive and finite")
        self.radius = float(radius_m)
        self.n, self.res = terrain.N, terrain.res
        self.half = (terrain.N-1)*terrain.res/2
        # Terrain is fixed during an episode. Copy labels once, never infer
        # them from the policy's measured/inferred avoidance map.
        self.lethal = np.array(terrain.lethal, dtype=bool, copy=True)
        self.hazard = np.array(terrain.hazard, dtype=bool, copy=True)
        self.critical_ticks = self.hazard_ticks = self.boundary_ticks = 0
        self.elapsed_s = self.critical_s = self.hazard_s = self.boundary_s = 0.

    def add(self, xy, dt):
        xy = np.asarray(xy, dtype=float)
        if xy.shape != (2,) or not np.isfinite(xy).all() or not math.isfinite(dt) or dt <= 0:
            raise ValueError("Exposure needs a finite 2-D position and positive duration")
        x, y = xy
        boundary = bool(np.any(np.abs(xy)+self.radius > self.half))
        reach = self.radius+self.res/2
        lo = np.maximum(0, np.ceil((xy-reach+self.half)/self.res).astype(int))
        hi = np.minimum(self.n-1, np.floor((xy+reach+self.half)/self.res).astype(int))
        critical = hazard = False
        if np.all(lo <= hi):
            xs = np.arange(lo[0],hi[0]+1)*self.res-self.half
            ys = np.arange(lo[1],hi[1]+1)*self.res-self.half
            dx = np.maximum(np.abs(xs-x)-self.res/2,0.)
            dy = np.maximum(np.abs(ys-y)-self.res/2,0.)
            touched = dy[:,None]**2+dx[None,:]**2 <= self.radius**2+1e-12
            region = np.s_[lo[1]:hi[1]+1,lo[0]:hi[0]+1]
            critical = bool(np.any(touched & self.lethal[region]))
            hazard = bool(np.any(touched & self.hazard[region]))
        self.elapsed_s += dt
        self.critical_ticks += int(critical)
        self.hazard_ticks += int(hazard)
        self.boundary_ticks += int(boundary)
        self.critical_s += dt*critical
        self.hazard_s += dt*hazard
        self.boundary_s += dt*boundary

    def summary(self, *, success):
        return dict(footprint_exposure_model="sampled_disc_cell_square_v1",
                    footprint_radius_m=self.radius,
                    footprint_critical_ticks=self.critical_ticks,
                    footprint_critical_time_s=self.critical_s,
                    footprint_hazard_time_s=self.hazard_s,
                    footprint_outside_map_time_s=self.boundary_s,
                    footprint_safe_success=bool(success and not self.critical_ticks and not self.boundary_ticks),
                    footprint_exposure_note="Post-control-tick terrain overlap; no swept collision or contact-force claim")
