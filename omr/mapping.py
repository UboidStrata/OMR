"""
Uncertainty-aware belief map built from the robot's own sensors.

Three sources of evidence, all fused per grid cell:
  1. LiDAR hits          -> elevation mean/variance -> slope, roughness, P(lethal slope)
                            (noise grows with range, so far cells are known only coarsely)
  2. appearance sensor   -> Beta belief over terrain class {firm, soft}
                            (a camera-based classifier abstraction whose reliability falls
                             with range; see sim.SemanticSensor for the confusion model)
  3. proprioception      -> wheel slip measured on the cell the robot is standing on
                            (strong evidence, but only for where the robot has been)

The map exposes expected traversal time per cell, its standard deviation, and a lethal
mask. Planners take (mean, std, lethal) and decide how much of the std to pay for.
"""
from __future__ import annotations

import math
from copy import deepcopy
from contextlib import contextmanager
from functools import wraps

import numpy as np
from scipy import ndimage

from .terrain import SLOPE_LETHAL_DEG
from .instrumentation import timed, span, count


def _positive_relief(filled, observed, size, threshold):
    """Exact observed-cell median test, omitting irrelevant unobserved output.

    A radius-wide halo supplies every neighbor of every observed cell. Cropped
    boundaries can therefore affect only unobserved outputs; map boundaries
    retain the original nearest-edge padding. Nonfinite grids use the original
    full-grid filter because SciPy does not specify NaN median semantics.
    """
    if type(size) is not int or size<1 or size%2!=1:
        raise ValueError("Median window must be a positive odd integer")
    obstacle=np.zeros_like(observed)
    iy,ix=np.nonzero(observed)
    if not len(iy):return obstacle
    radius=size//2
    region=(slice(max(0,int(iy.min())-radius),min(filled.shape[0],int(iy.max())+radius+1)),
            slice(max(0,int(ix.min())-radius),min(filled.shape[1],int(ix.max())+radius+1)))
    if not np.isfinite(filled).all():region=np.s_[:,:]
    local=filled[region]
    background=ndimage.median_filter(local,size=size,mode="nearest")
    obstacle[region]=observed[region]&((local-background)>threshold)
    return obstacle


def cached_read(fn):
    """Reuse exact read results only inside an explicit, invalidated read cycle."""
    @wraps(fn)
    def read(self,*args,**kwargs):
        cache=self._read_cache
        if cache is None:
            count("mapping.read_cache.disabled")
            return fn(self,*args,**kwargs)
        if self._dirty:cache.clear()
        key=(fn.__name__,args,tuple(sorted(kwargs.items())))
        if key not in cache:
            count("mapping.read_cache.miss."+fn.__name__)
            cache[key]=fn(self,*args,**kwargs)
        else: count("mapping.read_cache.hit."+fn.__name__)
        return cache[key]
    return read


class BeliefMap:
    def __init__(self, N, res, v_max=2.0,
                 prior_soft=0.15, prior_strength=2.0, soft_prior_level=0.75,
                 prior_slope_deg=6.0, prior_slope_std=12.0, cfg=None):
        self.N, self.res, self.v_max = N, res, v_max
        self.cfg = deepcopy(cfg or {})
        self.prior_slope, self.prior_slope_std = prior_slope_deg, prior_slope_std
        # elevation (precision-weighted running stats)
        self.w_sum = np.zeros((N, N))
        self.wh_sum = np.zeros((N, N))
        self.wh2_sum = np.zeros((N, N))
        self.n_obs = np.zeros((N, N), dtype=np.int32)
        # terrain class belief Beta(a_soft, a_firm)
        self.a_soft = np.full((N, N), prior_soft * prior_strength)
        self.a_firm = np.full((N, N), (1 - prior_soft) * prior_strength)
        self.prior_soft, self.prior_strength = prior_soft, prior_strength
        # belief over how soft the core of a soft-sand patch is (slip level L), as a discrete
        # distribution on (0,1). Prior: Beta with mean soft_prior_level, kept deliberately wide.
        # Likelihood of a slip measurement s where the robot stands: the edge of a patch is at
        # most as soft as its core, so p(s | L) is flat for s <= L and ~0 otherwise.
        from scipy.stats import beta as _beta
        self.L_grid = np.linspace(0.01, 0.99, 99)
        a0, b0 = soft_prior_level * 3.0, (1 - soft_prior_level) * 3.0
        self.L_post = _beta.pdf(self.L_grid, a0, b0); self.L_post /= self.L_post.sum()
        self.level_n = 0.0
        # derived maps
        self.h_mean = np.full((N, N), np.nan)
        self.h_std = np.full((N, N), np.nan)
        self.slope = np.full((N, N), prior_slope_deg)
        self.geometry_slope = self.slope.copy()  # excludes own attitude-floor writes
        self.slope_std = np.full((N, N), prior_slope_std)
        self.rough = np.zeros((N, N))
        self.observed = np.zeros((N, N), dtype=bool)
        # upper bound on the height of cells that LiDAR rays passed over without hitting them
        # (free-space evidence: the ground there is lower than the ray). Reveals drop-offs that
        # sit in the sensor's blind spot below a crest ("negative obstacles").
        self.h_upper = np.full((N, N), np.inf)
        self.slope_conf = np.zeros((N, N))
        # slope evidence from the vehicle's own attitude (plan-conditioned): a floor on the slope
        self.slope_floor = np.full((N, N), np.nan)
        self.neg_obstacle = np.zeros((N, N), dtype=bool)
        self._dirty = True
        self._height_generation = 0
        self._obstacle_cache = None
        self._nearest_observed_height = None
        self.mobility_memory_version = 0
        self._geometry_layer_cache = self._exclusion_layer_cache = None
        # Separate decision memory: never rewrite class observations or truth.
        self.mobility_exclusion = np.zeros((N, N), dtype=bool)
        self.mobility_extent = np.zeros((N, N))  # finite decision cost, not class evidence
        self.version = 0  # Conservative mutation generation; never a content hash.
        self._layer_cache = None
        self._read_cache = None
        self.mechanism_counts = {}
        self.failed_departures = []
        self.failed_exclusion = np.zeros((N,N),dtype=bool)
        self.failed_cost = np.zeros((N,N))
        self.failed_written = np.full((N,N),-np.inf)
        self._firm_dwell = {}
        self.local_revision_slip = np.full((N,N),np.nan)
        self.local_revision_weight = np.zeros((N,N))
        self.local_revision_time = np.full((N,N),-np.inf)
        self.fast_path_checks = False
        self.adaptive = self.hypotheses = None
        if self.cfg.get("evidence_mode", "legacy") != "legacy":
            from .traction import AdaptiveEvidence, Hypotheses
            self.adaptive = AdaptiveEvidence(N,res,self.cfg,self.a_soft,self.a_firm,prior_soft,soft_prior_level)
            if self.cfg.get("hypothesis_mode") == "revisable":
                self.hypotheses = Hypotheses(N,res,self.cfg)
        self.slope_floor_time = None
        if self.cfg.get("attitude_inference_mode") == "local":
            self.slope_floor_time = np.full((N,N),-np.inf)
        self.evidence_time = 0.

    def begin_observation(self, now, proprio=None):
        """Advance inference clocks without acquiring another sensor sample."""
        self.evidence_time = now
        if self.adaptive is not None:
            self.adaptive.begin(now,proprio)
        if self.hypotheses is not None:
            self.hypotheses.advance(now)
        if self.slope_floor_time is not None:
            expired = np.isfinite(self.slope_floor) & (now-self.slope_floor_time > 3.)
            if expired.any():
                self.slope_floor[expired] = np.nan
                self._dirty = True
        self.invalidate_reads()

    def add_traction_hypothesis(self, pose, **kwargs):
        if self.hypotheses is not None:
            self.hypotheses.add(pose,**kwargs)
            self.invalidate_reads()

    @cached_read
    def traction_distribution(self):
        if self.adaptive is None:
            return None
        h = None if self.hypotheses is None else self.hypotheses.grid()
        version=None if self.hypotheses is None else self.hypotheses.version
        severe=None
        if self.hypotheses is not None and self.cfg.get("hypothesis_severity"):
            h=self.hypotheses.grid(target="soft")
            severe=self.hypotheses.grid(target="severe")
        return self.adaptive.distribution(h,hypothesis_version=version,severe_hypothesis=severe)

    @cached_read
    def local_failure_probability(self, threshold=.85):
        if self.adaptive is None:
            return self.p_soft*self.p_level_above(threshold)
        return self.traction_distribution()[...,self.adaptive.grid>threshold].sum(axis=-1)

    def invalidate_reads(self):
        # Invalidations may conservatively advance on an unchanged observation.
        # External in-place writers must use this hook, as for read_cycle().
        self.version += 1
        self._layer_cache = None
        if self._read_cache is not None:self._read_cache.clear()

    def touch_mobility(self):
        """Invalidate spatial decision memory without rebuilding sensor geometry."""
        self.mobility_memory_version += 1
        self._exclusion_layer_cache = None
        self.invalidate_reads()

    def note(self,name,amount=1):
        self.mechanism_counts[name]=self.mechanism_counts.get(name,0)+amount

    def remember_failed_departure(self,pose,now,qualified):
        """Motion failure memory, independent of confidence in the soil label."""
        xy=np.asarray(pose[:2],float)
        nearby=[p for p in self.failed_departures if now-p["time_s"]<=40 and np.linalg.norm(xy-p["xy"])<=2.]
        repeats=len(nearby);radius=1.5 if repeats else .75
        half=(self.N-1)*self.res/2;coords=np.arange(self.N)*self.res-half
        dx=coords[None,:]-xy[0];dy=coords[:,None]-xy[1]
        region=dx*dx+dy*dy<=(3. if repeats else 2.)**2
        cx=xy[0]+.75*np.cos(pose[2]);cy=xy[1]+.75*np.sin(pose[2])
        core=(coords[None,:]-cx)**2+(coords[:,None]-cy)**2<=radius**2
        self.failed_exclusion|=core
        self.failed_cost=np.maximum(self.failed_cost,region.astype(float)*(60. if repeats else 30.))
        self.failed_written[region|core]=now
        self.failed_departures.append(dict(time_s=float(now),xy=xy.tolist(),yaw=float(pose[2]),
            qualified=bool(qualified),repeat=repeats,core_radius_m=radius))
        self.failed_departures=self.failed_departures[-32:]
        self.note("failed_memory_writes");self.touch_mobility()

    def revise_failed_passage(self,xy,now):
        """Only sustained, subsequent qualified firm passage clears its own cell."""
        cell=self.xy_to_ij(*xy);previous=self._firm_dwell.get(cell)
        start=now if previous is None or now-previous[1]>.25 else previous[0]
        self._firm_dwell[cell]=(start,now)
        if len(self._firm_dwell)>256:
            self._firm_dwell={k:v for k,v in self._firm_dwell.items() if now-v[1]<2.}
        if now-start+1e-9>=.2 and start>self.failed_written[cell]:
            if self.failed_exclusion[cell] or self.failed_cost[cell]:
                self.failed_exclusion[cell]=False;self.failed_cost[cell]=0.
                self.note("failed_memory_firm_revisions");self.touch_mobility()

    def local_traction_observation(self,pose,proprio,now):
        """Qualified local cost hypothesis; never rewrites the global severity prior."""
        from .contracts import qualified_slip
        if not qualified_slip(proprio,self.cfg.get("contact_max_yaw_rate",.35),self.cfg.get("contact_max_tilt_deg",12.)):return False
        half=(self.N-1)*self.res/2;coords=np.arange(self.N)*self.res-half
        distance=np.hypot(coords[None,:]-pose[0],coords[:,None]-pose[1]);radius=self.cfg.get("local_revision_radius_m",3.)
        weight=np.clip(1-distance/radius,0,1)
        use=(weight>0)&(now>=self.local_revision_time)
        self.local_revision_slip[use]=float(np.clip(proprio["slip_ema"],0,.95))
        self.local_revision_weight[use]=weight[use];self.local_revision_time[use]=now
        self.note("local_revision_observations");self.invalidate_reads()
        return True

    @contextmanager
    def read_cycle(self,enabled=True):
        """Arrays returned in this scope are read-only by contract.

        All native evidence writers invalidate the scope. It never survives a
        control cycle, and ordinary callers retain uncached read semantics.
        External in-place writers must call invalidate_reads before another read.
        """
        previous=self._read_cache
        if enabled and previous is None:self._read_cache={}
        try:yield self
        finally:
            if previous is None:self._read_cache=None

    # ------------------------------------------------------------------ evidence
    @timed("mapping.update_lidar")
    def update_lidar(self, pts, origin):
        """pts: (M,3) world-frame hit points; origin: sensor position (3,) for range noise."""
        if len(pts) == 0:
            return
        half = (self.N - 1) * self.res / 2
        ix = np.round((pts[:, 0] + half) / self.res).astype(int)
        iy = np.round((pts[:, 1] + half) / self.res).astype(int)
        ok = (ix >= 0) & (ix < self.N) & (iy >= 0) & (iy < self.N)
        ix, iy, z = ix[ok], iy[ok], pts[ok, 2]
        r = np.linalg.norm(pts[ok] - origin[None, :], axis=1)
        sigma = 0.03 + 0.006 * r                       # range-dependent vertical noise model
        w = 1.0 / sigma ** 2
        with span('mapping.lidar.hit_scatter'):
            np.add.at(self.w_sum, (iy, ix), w)
            np.add.at(self.wh_sum, (iy, ix), w * z)
            np.add.at(self.wh2_sum, (iy, ix), w * z * z)
            np.add.at(self.n_obs, (iy, ix), 1)
        if self.slope_floor_time is not None:
            # New measured geometry supersedes the temporary attitude prior.
            self.slope_floor[iy,ix] = np.nan
        # free-space upper bounds along each ray (sampled every 0.5 m, excluding the last metre)
        with span('mapping.lidar.free_space_rays'):
            P = pts[ok]
            d = P - origin[None, :]
            L = np.linalg.norm(d, axis=1)
            fr = np.arange(0.5, 24.0, 0.5)
            ok_f = (fr[None, :] < (L[:, None] - 1.0))
            S = origin[None, None, :] + (d / np.maximum(L, 1e-6)[:, None])[:, None, :] * fr[None, :, None]
            S = S[ok_f]
            sx = np.round((S[:, 0] + half) / self.res).astype(int)
            sy = np.round((S[:, 1] + half) / self.res).astype(int)
            inb = (sx >= 0) & (sx < self.N) & (sy >= 0) & (sy < self.N)
            np.minimum.at(self.h_upper, (sy[inb], sx[inb]), S[inb, 2] - 0.15)
        self._dirty = True
        self.invalidate_reads()

    @timed("mapping.update_semantic")
    def update_semantic(self, iy, ix, label_soft, weight, *, origin=None, time_s=None):
        """label_soft: 1 if the appearance sensor says 'soft', 0 if 'firm'; weight = evidence strength."""
        if len(iy) == 0:
            return
        if self.adaptive is not None:
            y,x,firm = self.adaptive.semantic(iy,ix,label_soft,weight,origin=origin,now=time_s)
            if self.hypotheses is not None:
                self.hypotheses.contradict(y,x,firm)
            self.invalidate_reads()
            return
        np.add.at(self.a_soft, (iy, ix), weight * label_soft)
        np.add.at(self.a_firm, (iy, ix), weight * (1 - label_soft))
        self.invalidate_reads()

    @timed("mapping.update_proprio")
    def update_proprio(self, x, y, slip, radius=None, weight=None):
        """Wheel-slip measurement where the robot stands. slip in [0,1]."""
        radius = self.cfg.get("contact_radius_m", 1.5) if radius is None else radius
        weight = self.cfg.get("contact_weight", 4.0) if weight is None else weight
        half = (self.N - 1) * self.res / 2
        cx, cy = (x + half) / self.res, (y + half) / self.res
        rc = int(np.ceil(radius / self.res))
        x0, x1 = max(0, int(cx) - rc), min(self.N, int(cx) + rc + 1)
        y0, y1 = max(0, int(cy) - rc), min(self.N, int(cy) + rc + 1)
        yy, xx = np.mgrid[y0:y1, x0:x1]
        d = np.hypot(xx - cx, yy - cy) * self.res
        k = np.clip(1.0 - d / radius, 0, 1)            # triangular kernel
        if self.adaptive is not None:
            valid = k>0
            firm = self.adaptive.contact(yy[valid],xx[valid],float(slip),weight*k[valid])
            if self.hypotheses is not None:
                self.hypotheses.contradict(yy[valid],xx[valid],firm)
            self.invalidate_reads()
            return
        is_soft = float(slip > self.cfg.get("slip_label_threshold", 0.25))
        self.a_soft[y0:y1, x0:x1] += weight * k * is_soft
        self.a_firm[y0:y1, x0:x1] += weight * k * (1 - is_soft)
        if is_soft:
            s_ = float(np.clip(slip, 0.05, 0.95))
            # a slip measurement at the edge of a patch only says the core is at least this soft
            lik = np.where(self.L_grid >= s_ - 0.05, 1.0, 0.02)
            self.L_post *= lik ** 0.3          # tempered: consecutive samples are correlated
            self.L_post /= self.L_post.sum()
            self.level_n += 1.0
        self.invalidate_reads()

    @property
    def soft_level(self):
        return float((self.L_grid * self.L_post).sum())

    def p_level_above(self, thr=0.85):
        return float(self.L_post[self.L_grid > thr].sum())

    # ------------------------------------------------------------------ derived quantities
    @timed("mapping.refresh")
    def refresh(self):
        if not self._dirty:
            count("mapping.refresh.clean")
            return
        count("mapping.refresh.rebuilt")
        with span('mapping.refresh.height_statistics'):
            obs = self.n_obs > 0
            self.observed = obs
            hm = np.full((self.N, self.N), np.nan)
            hm[obs] = self.wh_sum[obs] / self.w_sum[obs]
            hv = np.full((self.N, self.N), np.nan)
            # variance of the mean plus within-cell spread (roughness)
            within = np.zeros_like(hm)
            within[obs] = np.maximum(self.wh2_sum[obs] / self.w_sum[obs] - hm[obs] ** 2, 0.0)
            hv[obs] = 1.0 / self.w_sum[obs] + within[obs] / np.maximum(self.n_obs[obs], 1)
            self.h_mean, self.h_std = hm, np.sqrt(hv)
            # roughness = within-cell height spread after removing what measurement noise explains
            noise_var = np.zeros_like(hm)
            noise_var[obs] = self.n_obs[obs] / self.w_sum[obs]
            self.rough = np.sqrt(np.maximum(within - noise_var, 0.0))
        # fill holes with nearest observed height so a slope can be estimated across gaps;
        # where a ray passed over an unobserved cell well below the filled height, use that
        # upper bound instead (the ground there is at most that high -> drop-off)
        if obs.any():
            with span('mapping.refresh.nearest_fill'):
                dist, idx = ndimage.distance_transform_edt(~obs, return_distances=True, return_indices=True)
                self._nearest_observed_height = hm[idx[0], idx[1]]
                filled = self._nearest_observed_height
                bounded = (~obs) & np.isfinite(self.h_upper) & (self.h_upper < filled - 0.3)
                filled = np.where(bounded, self.h_upper, filled)
                # negative-obstacle rule: unobserved ground that lies below the line of sight (behind a
                # crest, over a bank) is treated as impassable until it has been seen
                self.neg_obstacle = bounded
                # harmonic hole filling: unobserved cells relax to the average of their neighbours so
                # that slopes continue smoothly across gaps (a nearest-value fill makes gaps flat and
                # hides drop-offs). Bounded cells stay at or below their free-space upper bound.
            hole = ~obs
            if hole.any():
                with span('mapping.refresh.harmonic_25_iterations'):
                    f_ = filled.copy()
                    for _ in range(25):
                        nb = (np.roll(f_, 1, 0) + np.roll(f_, -1, 0) + np.roll(f_, 1, 1) + np.roll(f_, -1, 1)) * 0.25
                        f_ = np.where(hole, nb, f_)
                        f_ = np.minimum(f_, self.h_upper)
                filled = f_
            with span('mapping.refresh.slope_confidence'):
                gy, gx = np.gradient(filled, self.res)
                slope = np.degrees(np.arctan(np.hypot(gx, gy)))
                # roughness also needs the planar part removed (a sloped cell has spread even if smooth)
                planar = 0.144 * np.tan(np.radians(np.minimum(slope, 60.0))) * (2.0 * self.res)
                self.rough = np.sqrt(np.maximum(self.rough ** 2 - planar ** 2, 0.0))
                # slope uncertainty: from height std of the cell and its neighbours, over one cell spacing
                hs = np.where(obs, self.h_std, np.nan)
                hs_f = hs[idx[0], idx[1]]
                dist = dist * self.res
                slope_std = np.degrees(np.arctan(np.sqrt(2.0) * hs_f / self.res))
                # confidence in the local slope estimate. Observed cells: how much of the 3x3
                # neighbourhood is observed. Unobserved cells: the harmonic fill is only trusted across a
                # one-cell gap (LiDAR sparsity); a sensor shadow of two or more cells (the far side of a
                # crest, the bottom of a wash) keeps the prior uncertainty, whatever the fill says.
                support = ndimage.uniform_filter(obs.astype(float), size=3, mode="constant")
                conf = np.clip((support - 0.33) / 0.67, 0, 1)
                conf = np.where(obs, conf, np.where(dist <= self.res + 1e-6, 0.5, 0.0))
                # a free-space bound is an upper bound on height, i.e. a LOWER bound on the drop behind a
                # crest: it moves the slope mean up (through `filled`) but does not reduce the uncertainty
                conf = np.where(bounded, 0.0, conf)
                # keep the continued slope where the fill says the ground is steep; low confidence only
                # widens the uncertainty (and the prior slope applies deep inside unknown regions)
                self.slope = np.maximum(slope, (1 - conf) * self.prior_slope)
                self.slope_std = np.sqrt((conf * np.nan_to_num(slope_std, nan=self.prior_slope_std)) ** 2
                                         + ((1 - conf) * self.prior_slope_std) ** 2 + 1.5 ** 2)
                self.slope_conf = conf
        if not obs.any() and self.cfg.get("route_contract")=="layered":
            self.slope.fill(self.prior_slope)
        self.geometry_slope = self.slope.copy() if obs.any() else np.full_like(self.slope,self.prior_slope)
        fl = np.isfinite(self.slope_floor)
        if fl.any():
            # the measured tilt is a lower bound on the slope mean; it does not make the cell
            # "observed", so the uncertainty and the creep rule are left as they are
            self.slope = np.where(fl, np.maximum(self.slope, self.slope_floor), self.slope)
        self._dirty = False
        self._height_generation += 1

    @property
    @cached_read
    def p_soft(self):
        if self.adaptive is not None:
            return self.traction_distribution()[...,self.adaptive.grid>.35].sum(axis=-1)
        return self.a_soft / (self.a_soft + self.a_firm)

    @property
    @cached_read
    def p_soft_var(self):
        if self.adaptive is not None:
            p = self.p_soft
            return p*(1-p)  # predictive class uncertainty, not growing pseudo-count confidence
        a, b = self.a_soft, self.a_firm
        return a * b / ((a + b) ** 2 * (a + b + 1))

    # the robot plans with a safety margin below the true tip-over slope: slopes on sensor-shadowed
    # faces (a lee face seen from the crest) are estimated low, so the belief's limit is 4 deg lower
    SLOPE_LIMIT_DEG = SLOPE_LETHAL_DEG - 4.0

    @timed("mapping.p_lethal_slope")
    @cached_read
    def p_lethal_slope(self):
        """P(cell is impassable): slope above the vehicle limit, or an unobserved drop-off."""
        self.refresh()
        from scipy.special import erf
        z = (self.SLOPE_LIMIT_DEG - self.slope) / (self.slope_std * np.sqrt(2) + 1e-9)
        p = 0.5 * (1 - erf(z))
        return np.where(self.neg_obstacle, 1.0, p)

    @cached_read
    def p_geometry_slope(self):
        """Sensor-derived slope probability before own attitude-floor inference.

        Includes hole filling and negative-obstacle inference; it is a belief
        layer, not measured ground truth or a physical safety certificate.
        """
        self.refresh()
        from scipy.special import erf
        z=(self.SLOPE_LIMIT_DEG-self.geometry_slope)/(self.slope_std*np.sqrt(2)+1e-9)
        return np.where(self.neg_obstacle,1.,.5*(1-erf(z)))

    @timed("mapping.expected_slip")
    @cached_read
    def expected_slip(self):
        """E[slip] and Var[slip] per cell: soft sand slip plus an uphill-slope term."""
        self.refresh()
        if self.adaptive is not None:
            q = self.traction_distribution()
            grid = self.adaptive.grid
            mean = q@grid
            var = np.maximum(q@(grid*grid)-mean*mean,0.)
            slope = .6*np.clip((self.slope-12.)/20.,0,1)
            return np.clip(mean+slope,0,.95),var
        ps = self.p_soft
        s_soft = ps * self.soft_level
        s_slope = 0.6 * np.clip((self.slope - 12.0) / 20.0, 0, 1)
        mean = np.clip(s_soft + s_slope, 0, 0.95)
        var = self.p_soft_var * self.soft_level ** 2 + ps ** 2 * 0.02
        return mean, var

    @timed("mapping.measured_obstacles")
    def measured_obstacles(self):
        """Optional positive-relief obstacles inferred only from measured heights.

        Evaluator rock labels are deliberately unavailable here. A median
        neighborhood removes broad relief; the remaining positive height can
        identify small bumps that have gentle smoothed slopes. This is an
        engineering detector requiring native validation, not a rock oracle.
        """
        limit = self.cfg.get("obstacle_height_m")
        if limit is None:
            return np.zeros((self.N,self.N),dtype=bool)
        self.refresh()
        signature = (self._height_generation,limit,self.cfg.get("obstacle_neighborhood_m",3.0))
        if self._obstacle_cache is not None and self._obstacle_cache[0] == signature:
            count("mapping.obstacle_cache.hit")
            return self._obstacle_cache[1]
        count("mapping.obstacle_cache.miss")
        observed = self.n_obs > 0
        if not observed.any():
            return np.zeros_like(observed)
        # Fill only for computing the local reference. A cell must itself have
        # observations before it can become an obstacle.
        with span('mapping.obstacles.nearest_median'):
            filled = self._nearest_observed_height
            if filled is None:
                nearest = ndimage.distance_transform_edt(~observed,return_distances=False,return_indices=True)
                filled = self.h_mean[tuple(nearest)]
            size = max(3,int(round(self.cfg.get("obstacle_neighborhood_m",3.0)/self.res))|1)
            obstacle = _positive_relief(filled,observed,size,limit)
        self._obstacle_cache = (signature,obstacle)
        return obstacle

    @timed("mapping.lethal_mask")
    @cached_read
    def lethal_mask(self):
        """Exactly the blocking mask, without unrelated time and slip moments."""
        return self._lethal_from_probability(self.p_lethal_slope())

    def _lethal_from_probability(self,pl_):
        if self.cfg.get("route_contract")=="layered":
            from .feasibility import layers
            physical,planning,exclusion=layers(self)
            return physical|planning|exclusion
        limit=.5
        if self.cfg.get("shared_admissibility",False):
            from .feasibility import SLOPE_PROBABILITY_LIMIT
            limit=SLOPE_PROBABILITY_LIMIT
        lethal = ndimage.binary_dilation(pl_ > limit, iterations=2)
        obstacle = self.measured_obstacles()
        if obstacle.any():
            lethal |= ndimage.binary_dilation(obstacle,iterations=2)
        if self.mobility_exclusion.any():
            cells=self.cfg.get("mobility_exclusion_inflation_cells",2)
            lethal |= (ndimage.binary_dilation(self.mobility_exclusion,iterations=cells)
                       if cells else self.mobility_exclusion)
        return lethal

    @timed("mapping.cost_maps")
    @cached_read
    def cost_maps(self, slope_gain=1.0):
        """Per-cell expected traversal time for one cell length, its std, a lethal mask and the
        per-cell probability of bogging down (soft sand with a slip level above 0.85)."""
        self.refresh()
        s_mean, s_var = self.expected_slip()
        # geometry factor with the slope uncertainty propagated: for slope ~ N(mu, sig),
        # E[(slope/30)^2] = (mu^2 + sig^2)/900 and Var = (2 sig^4 + 4 mu^2 sig^2)/900^2
        mu, sg = self.slope, self.slope_std
        geom = 1.0 + slope_gain * (mu ** 2 + sg ** 2) / 900.0 + 2.0 * np.clip(self.rough / 0.15, 0, 2)
        geom_std = slope_gain * np.sqrt(2 * sg ** 4 + 4 * mu ** 2 * sg ** 2) / 900.0
        inv = 1.0 / (self.v_max * (1.0 - np.minimum(s_mean, 0.85)))
        t_mean = self.res * geom * inv
        dt_ds = self.res * geom * inv / (1.0 - np.minimum(s_mean, 0.85))
        t_std = np.sqrt((dt_ds ** 2) * s_var + (self.res * inv * geom_std) ** 2)
        if self.adaptive is not None:
            # Integrate reciprocal speed, rather than substituting mean slip
            # inside a nonlinear speed model (Jensen's inequality).
            q = self.traction_distribution()
            base_seconds=self.res/(self.v_max*(1-np.minimum(self.adaptive.grid,.85)))
            mean_time=q@base_seconds
            second_time=q@(base_seconds**2)
            grade=self.slope>12.
            if grade.any():
                grid=np.minimum(self.adaptive.grid[None,:]+.6*np.clip((self.slope[grade]-12.)/20.,0,1)[:,None],.85)
                seconds=self.res/(self.v_max*(1-grid))
                mean_time[grade]=np.sum(q[grade]*seconds,axis=-1)
                second_time[grade]=np.sum(q[grade]*seconds**2,axis=-1)
            var_time=np.maximum(second_time-mean_time**2,0.)
            t_mean = geom*mean_time
            t_std = np.sqrt(geom**2*var_time+(geom_std*mean_time)**2)
        # Geometry blocks traversal; legacy mobility memory also blocks it.
        # Experimental hypotheses only revise traversal time/risk, never this mask.
        pl_ = self.p_lethal_slope()
        # Reference mode must not recompute the probability a second time.
        lethal = self.lethal_mask() if self._read_cache is not None else self._lethal_from_probability(pl_)
        geometry_scale = self.res/.5 if self.cfg.get("objective_mode")=="integrated" else 1.
        t_mean = t_mean + 20.0 * geometry_scale * np.clip(pl_ / 0.5, 0, 1) ** 2
        p_stuck = self.local_failure_probability()
        if self.cfg.get("omr_local_revision_cost",False) and np.isfinite(self.local_revision_slip).any():
            from scipy.special import erfc
            weight=self.local_revision_weight
            local=np.nan_to_num(self.local_revision_slip,nan=0.)
            local_time=self.res*geom/(self.v_max*(1-np.minimum(local,.85)))
            t_mean=t_mean+weight*(local_time-self.res*geom*inv)
            # This local noise model is an experimental cost hypothesis, not a
            # calibrated physical bogging probability or a new global prior.
            tail=.5*erfc((.85-local)/(np.sqrt(2)*self.cfg.get("slip_sigma",.15)))
            p_stuck=(1-weight)*p_stuck+weight*tail
        extent=self.mobility_extent if self.cfg.get("mobility_avoidance_mode")=="core_plus_soft" else 0.
        if self.cfg.get("failed_attempt_memory",False):extent=np.maximum(extent,self.failed_cost)
        t_mean=t_mean+self.res*extent
        if self.cfg.get("geometry_contract",False):
            from .feasibility import rock_geometry
            t_mean=t_mean+rock_geometry(self)[2]
        return t_mean, t_std, lethal, p_stuck

    def inject_slope_floor(self, path_xy, tilt_deg, length_m=3.0, radius=1.0):
        """Attitude says the ground under/just ahead of the robot is at least this steep."""
        n = max(1, int(length_m / self.res))
        if self.slope_floor_time is not None:
            n = 1  # body tilt does not establish the slope of a distant corridor
        half = (self.N - 1) * self.res / 2
        rc = int(math.ceil(radius / self.res))
        for x, y in path_xy[:n]:
            iy, ix = self.xy_to_ij(x, y)
            y0, y1 = max(0, iy - rc), min(self.N, iy + rc + 1)
            x0, x1 = max(0, ix - rc), min(self.N, ix + rc + 1)
            cur = self.slope_floor[y0:y1, x0:x1]
            self.slope_floor[y0:y1, x0:x1] = np.where(np.isnan(cur), tilt_deg, np.maximum(cur, tilt_deg))
            if self.slope_floor_time is not None:
                self.slope_floor_time[y0:y1,x0:x1] = self.evidence_time
        self._dirty = True
        self.invalidate_reads()

    def horizon_along(self, path_xy, p_lethal_thr=0.3, *, start_xy=None):
        """Distances (m) along path_xy to the first unobserved cell and to the first likely-lethal
        cell. Used to keep the speed within what the sensors have verified ("do not outdrive the
        map"): creep toward the unknown, stop before the likely-lethal."""
        if path_xy is None or len(path_xy) == 0:
            return 0.0, 0.0
        self.refresh()
        if self.cfg.get("geometry_contract",False):
            from .feasibility import geometry_horizon
            return geometry_horizon(self,path_xy,start_xy)
        if self.cfg.get("shared_admissibility",False):
            from .feasibility import SLOPE_PROBABILITY_LIMIT
            p_lethal_thr=SLOPE_PROBABILITY_LIMIT
        half = (self.N - 1) * self.res / 2
        ix = np.clip(np.round((path_xy[:, 0] + half) / self.res).astype(int), 0, self.N - 1)
        iy = np.clip(np.round((path_xy[:, 1] + half) / self.res).astype(int), 0, self.N - 1)
        unobs = (self.n_obs[iy, ix] == 0) & (self.slope_conf[iy, ix] < 0.3)
        lethal = self.p_lethal_slope()[iy, ix] > p_lethal_thr
        obstacles = self.measured_obstacles()
        lethal |= ndimage.binary_dilation(obstacles,iterations=2)[iy,ix]
        # the first ~1.6 m ahead sit in the LiDAR's blind zone under the sensor; the robot is
        # already committed to them (and stands on the first), so they are not counted
        dist = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(path_xy[:, 0]), np.diff(path_xy[:, 1])))])
        unobs &= dist > 1.6
        lethal &= dist > 1.6
        # Contact-inferred avoidance is already known; do not erase it with
        # the LiDAR blind-zone exception used for uncertain local geometry.
        lethal |= self.mobility_exclusion[iy,ix] & (dist > .1)
        from .configuration import enabled
        if enabled(self.cfg,"near_field_obs"):
            from .feasibility import layers
            physical,slope,exclusion=layers(self)
            planning=(slope|exclusion)[iy,ix].copy()
            # Match the exact occupied-cell prefix; never hide geometry in the
            # near field. A future anchor receives no occupancy permission.
            if start_xy is not None:
                cell=self.xy_to_ij(*start_xy)
                j=0
                while j<len(ix) and (int(iy[j]),int(ix[j]))==cell:
                    planning[j]=False;j+=1
            lethal=physical[iy,ix]|planning
        d_u = float(dist[int(np.argmax(unobs))]) if unobs.any() else float("inf")
        d_l = float(dist[int(np.argmax(lethal))]) if lethal.any() else float("inf")
        return d_u, d_l

    # ------------------------------------------------------------------ helpers
    def xy_to_ij(self, x, y):
        half = (self.N - 1) * self.res / 2
        ix = int(np.clip(round((x + half) / self.res), 0, self.N - 1))
        iy = int(np.clip(round((y + half) / self.res), 0, self.N - 1))
        return iy, ix

    def ij_to_xy(self, iy, ix):
        half = (self.N - 1) * self.res / 2
        return ix * self.res - half, iy * self.res - half
