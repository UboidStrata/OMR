"""
Online monitoring of the assumptions behind the committed plan, and the meta-decision
continue / revise / revert.

The idea in one breath: when the robot commits to a plan it also commits to a set of
beliefs ("this corridor is firm and gently sloped, so it will take about 30 s"). While the
plan is executed, new evidence either agrees with those beliefs or starts to drift away from
them. We watch the drift with a sequential test (CUSUM) instead of a fixed threshold, so
small but persistent deviations are caught early, and then decide what to do about it by
comparing the expected cost of the three options.

Residuals (standardised deviations from the commitment-time belief):
  z_map   expected remaining cost over the next lookahead window vs. the committed value,
          divided by the committed uncertainty (geometry + terrain class evidence)
  z_slip  measured wheel slip vs. the slip the planner assumed where the robot stands
  z_att   measured roll/pitch vs. the slope the planner assumed (dynamics assumption)

Each residual feeds a one-sided CUSUM: S <- max(0, S + k*(z - k/2)), alarm when S > h.
k is the shift we want to detect (in sigma units), h sets the false-alarm/delay trade-off.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from . import planner as pl
from .instrumentation import timed, span
from . import telemetry, actionlog as al


class CUSUM:
    def __init__(self, k=1.0, h=5.0):
        self.k, self.h, self.S = k, h, 0.0
        self.history = []

    def reset(self):
        self.S = 0.0

    def update(self, z):
        self.S = max(0.0, self.S + self.k * (z - self.k / 2.0))
        return self.S > self.h


@dataclass
class Assumptions:
    """Snapshot of what the belief map said about the committed path when it was committed."""
    t_commit: float
    cell_cost: np.ndarray        # expected time per path cell
    cell_std: np.ndarray
    cell_slip: np.ndarray        # expected slip per path cell
    cell_slope: np.ndarray       # expected slope per path cell (deg)
    cell_pstuck: np.ndarray      # probability of bogging down per path cell
    cell_psoft: np.ndarray       # P(soft) per path cell
    p_level_high: float          # P(soft level > 0.85) at commit
    cell_step: np.ndarray        # step length per path cell in cell units (1 or sqrt 2)
    cost_total: float
    std_total: float
    risk_config: dict | None = None
    local_traction: bool = False
    res: float = .5
    path_xy: np.ndarray | None = None


def snapshot(belief, plan, t_now):
    t_mean, t_std, lethal, p_stuck = belief.cost_maps()
    s_mean, _ = belief.expected_slip()
    iy = np.array([q[0] for q in plan.path_ij]); ix = np.array([q[1] for q in plan.path_ij])
    if len(iy) > 1:
        step = np.concatenate([[0.0], np.hypot(np.diff(iy), np.diff(ix))])
    else:
        step = np.zeros(len(iy))
    if belief.cfg.get("geometry_contract",False) and len(iy)>1:
        step=np.r_[0.,np.linalg.norm(np.diff(plan.path_xy,axis=0),axis=1)/belief.res]
    if belief.cfg.get("objective_mode")=="integrated":
        from .risk import vertex_weights
        step = vertex_weights(plan.path_xy,belief.res)
    return Assumptions(t_commit=t_now, cell_cost=t_mean[iy, ix].copy(), cell_std=t_std[iy, ix].copy(),
                       cell_slip=s_mean[iy, ix].copy(), cell_slope=belief.slope[iy, ix].copy(),
                       cell_pstuck=p_stuck[iy, ix].copy(), cell_psoft=belief.p_soft[iy, ix].copy(),
                       p_level_high=belief.p_level_above(0.85), cell_step=step, cost_total=plan.cost, std_total=plan.std,
                       risk_config=dict(belief.cfg) if belief.cfg.get("objective_mode")=="integrated" else None,
                       local_traction=getattr(belief,"adaptive",None) is not None or belief.cfg.get("omr_local_revision_cost",False),res=belief.res,
                       path_xy=plan.path_xy.copy() if belief.cfg.get("objective_mode")=="integrated" else None)


def committed_remaining_cost(a, idx):
    """Expected cost of the committed path from index idx, in the same units as
    planner.evaluate_path (step-weighted time + C_fail x path stuck term)."""
    if getattr(a,"risk_config",None) is not None:
        from .risk import exposure_per_cell,vertex_weights
        cfg=a.risk_config
        # snapshot includes physical cell costs; charge the same spatial hazard
        # used by global search and response evaluation.
        charge=cfg.get("failure_cost_s",90.)*exposure_per_cell(a.cell_pstuck[idx:],a.res,cfg)
        return float(((a.cell_cost[idx:]+charge)*vertex_weights(a.path_xy[idx:],a.res)).sum())
    risk = pl.local_stuck_term(a.cell_pstuck[idx:]) if getattr(a,"local_traction",False) else pl.stuck_term(a.cell_psoft[idx:],a.p_level_high)
    return float((a.cell_cost[idx:] * a.cell_step[idx:]).sum()+pl.C_FAIL*risk)


def window_cost(a, start, stop):
    """Exactly the monitor's nonlinear lookahead functional for one forecast."""
    sl=slice(start,stop)
    if a.risk_config is not None:
        from .risk import components,vertex_weights
        weights=vertex_weights(a.path_xy[sl],a.res)
        return components(a.cell_cost[sl],a.cell_std[sl],a.cell_pstuck[sl],weights,a.res,a.risk_config)["mean"]
    risk=(pl.local_stuck_term(a.cell_pstuck[sl]) if a.local_traction else
          pl.stuck_term(a.cell_psoft[sl],a.p_level_high))
    return float((a.cell_cost[sl]*a.cell_step[sl]).sum()+pl.C_FAIL*risk)


class AssumptionMonitor:
    def __init__(self, lookahead_m=20.0, res=0.5, k=1.0, h_map=5.0, h_slip=5.0, h_att=5.0,
                 slip_sigma=0.15, att_sigma_deg=6.0, arming_s=1.0, validity_gate=False, max_yaw=.35, max_tilt_deg=12., corrected_writes=False):
        self.look = int(lookahead_m / res)
        self.res = res
        self.c_map = CUSUM(k, h_map)
        self.c_slip = CUSUM(k, h_slip)
        self.c_att = CUSUM(k, h_att)
        self.slip_sigma, self.att_sigma = slip_sigma, att_sigma_deg
        self.arming_s = arming_s
        self.validity_gate,self.max_yaw,self.max_tilt=validity_gate,max_yaw,max_tilt_deg
        self.assump = None
        self.last = dict(z_map=0.0, z_slip=0.0, z_att=0.0, S_map=0.0, S_slip=0.0, S_att=0.0)
        self.updated_this_tick = dict(map=False, slip=False, att=False)
        self.raw_alarms = set()
        self.commit_count = 0
        self.map_reference_time = None
        self.corrected_writes=corrected_writes
        self.own_writes=[]
        self.qualified_slip_ema=None
        self.own_window_delta=None

    def begin_tick(self):
        self.updated_this_tick = dict(map=False, slip=False, att=False)
        self.raw_alarms = set()

    def commit(self, belief, plan, t_now):
        self.assump = snapshot(belief, plan, t_now)
        self.commit_count += 1
        self.map_reference_time = t_now
        self.own_writes.clear()
        self.own_window_delta=None
        for c in (self.c_map, self.c_slip, self.c_att):
            c.reset()

    @timed("monitor.update")
    def update(self, belief, plan, idx, proprio, map_updated, t_now=None):
        """Returns the set of alarms raised this tick (subset of {'map','slip','att'})."""
        self.begin_tick()
        a = self.assump
        alarms = set()
        if a is None or plan is None:
            telemetry.monitor_sample(self,t_now,False)
            return alarms
        if t_now is not None and t_now - a.t_commit < self.arming_s:
            telemetry.monitor_sample(self,t_now,False)
            return alarms           # arming delay: the first scans after a commit refine the map
        # ---- map residual over the lookahead window (only when the map changed)
        with span('monitor.map_channel'):
            if map_updated:
                j0, j1 = idx, min(len(plan.path_ij), idx + self.look)
                if j1 - j0 > 2:
                    t_mean, t_std, lethal, p_stuck = belief.cost_maps()
                    iy = np.array([q[0] for q in plan.path_ij[j0:j1]]); ix = np.array([q[1] for q in plan.path_ij[j0:j1]])
                    st = a.cell_step[j0:j1]
                    now = (t_mean[iy, ix] * st).sum() + pl.C_FAIL * pl.stuck_term(belief.p_soft[iy, ix], belief.p_level_above(0.85))
                    then = (a.cell_cost[j0:j1] * st).sum() + pl.C_FAIL * pl.stuck_term(a.cell_psoft[j0:j1], a.p_level_high)
                    if getattr(a,"local_traction",False):
                        now = (t_mean[iy,ix]*st).sum()+pl.C_FAIL*pl.local_stuck_term(p_stuck[iy,ix])
                        then = (a.cell_cost[j0:j1]*st).sum()+pl.C_FAIL*pl.local_stuck_term(a.cell_pstuck[j0:j1])
                    if getattr(a,"risk_config",None) is not None:
                        from .risk import components,vertex_weights
                        st=vertex_weights(plan.path_xy[j0:j1],self.res)
                        now = components(t_mean[iy,ix],t_std[iy,ix],p_stuck[iy,ix],st,self.res,a.risk_config)["mean"]
                        then = components(a.cell_cost[j0:j1],a.cell_std[j0:j1],a.cell_pstuck[j0:j1],st,self.res,a.risk_config)["mean"]
                    if self.corrected_writes:
                        now=window_cost(snapshot(belief,plan,t_now),j0,j1)
                        then=window_cost(a,j0,j1)+sum(window_cost(post,j0,j1)-window_cost(pre,j0,j1)
                                                    for pre,post in self.own_writes)
                        if self.own_window_delta is not None:then+=self.own_window_delta[j0]
                    sig = math.sqrt(((a.cell_std[j0:j1] * st) ** 2).sum() * (3.0 / self.res) + 1.0)   # 1 s floor
                    z_map = (now - then) / sig
                    self.last["z_map"] = z_map
                    self.updated_this_tick["map"] = True
                    if self.c_map.update(z_map):
                        alarms.add("map")
        # ---- slip residual (dynamics / terrain-class assumption where the robot stands)
        with span('monitor.slip_channel'):
            j = min(idx, len(a.cell_slip) - 1)
            from .contracts import qualified_slip
            eligible=(not self.validity_gate or qualified_slip(proprio,self.max_yaw,self.max_tilt))
            if self.corrected_writes and self.validity_gate:
                eligible=eligible and np.isfinite(proprio.get("slip",np.nan))
            if eligible:
                measured=proprio["slip_ema"]
                if self.corrected_writes and self.validity_gate:
                    raw=float(proprio["slip"])
                    self.qualified_slip_ema=(raw if self.qualified_slip_ema is None else .7*self.qualified_slip_ema+.3*raw)
                    measured=self.qualified_slip_ema
                z_slip = (measured - a.cell_slip[j]) / self.slip_sigma
                self.last["z_slip"] = z_slip
                self.updated_this_tick["slip"] = True
                if self.c_slip.update(z_slip):
                    alarms.add("slip")
        # ---- attitude residual (slope assumption)
        with span('monitor.attitude_channel'):
            tilt = math.degrees(max(abs(proprio["roll"]), abs(proprio["pitch"])))
            z_att = (tilt - a.cell_slope[j]) / self.att_sigma
            self.last["z_att"] = z_att
            self.updated_this_tick["att"] = True
            if self.c_att.update(z_att):
                alarms.add("att")
        self.last.update(S_map=self.c_map.S, S_slip=self.c_slip.S, S_att=self.c_att.S)
        self.raw_alarms = set(alarms)
        telemetry.monitor_sample(self,t_now,True)
        if alarms:
            al.event("alarm_raw","monitor",channels=sorted(alarms),
                     S={c:getattr(self,"c_"+c).S for c in alarms})
        return alarms

    def record_own_write(self, before, after):
        """Retain applied increments without resetting forecasts or any CUSUM.

        Bound the ledger by merging old pairs into window-cost corrections for
        every possible fixed lookahead window. Nonlinear costs are evaluated
        before merging, never by adding/clamping probability deltas.
        """
        self.own_writes.append((before,after))
        if len(self.own_writes)>16:
            n=len(self.assump.cell_cost)
            if self.own_window_delta is None or len(self.own_window_delta)!=n:
                self.own_window_delta=np.zeros(n)
            pre,post=self.own_writes.pop(0)
            for i in range(n):
                j=min(n,i+self.look)
                self.own_window_delta[i]+=window_cost(post,i,j)-window_cost(pre,i,j)
        al.event("own_write_recorded","monitor",commitment=self.commit_count,pairs=len(self.own_writes))

    def rebase_map(self, belief, plan, t_now):
        """Explicit model-revision baseline, not a new commitment or arming delay.

        Only map forecast fields change. Slip/attitude references remain those
        of the commitment; their detectors are neither reset nor re-armed.
        """
        fresh=snapshot(belief,plan,t_now)
        for key in ("cell_cost","cell_std","cell_psoft","p_level_high","cell_pstuck"):
            if hasattr(fresh,key):setattr(self.assump,key,getattr(fresh,key))
        self.c_map.reset()
        self.map_reference_time=t_now
        al.event("map_reference_rebased","monitor",reason="own_inference",commitment=self.commit_count)

    def reset_alarms(self):
        for c in (self.c_map, self.c_slip, self.c_att):
            c.reset()


def inject_patch_evidence(belief, x, y, heading=None, patch_radius_m=14.0, patch_w=4.0, patch_decay_m=7.0,
                          rear_allowance_m=1.0):
    """Patch-scale soft-sand evidence around a confirmed contact point (spatial prior: soft
    sand comes in patches ~15-20 m across). The robot has just crossed the patch boundary, so
    the patch lies AHEAD of the contact point: the evidence covers the half-plane in the
    direction of travel (plus 1 m), never the ground already driven over. Used by the monitor;
    optionally by every strategy (cfg patch_update="common")."""
    if getattr(belief,"hypotheses",None) is not None:
        belief.add_traction_hypothesis((x,y,heading or 0.),source="patch_inference",
            forward=patch_radius_m,lateral=patch_radius_m,strength=patch_w)
        return
    cy, cx = belief.xy_to_ij(x, y)
    rc = int(math.ceil(patch_radius_m / belief.res))
    y0, y1 = max(0, cy - rc), min(belief.N, cy + rc + 1)
    x0, x1 = max(0, cx - rc), min(belief.N, cx + rc + 1)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    dy, dx = (yy - cy) * belief.res, (xx - cx) * belief.res
    d = np.hypot(dy, dx)
    w = patch_w * np.exp(-d / patch_decay_m) * (d <= patch_radius_m)
    if heading is not None:
        ahead = dx * math.cos(heading) + dy * math.sin(heading)
        w = w * (ahead >= -rear_allowance_m)
    belief.a_soft[y0:y1, x0:x1] += w
    if hasattr(belief,"invalidate_reads"):belief.invalidate_reads()


def inject_corridor_evidence(belief, plan, idx, slip, heading=None, length_m=10.0, w0=4.0, decay_m=6.0,
                             patch_kwargs=None):
    """Plan-conditioned belief revision: the assumption 'this corridor is firm' has just been
    contradicted by the wheels. The belief is revised at the scale of the assumption, not only
    under the wheels: (1) along the committed corridor ahead with decaying evidence, and (2) in
    a patch around the contact point, because soft sand comes in patches of several metres
    (a spatial prior on terrain class). The normal proprioceptive update (1.5 m, every
    strategy) stays unchanged; this is the extra, monitor-triggered part."""
    if getattr(belief,"hypotheses",None) is not None:
        x,y = plan.path_xy[min(idx,len(plan.path_xy)-1)]
        belief.add_traction_hypothesis((x,y,heading or 0.),source="corridor_inference",
            forward=length_m,lateral=min(3.,length_m),strength=w0)
        return
    if hasattr(belief,"invalidate_reads"):belief.invalidate_reads()
    n = int(length_m / belief.res)
    for k, (iy, ix) in enumerate(plan.path_ij[idx:idx + n]):
        d = k * belief.res
        w = w0 * math.exp(-d / decay_m)
        belief.a_soft[iy, ix] += w
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                yy, xx = iy + dy, ix + dx
                if 0 <= yy < belief.N and 0 <= xx < belief.N and (dy or dx):
                    belief.a_soft[yy, xx] += 0.5 * w
    # patch-scale evidence around the contact point
    if idx < len(plan.path_ij):
        x, y = plan.path_xy[idx]
        if heading is None and idx + 2 < len(plan.path_xy):
            nx, ny = plan.path_xy[idx + 2]
            heading = math.atan2(ny - y, nx - x)
        inject_patch_evidence(belief, x, y, heading, **(patch_kwargs or {}))


def patch_settings(cfg):
    gain = cfg.get("propagation_gain", 1.0)
    return dict(patch_radius_m=cfg.get("patch_radius_m", 14.0),
                patch_w=gain * cfg.get("patch_weight", 4.0),
                patch_decay_m=cfg.get("patch_decay_m", 7.0),
                rear_allowance_m=cfg.get("patch_rear_allowance_m", 1.0))


def inject_configured_evidence(belief, plan, idx, slip, heading, cfg):
    inject_corridor_evidence(belief, plan, idx, slip, heading,
                            length_m=cfg.get("corridor_length_m", 10.0),
                            w0=cfg.get("propagation_gain", 1.0) * cfg.get("corridor_weight", 4.0),
                            decay_m=cfg.get("corridor_decay_m", 6.0), patch_kwargs=patch_settings(cfg))


@dataclass
class Decision:
    action: str                 # continue | revise | revert | hold (checked contract)
    J_cont: float
    J_revise: float
    J_revert: float
    plan: object = None         # new plan when action != continue
    revert_point: int = -1
    detail: dict = field(default_factory=dict)


def choose_action(cont, revise, revert, *, switch_s=3., switch_fraction=.05,
                  return_s=4., return_fraction=.08):
    """Select only switches that pass their own margin; ties retain continuation."""
    finite = lambda value: value is not None and math.isfinite(value)
    margin = max(switch_s, switch_fraction*cont) if finite(cont) else 0.
    def admissible(value):
        return finite(value) and (not finite(cont) or (value < cont and cont-value >= margin))
    can_revise, can_return = admissible(revise), admissible(revert)
    if can_return and finite(revise):
        can_return = revert < revise-max(return_s, return_fraction*revise)
    if can_return:return "revert"
    if can_revise:return "revise"
    return "continue" if finite(cont) else "hold"


@timed("supervisor.meta_decide")
def meta_decide(belief, plan, idx, pose, traversed_xy, decision_points, goal_xy, t_now,
                lam=0.7, hysteresis=0.05, v_nominal=1.5, allow_revert=True,
                switch_margin_s=3.0, return_margin_s=4.0, return_margin_fraction=0.08,
                turn_cost_s=None, feasibility_mode="legacy", max_candidate_stuck=1.0,
                capture_paths=False, local_motion_penalty=None):
    """Compare continue / revise / revert under the current belief (risk-aware: mean + lam*std).
    Reverting means driving back along the path actually driven (known-good ground) to a
    decision point and taking the alternative from there."""
    checked = feasibility_mode == "checked"
    turn_cost_s = T_TURN if turn_cost_s is None else turn_cost_s
    remaining = plan.path_xy[idx:]
    with span('supervisor.score_continue'):
        m, s, ps, blocked = pl.evaluate_path(belief, remaining, skip_block_m=1.6)
        J_cont = (m + lam * s) if not blocked and not (checked and ps > max_candidate_stuck) else float("inf")
    shared=getattr(belief,"cfg",{}).get("shared_admissibility",False)
    if shared:
        from .feasibility import screen_path
        blocked=not screen_path(belief,remaining,pose,allow_start_exit=True,goal_xy=goal_xy).ok
        J_cont=(m+lam*s) if not blocked and ps<=max_candidate_stuck else float("inf")
    detail = dict(p_stuck_cont=ps, blocked=blocked, candidates=[], return_candidates_considered=0)

    def describe(action, path, mean=None, std=None, risk=None, score=float("inf"),
                 turn=0.0, rejection=None, **extra):
        item = dict(blocking_detail=dict(getattr(belief,"last_path_screen",{}) or {}) if rejection in ("geometry_or_avoidance","backtrack_blocked_or_risky","alternative_blocked_or_risky") else None, action=action, mean_cost_s=mean, std_cost_s=std,
                    stuck_term=risk, score=score, turn_charge_s=turn,
                    rejection=rejection, **extra)
        if mean is not None and risk is not None:
            item["traversal_time_s"] = mean - pl.C_FAIL * risk
            item["failure_charge_s"] = pl.C_FAIL * risk
            item["uncertainty_charge_s"] = lam * std
            if getattr(belief,"cfg",{}).get("objective_mode")=="integrated" and path is not None:
                components=pl.integrated_path_components(belief,path)
                item.update(traversal_time_s=components["traversal_time_s"],
                            failure_charge_s=components["failure_charge_s"],
                            failure_exposure=components["exposure"],
                            uncertainty_interpretation="fully correlated standard-deviation upper bound")
        if path is not None:
            item["path_points"] = len(path)
            if capture_paths:
                item["path_xy"] = np.asarray(path).tolist()
        detail["candidates"].append(item)

    if local_motion_penalty is not None and np.isfinite(J_cont):
        J_cont += local_motion_penalty(remaining, pose)
    describe("continue", remaining, m, s, ps, J_cont,
             rejection="geometry_or_avoidance" if blocked else "stuck_limit" if checked and ps > max_candidate_stuck else None)

    # revise: fresh plan from where we are (+ turn-around time if it starts with a U-turn, the same
    # charge a revert pays)
    with span('supervisor.score_revise'):
        new = pl.plan_path(belief, (pose[0], pose[1]), goal_xy, lam=lam, t_now=t_now,allow_start_exit=True)
        if new is not None:
            m2, s2, ps2, blocked2 = pl.evaluate_path(belief, new.path_xy, skip_block_m=1.6)
            if shared:blocked2=not screen_path(belief,new.path_xy,pose,allow_start_exit=True,goal_xy=goal_xy).ok
            turn = turn_cost_s if _starts_with_uturn(new.path_xy, pose) else 0.0
            J_revise = m2 + lam * s2 + turn
            if checked and (blocked2 or ps2 > max_candidate_stuck):
                J_revise = float("inf")
            elif local_motion_penalty is not None:
                J_revise += local_motion_penalty(new.path_xy, pose)
            describe("revise", new.path_xy, m2, s2, ps2, J_revise, turn,
                     "geometry_or_avoidance" if checked and blocked2 else "stuck_limit" if checked and ps2 > max_candidate_stuck else None)
        else:
            J_revise = float("inf")
            describe("revise", None, rejection="no_route")

    # revert: back to the best decision point behind us
    with span('supervisor.score_return'):
        J_revert, best_dp, best_plan = float("inf"), None, None
        if allow_revert:
            ahead = plan.path_xy[idx:]
            horizon=getattr(belief,"cfg",{}).get("return_avoid_horizon_m",0.)
            if horizon>0 and len(ahead):
                distance=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(ahead,axis=0),axis=1))]
                ahead=ahead[(distance<=horizon)&(np.linalg.norm(ahead-np.asarray(goal_xy),axis=1)>3.)]
            avoid = pl.corridor_mask(belief, ahead, 3.0) if len(ahead) else None
            for dp in decision_points:
                detail["return_candidates_considered"] += 1
                if dp.index >= 0 and dp.index >= idx - 2:
                    continue
                # time to drive back along what we actually drove
                back = _traversed_segment_back(traversed_xy, dp.xy)
                if back is None:
                    describe("revert", None, rejection="no_matching_history", anchor=list(dp.xy))
                    continue
                # the driven segment: expected traversal time under the current belief, but no stuck
                # probability, because the robot has just driven it (known ground); plus turn-around time
                mb, sb, psb, blockedb = pl.evaluate_path(belief, back, skip_block_m=1.6 if checked else 1e9,
                                                       stuck=checked)
                if shared:blockedb=not screen_path(belief,back,pose,allow_start_exit=True).ok
                if checked and (blockedb or psb > max_candidate_stuck):
                    describe("revert", back, mb, sb, psb, rejection="backtrack_blocked_or_risky", anchor=list(dp.xy))
                    continue
                t_back = mb + turn_cost_s
                if (belief.cfg.get("dp_bound_pruning",False) and lam>=0
                        and np.isfinite(J_revert) and np.isfinite(t_back+lam*sb)
                        and t_back+lam*sb >= J_revert):
                    describe("revert",None,rejection="non_improving_return_bound",
                             anchor=list(dp.xy),lower_bound_s=t_back+lam*sb)
                    continue
                alt = pl.plan_path(belief, dp.xy, goal_xy, lam=lam, avoid_mask=avoid, t_now=t_now,allow_start_exit=False)
                if alt is None:
                    describe("revert", back, rejection="no_alternative", anchor=list(dp.xy))
                    continue
                ma, sa, psa, blockeda = pl.evaluate_path(belief, alt.path_xy, skip_block_m=1.6)
                if shared:blockeda=not screen_path(belief,alt.path_xy,dp.xy,allow_start_exit=False,goal_xy=goal_xy).ok
                if checked and (blockeda or psa > max_candidate_stuck):
                    describe("revert", alt.path_xy, ma, sa, psa, rejection="alternative_blocked_or_risky", anchor=list(dp.xy))
                    continue
                J = t_back + ma + lam * (sa + sb)
                if local_motion_penalty is not None:
                    J += local_motion_penalty(back, pose)
                describe("revert", None, score=J, turn=turn_cost_s, anchor=list(dp.xy),
                         back_mean_s=mb, back_std_s=sb, back_stuck=psb,
                         alternative_mean_s=ma, alternative_std_s=sa, alternative_stuck=psa,
                         back_path_xy=np.asarray(back).tolist() if capture_paths else None,
                         alternative_path_xy=np.asarray(alt.path_xy).tolist() if capture_paths else None)
                if J < J_revert:
                    J_revert, best_dp = J, dp
                    full = np.vstack([back, alt.path_xy[1:]]) if len(alt.path_xy) > 1 else back
                    best_plan = pl.Plan(path_ij=[belief.xy_to_ij(x, y) for x, y in full], path_xy=full,
                                        cost=J, std=sa, cell_cost=np.full(len(full), J / max(len(full), 1)),
                                        cell_std=np.zeros(len(full)), t_commit=t_now, kind="revert")
                    best_plan.return_alternative = alt
                    best_plan.return_avoid_mask = None if avoid is None else avoid.copy()
                    best_plan.return_end_index = len(back)-1
                    best_plan.alt_start_index = len(back) if len(alt.path_xy)>1 else None
                    best_plan.return_anchor_xy = tuple(best_dp.xy)
                    best_plan.return_anchor_id = tuple(round(float(v),6) for v in best_dp.xy)
    action = choose_action(J_cont,J_revise,J_revert,switch_s=switch_margin_s,
                           switch_fraction=hysteresis,return_s=return_margin_s,
                           return_fraction=return_margin_fraction)
    detail["selected_action"] = action
    detail["selected_score"] = dict(continue_=J_cont,revise=J_revise,revert=J_revert).get(
        "continue_" if action=="continue" else action,float("inf"))
    detail["switch_margin_s"] = max(switch_margin_s,hysteresis*J_cont) if np.isfinite(J_cont) else 0.
    if action=="revert":return Decision(action,J_cont,J_revise,J_revert,best_plan,best_dp.index,detail)
    if action=="revise":return Decision(action,J_cont,J_revise,J_revert,new,-1,detail)
    return Decision(action if checked or action!="hold" else "continue",J_cont,J_revise,J_revert,None,-1,detail)


T_TURN = 6.0     # time charged for turning the vehicle around (revert) or for a U-turn start (revise)


def _starts_with_uturn(path_xy, pose, look_m=3.0):
    """True if the first metres of path_xy head more than 100 deg away from the current heading."""
    if path_xy is None or len(path_xy) < 2:
        return False
    d = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(path_xy[:, 0]), np.diff(path_xy[:, 1])))])
    k = int(np.searchsorted(d, look_m)); k = min(max(k, 1), len(path_xy) - 1)
    ang = math.atan2(path_xy[k, 1] - pose[1], path_xy[k, 0] - pose[0]) - pose[2]
    ang = (ang + math.pi) % (2 * math.pi) - math.pi
    return abs(ang) > math.radians(100.0)


def _traversed_segment_back(traversed_xy, dp_xy, min_spacing=0.5):
    """Sub-sampled reverse of the driven path from now back to the point nearest dp_xy."""
    if traversed_xy is None or len(traversed_xy) < 2:
        return None
    tr = np.asarray(traversed_xy)
    d = np.hypot(tr[:, 0] - dp_xy[0], tr[:, 1] - dp_xy[1])
    k = int(np.argmin(d))
    if d[k] > 3.0:
        return None
    seg = tr[k:][::-1]
    keep = [seg[0]]
    for q in seg[1:]:
        if np.hypot(q[0] - keep[-1][0], q[1] - keep[-1][1]) >= min_spacing:
            keep.append(q)
    return np.array(keep)
