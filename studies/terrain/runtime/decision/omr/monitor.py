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


def snapshot(belief, plan, t_now):
    t_mean, t_std, lethal, p_stuck = belief.cost_maps()
    s_mean, _ = belief.expected_slip()
    iy = np.array([q[0] for q in plan.path_ij]); ix = np.array([q[1] for q in plan.path_ij])
    if len(iy) > 1:
        step = np.concatenate([[0.0], np.hypot(np.diff(iy), np.diff(ix))])
    else:
        step = np.zeros(len(iy))
    return Assumptions(t_commit=t_now, cell_cost=t_mean[iy, ix].copy(), cell_std=t_std[iy, ix].copy(),
                       cell_slip=s_mean[iy, ix].copy(), cell_slope=belief.slope[iy, ix].copy(),
                       cell_pstuck=p_stuck[iy, ix].copy(), cell_psoft=belief.p_soft[iy, ix].copy(),
                       p_level_high=belief.p_level_above(0.85), cell_step=step, cost_total=plan.cost, std_total=plan.std)


def committed_remaining_cost(a, idx):
    """Expected cost of the committed path from index idx, in the same units as
    planner.evaluate_path (step-weighted time + C_fail x path stuck term)."""
    return float((a.cell_cost[idx:] * a.cell_step[idx:]).sum()
                 + pl.C_FAIL * pl.stuck_term(a.cell_psoft[idx:], a.p_level_high))


class AssumptionMonitor:
    def __init__(self, lookahead_m=20.0, res=0.5, k=1.0, h_map=5.0, h_slip=5.0, h_att=5.0,
                 slip_sigma=0.15, att_sigma_deg=6.0, arming_s=1.0):
        self.look = int(lookahead_m / res)
        self.res = res
        self.c_map = CUSUM(k, h_map)
        self.c_slip = CUSUM(k, h_slip)
        self.c_att = CUSUM(k, h_att)
        self.slip_sigma, self.att_sigma = slip_sigma, att_sigma_deg
        self.arming_s = arming_s
        self.assump = None
        self.last = dict(z_map=0.0, z_slip=0.0, z_att=0.0, S_map=0.0, S_slip=0.0, S_att=0.0)
        self.updated_this_tick = dict(map=False, slip=False, att=False)
        self.raw_alarms = set()
        self.commit_count = 0

    def begin_tick(self):
        self.updated_this_tick = dict(map=False, slip=False, att=False)
        self.raw_alarms = set()

    def commit(self, belief, plan, t_now):
        self.assump = snapshot(belief, plan, t_now)
        self.commit_count += 1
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
                    sig = math.sqrt(((a.cell_std[j0:j1] * st) ** 2).sum() * (3.0 / self.res) + 1.0)   # 1 s floor
                    z_map = (now - then) / sig
                    self.last["z_map"] = z_map
                    self.updated_this_tick["map"] = True
                    if self.c_map.update(z_map):
                        alarms.add("map")
        # ---- slip residual (dynamics / terrain-class assumption where the robot stands)
        with span('monitor.slip_channel'):
            j = min(idx, len(a.cell_slip) - 1)
            z_slip = (proprio["slip_ema"] - a.cell_slip[j]) / self.slip_sigma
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


@timed("supervisor.meta_decide")
def meta_decide(belief, plan, idx, pose, traversed_xy, decision_points, goal_xy, t_now,
                lam=0.7, hysteresis=0.05, v_nominal=1.5, allow_revert=True,
                switch_margin_s=3.0, return_margin_s=4.0, return_margin_fraction=0.08,
                turn_cost_s=None, feasibility_mode="legacy", max_candidate_stuck=1.0,
                capture_paths=False):
    """Compare continue / revise / revert under the current belief (risk-aware: mean + lam*std).
    Reverting means driving back along the path actually driven (known-good ground) to a
    decision point and taking the alternative from there."""
    checked = feasibility_mode == "checked"
    turn_cost_s = T_TURN if turn_cost_s is None else turn_cost_s
    remaining = plan.path_xy[idx:]
    with span('supervisor.score_continue'):
        m, s, ps, blocked = pl.evaluate_path(belief, remaining, skip_block_m=1.6)
        J_cont = (m + lam * s) if not blocked and not (checked and ps > max_candidate_stuck) else float("inf")
    detail = dict(p_stuck_cont=ps, blocked=blocked, candidates=[], return_candidates_considered=0)

    def describe(action, path, mean=None, std=None, risk=None, score=float("inf"),
                 turn=0.0, rejection=None, **extra):
        item = dict(blocking_detail=getattr(belief,"last_path_screen",None) if rejection in ("geometry_or_avoidance","backtrack_blocked_or_risky","alternative_blocked_or_risky") else None, action=action, mean_cost_s=mean, std_cost_s=std,
                    stuck_term=risk, score=score, turn_charge_s=turn,
                    rejection=rejection, **extra)
        if mean is not None and risk is not None:
            item["traversal_time_s"] = mean - pl.C_FAIL * risk
            item["failure_charge_s"] = pl.C_FAIL * risk
            item["uncertainty_charge_s"] = lam * std
        if path is not None:
            item["path_points"] = len(path)
            if capture_paths:
                item["path_xy"] = np.asarray(path).tolist()
        detail["candidates"].append(item)

    describe("continue", remaining, m, s, ps, J_cont,
             rejection="geometry_or_avoidance" if blocked else "stuck_limit" if checked and ps > max_candidate_stuck else None)

    # revise: fresh plan from where we are (+ turn-around time if it starts with a U-turn, the same
    # charge a revert pays)
    with span('supervisor.score_revise'):
        new = pl.plan_path(belief, (pose[0], pose[1]), goal_xy, lam=lam, t_now=t_now)
        if new is not None:
            m2, s2, ps2, blocked2 = pl.evaluate_path(belief, new.path_xy, skip_block_m=1.6)
            turn = turn_cost_s if _starts_with_uturn(new.path_xy, pose) else 0.0
            J_revise = m2 + lam * s2 + turn
            if checked and (blocked2 or ps2 > max_candidate_stuck):
                J_revise = float("inf")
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
                if checked and (blockedb or psb > max_candidate_stuck):
                    describe("revert", back, mb, sb, psb, rejection="backtrack_blocked_or_risky", anchor=list(dp.xy))
                    continue
                t_back = mb + turn_cost_s
                alt = pl.plan_path(belief, dp.xy, goal_xy, lam=lam, avoid_mask=avoid, t_now=t_now)
                if alt is None:
                    describe("revert", back, rejection="no_alternative", anchor=list(dp.xy))
                    continue
                ma, sa, psa, blockeda = pl.evaluate_path(belief, alt.path_xy, skip_block_m=1.6)
                if checked and (blockeda or psa > max_candidate_stuck):
                    describe("revert", alt.path_xy, ma, sa, psa, rejection="alternative_blocked_or_risky", anchor=list(dp.xy))
                    continue
                J = t_back + ma + lam * (sa + sb)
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
                    best_plan.alt_start_index = len(back)
    best = min(J_cont, J_revise, J_revert)
    if not np.isfinite(best):
        return Decision("hold" if checked else "continue", J_cont, J_revise, J_revert, None, -1, detail)
    margin = max(switch_margin_s, hysteresis * J_cont) if np.isfinite(J_cont) else 0.0
    detail["switch_margin_s"] = margin
    if best == J_cont or best > J_cont - margin:
        return Decision("continue", J_cont, J_revise, J_revert, None, -1, detail)
    # reverting is the more drastic manoeuvre (turn around / reverse on possibly poor ground),
    # so it has to beat a fresh forward plan by a clear margin; if no forward plan exists, revert
    if not np.isfinite(J_revise) or J_revert < J_revise - max(return_margin_s, return_margin_fraction * J_revise):
        return Decision("revert", J_cont, J_revise, J_revert, best_plan, best_dp.index, detail)
    return Decision("revise", J_cont, J_revise, J_revert, new, -1, detail)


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
