"""
Decision policies share sensing interfaces, the planner and tracker. Triggers,
alarm-conditioned evidence revision and response options differ between policies;
whole-policy comparisons are not automatically detector-only ablations.

  periodic     replan from the current pose every T seconds (time-triggered)
  threshold    replan when the expected remaining cost has grown by more than tau x the
               committed value (fixed threshold on the plan's cost deviation)
  reactive     replan only when the path is blocked
  omr          (ours) assumption monitoring with sequential tests, plan-conditioned belief
               revision, and the continue / revise / revert meta-decision
  omr_norevert ablation: same monitor, but only continue / revise
  thr_revert   ablation: fixed-threshold trigger, but with the revert option
"""
from __future__ import annotations

import numpy as np
from .instrumentation import timed

from . import planner as pl
from . import monitor as mon
from . import telemetry, actionlog as al


class Strategy:
    name = "base"

    def __init__(self, belief, goal_xy, cfg=None):
        self.belief, self.goal = belief, goal_xy
        self.cfg = cfg or {}
        self.lam_plan = self.cfg.get("lam_plan", 0.7)   # risk weight used when planning (same for all)
        self.t_last_replan = -1e9                       # replans are at least 1 s apart, for every policy
        self.plan = None
        self.tracker = pl.PurePursuit(v_max=self.cfg.get("v_max", 2.0),
                                      lookahead=self.cfg.get("tracker_lookahead_m", 2.2),
                                      w_max=self.cfg.get("tracker_w_max", 1.3),
                                      a_brake=self.cfg.get("tracker_a_brake", 1.2))
        self.control_dt = 0.1
        self.plan_version = 0
        self.hold = False
        self.events = []
        self.n_replans = self.n_reverts = self.n_alarms = 0
        self.last_decision = None
        self.committed_remaining = None
        self.controller_stop_reason = None
        self.controller_stop_started = None
        self.controller_retry_at = 0.0
        self.controller_retry_count = 0
        self.controller_replans_total = 0
        self.navigation_failure = None

    # -- helpers
    def _commit(self, plan, t, reason):
        if plan is None:
            return False
        self.plan = plan
        self.plan_version += 1
        self.hold = False
        self.plan.t_commit = t
        self.tracker.reset()
        if reason != "revert":
            self.n_replans += 1
        self.events.append((t, reason))
        telemetry.commit(plan,reason,self.plan_version)
        return True

    def replan(self, pose, t, reason="replan", lam=None):
        lam = self.lam_plan if lam is None else lam
        plan = pl.plan_path(self.belief, (pose[0], pose[1]), self.goal, lam=lam, t_now=t)
        ok = self._commit(plan, t, reason)
        if ok:
            self.t_last_replan = t
        return ok

    def can_replan(self, t):
        return t - self.t_last_replan >= self.cfg.get("decision_interval_s", 1.0)

    def retry_controller_stop(self,t,pose):
        """A tracker veto invalidates execution even if grid-route costs look fine.

        Shared checked-mode repair, not a new slip inference or blind reverse.
        Retry at the existing decision interval; never wait forever on zero
        command when the physical stuck detector cannot apply.
        """
        if self.cfg.get("feasibility_mode","legacy")!="checked" or self.controller_stop_reason is None:
            return None
        if self.controller_stop_started is None:
            self.controller_stop_started=t
            self.events.append((t,"controller_stop:"+self.controller_stop_reason))
            al.event("controller_stop","supervisor",reason=self.controller_stop_reason)
            self.controller_retry_at=t+max(self.control_dt,self.cfg.get("decision_interval_s",1.0))
        # Brief stops can clear on the next scan. Let the tracker retry during
        # one decision interval, and respect spacing from the last commitment.
        ready=max(self.controller_retry_at,self.t_last_replan+self.cfg.get("decision_interval_s",1.0))
        if t+1e-9 < ready:
            return "controller_hold"
        if self.controller_retry_count>=3:
            self.navigation_failure="controller_blocked"
            self.hold=True
            self.events.append((t,"controller_blocked:"+self.controller_stop_reason))
            al.event("controller_blocked","supervisor",reason=self.controller_stop_reason,
                     attempts=self.controller_retry_count)
            return "controller_blocked"
        self.controller_retry_count+=1
        self.controller_replans_total+=1
        self.controller_retry_at=t+max(self.control_dt,self.cfg.get("decision_interval_s",1.0))
        self.events.append((t,"controller_retry:"+self.controller_stop_reason))
        al.event("controller_retry","supervisor",reason=self.controller_stop_reason,
                 attempt=self.controller_retry_count)
        if not self.replan(pose,t,"controller_stop_replan"):
            self.hold=True
        return "controller_replan"

    def reset(self, pose, t):
        return self.replan(pose, t, "initial")

    def blocked(self, idx, skip_m=1.6):
        """Is the committed path ahead blocked by likely-lethal cells? The first `skip_m` metres
        are not checked (the robot is already there, and the inflated lethal band around a crest
        or wall would otherwise flag the cells under the wheels). Legacy returns check only
        the alternative; checked-mode returns also check the remaining driven-back portion."""
        if self.plan is None:
            return True
        start = idx
        if self.plan.kind == "revert" and self.cfg.get("feasibility_mode", "legacy") != "checked":
            start = max(idx, getattr(self.plan, "alt_start_index", 0) or 0)
        path = self.plan.path_xy[start:]
        if len(path) < 2:
            return False
        if self.belief.fast_path_checks:
            return pl.path_blocked(self.belief,path,skip_block_m=skip_m)
        m, s, ps, blocked = pl.evaluate_path(self.belief, path, skip_block_m=skip_m, stuck=False)
        return blocked

    def off_path(self, pose, idx):
        if self.plan is None:
            return True
        d = np.hypot(self.plan.path_xy[idx, 0] - pose[0], self.plan.path_xy[idx, 1] - pose[1])
        return d > 4.0

    @timed("supervisor.policy_step")
    def step(self, t, pose, proprio, map_updated, traversed_xy):
        raise NotImplementedError

    def command(self, pose):
        if self.cfg.get("feasibility_mode", "legacy") == "checked" and (self.plan is None or self.hold):
            return 0.0, 0.0, self.tracker.idx
        rev = self.plan.kind == "revert" and self.tracker.idx < min(getattr(self.plan, "alt_start_index", 0) or 0, 12)
        v, w, idx = self.tracker.step(pose, self.plan.path_xy, self.belief, reverse_ok=rev)
        if self.cfg.get("feasibility_mode","legacy")=="checked":
            reason=getattr(self.tracker,"last_stop_reason",None)
            if v==0.0 and w==0.0 and reason is not None:
                self.controller_stop_reason=reason
            elif v!=0.0 or w!=0.0:
                self.controller_stop_reason=None
                self.controller_stop_started=None
                self.controller_retry_count=0
                self.controller_retry_at=0.0
        return v, w, idx


class Periodic(Strategy):
    name = "periodic"

    def __init__(self, belief, goal_xy, cfg=None):
        super().__init__(belief, goal_xy, cfg)
        self.T = self.cfg.get("period", 2.0)
        self.t_last = -1e9

    def reset(self, pose, t):
        ok = super().reset(pose, t); self.t_last = t; return ok

    @timed("supervisor.policy_step")
    def step(self, t, pose, proprio, map_updated, traversed_xy):
        response=self.retry_controller_stop(t,pose)
        if response is not None:return response
        idx = self.tracker.idx
        if (self.blocked(idx) or self.off_path(pose, idx)) and self.can_replan(t):
            self.replan(pose, t, "blocked"); self.t_last = t; return "blocked"
        if t - self.t_last >= self.T:
            self.replan(pose, t, "periodic"); self.t_last = t; return "periodic"
        return None


class FixedThreshold(Strategy):
    name = "threshold"

    def __init__(self, belief, goal_xy, cfg=None):
        super().__init__(belief, goal_xy, cfg)
        self.tau = self.cfg.get("tau", 0.25)

    def _commit(self, plan, t, reason):
        ok = super()._commit(plan, t, reason)
        if ok:
            self.assump = mon.snapshot(self.belief, plan, t)
        return ok

    @timed("supervisor.policy_step")
    def step(self, t, pose, proprio, map_updated, traversed_xy):
        response=self.retry_controller_stop(t,pose)
        if response is not None:return response
        idx = self.tracker.idx
        if (self.blocked(idx) or self.off_path(pose, idx)) and self.can_replan(t):
            self.replan(pose, t, "blocked"); return "blocked"
        if map_updated and self.can_replan(t):
            m, s, ps, _ = pl.evaluate_path(self.belief, self.plan.path_xy[idx:], skip_block_m=1.6)
            then = mon.committed_remaining_cost(self.assump, idx)     # same units as m
            if then > 1.0 and m > (1.0 + self.tau) * then:
                self.n_alarms += 1
                self.replan(pose, t, "threshold"); return "threshold"
        return None


class Reactive(Strategy):
    name = "reactive"

    @timed("supervisor.policy_step")
    def step(self, t, pose, proprio, map_updated, traversed_xy):
        response=self.retry_controller_stop(t,pose)
        if response is not None:return response
        idx = self.tracker.idx
        if (self.blocked(idx) or self.off_path(pose, idx)) and self.can_replan(t):
            self.replan(pose, t, "blocked"); return "blocked"
        return None


class OMR(Strategy):
    """Online Monitoring, Revising and Reverting (ours)."""
    name = "omr"

    def __init__(self, belief, goal_xy, cfg=None):
        super().__init__(belief, goal_xy, cfg)
        c = self.cfg
        self.lam = c.get("lam", self.lam_plan)
        self.allow_revert = c.get("allow_revert", True)
        self.monitor = mon.AssumptionMonitor(res=belief.res, k=c.get("k", 1.0), h_map=c.get("h_map", 8.0),
                                             h_slip=c.get("h_slip") if c.get("h_slip") is not None else c.get("h", 5.0),
                                             h_att=c.get("h_att") if c.get("h_att") is not None else c.get("h", 5.0),
                                             lookahead_m=c.get("monitor_lookahead_m", 20.0),
                                             arming_s=c.get("monitor_arming_s", 1.0),
                                             slip_sigma=c.get("slip_sigma", 0.15), att_sigma_deg=c.get("att_sigma_deg", 6.0))
        self.cooldown = 0.0
        self.alt_start_index = None
        self.last_alarms = set()
        self.t_last_decision = -1e9
        self.dp_memory = []
        self.used_dps = []
        self.hold_retry_events = []

    def _commit(self, plan, t, reason):
        ok = super()._commit(plan, t, reason)
        if ok:
            if reason != "revert":
                pl.compute_decision_points(self.belief, plan, self.goal, lam=self.lam, t_now=t,
                                           spacing_m=self.cfg.get("dp_spacing_m", 8.0),
                                           max_ratio=self.cfg.get("dp_max_ratio", 2.5))
                self.alt_start_index = None
                # decision-point memory: keep every decision point we have passed or planned,
                # so that a revert can target a fork from an earlier plan too
                for dp in plan.decision_points:
                    if not any(np.hypot(dp.xy[0] - m.xy[0], dp.xy[1] - m.xy[1]) < 2.0 for m in self.dp_memory):
                        self.dp_memory.append(dp)
            else:
                self.alt_start_index = getattr(plan, "alt_start_index", None)
            self.monitor.commit(self.belief, plan, t)
        return ok

    def _candidate_dps(self, pose, idx, traversed_xy):
        """Decision points behind us: from the current plan and from memory (reachable along
        the driven path, within 40 m)."""
        cands = []
        cur = self.plan.decision_points if self.plan.kind == "forward" else []
        for dp in cur:
            if dp.index < idx - 2:
                cands.append(dp)
        def unused(dp):
            return not any(np.hypot(dp.xy[0] - u[0], dp.xy[1] - u[1]) < 3.0 for u in self.used_dps)
        cands = [c for c in cands if unused(c)]
        tr = np.asarray(traversed_xy) if traversed_xy is not None else None
        for m in self.dp_memory:
            if np.hypot(m.xy[0] - pose[0], m.xy[1] - pose[1]) > 40.0:
                continue
            if any(np.hypot(m.xy[0] - c.xy[0], m.xy[1] - c.xy[1]) < 2.0 for c in cands) or not unused(m):
                continue
            if tr is not None and len(tr) > 1 and np.min(np.hypot(tr[:, 0] - m.xy[0], tr[:, 1] - m.xy[1])) < 3.0:
                cands.append(pl.DecisionPoint(index=-1, xy=m.xy, alt_path_xy=m.alt_path_xy, alt_cost=m.alt_cost,
                                              alt_std=m.alt_std, ahead_cost=m.ahead_cost, ahead_std=m.ahead_std))
        return cands

    def decide(self, t, pose, traversed_xy, reason):
        idx = self.tracker.idx
        dps = self._candidate_dps(pose, idx, traversed_xy)
        d = mon.meta_decide(self.belief, self.plan, idx, pose, traversed_xy, dps, self.goal, t,
                            lam=self.lam, allow_revert=self.allow_revert and self.plan.kind == "forward",
                            hysteresis=self.cfg.get("switch_margin_fraction", 0.05),
                            switch_margin_s=self.cfg.get("switch_margin_s", 3.0),
                            return_margin_s=self.cfg.get("return_margin_s", 4.0),
                            return_margin_fraction=self.cfg.get("return_margin_fraction", 0.08),
                            turn_cost_s=self.cfg.get("turn_cost_s", 6.0),
                            feasibility_mode=self.cfg.get("feasibility_mode", "legacy"),
                            max_candidate_stuck=self.cfg.get("max_candidate_stuck", 1.0),
                            capture_paths=getattr(self, "diagnostics", False))
        self.last_decision = d
        self.hold = d.action == "hold"
        self.events.append((t, f"decide:{reason}:{d.action}"))
        al.event("decide","supervisor",reason=reason,chosen=d.action,
                 J_cont=d.J_cont,J_rev=d.J_revise,J_ret=d.J_revert,detail=d.detail)
        if d.action == "revert":
            self.n_reverts += 1
            # each fork is tried once: mark the decision point used
            self.used_dps.append(d.plan.path_xy[getattr(d.plan, "alt_start_index", 0) or 0])
            self._commit(d.plan, t, "revert")
        elif d.action == "revise":
            self._commit(d.plan, t, "revise")
        else:
            self.monitor.reset_alarms()
        self.cooldown = self.cfg.get("cooldown_s", 2.0)
        self.t_last_decision = t
        self.t_last_replan = t
        return d.action

    @timed("supervisor.policy_step")
    def step(self, t, pose, proprio, map_updated, traversed_xy):
        """Normal OMR checks, then the optional periodic hold reassessment.

        With cfg hold_reassessment, an active hold is re-decided once per
        decision interval, only when the monitor, blockage and recovery checks
        produced no action, a plan exists and no navigation failure is set.
        """
        response = self._policy_step(t, pose, proprio, map_updated, traversed_xy)
        if (self.cfg.get("hold_reassessment", False)
                and response is None
                and self.hold
                and self.plan is not None
                and not getattr(self, "navigation_failure", None)
                and t - self.t_last_decision >= self.cfg.get("decision_interval_s", 1.0)):
            action = self.decide(t, pose, traversed_xy, "hold_retry")
            self.hold_retry_events.append(dict(time=float(t), action=action))
            return action
        return response

    def _policy_step(self, t, pose, proprio, map_updated, traversed_xy):
        self.monitor.begin_tick()
        response=self.retry_controller_stop(t,pose)
        if response is not None:return response
        idx = self.tracker.idx
        self.cooldown = max(0.0, self.cooldown - self.control_dt)
        if self.plan is None and self.cfg.get("feasibility_mode", "legacy") == "checked":
            self.hold = True
            if self.can_replan(t):
                self.replan(pose, t, "retry_initial")
                self.t_last_replan = t
            if self.plan is None:
                return "hold"
            self.hold = False
        # once a revert plan has brought us back to the decision point, the alternative becomes a
        # normal forward plan with its own decision points and assumptions
        if self.plan.kind == "revert" and self.alt_start_index is not None and idx >= self.alt_start_index:
            # back at the decision point: commit a fresh forward plan from here under the revised
            # belief (normally the alternative computed at that point), with decision points
            fwd = pl.plan_path(self.belief, (pose[0], pose[1]), self.goal, lam=self.lam, t_now=t)
            if fwd is not None:
                self._commit(fwd, t, "alt_forward")
                idx = 0
        since = t - self.t_last_decision
        if (self.blocked(idx) or self.off_path(pose, idx)) and since >= self.cfg.get("decision_interval_s", 1.0):
            return self.decide(t, pose, traversed_xy, "blocked")
        alarms = self.monitor.update(self.belief, self.plan, idx, proprio, map_updated, t)
        if not self.cfg.get("monitor_actions_enabled",True):
            if alarms:al.event("alarm_gate","supervisor",accepted=False,reason="logging_control",channels=sorted(alarms))
            return None  # Raw detector data remain available for calibration.
        strong = any(self.monitor.last["z_" + a] > self.cfg.get("strong_z", 3.0) for a in alarms)
        new_type = bool(alarms - self.last_alarms) if alarms else False
        if alarms:
            self.last_alarms = set(alarms)
        accepted = bool(alarms and since >= self.cfg.get("decision_interval_s", 1.0) and (self.cooldown <= 0.0 or strong or new_type))
        if alarms:
            al.event("alarm_gate","supervisor",accepted=accepted,channels=sorted(alarms),
                     reason="accepted" if accepted else "spacing_or_cooldown")
        if accepted:
            self.n_alarms += 1
            if (proprio["slip_ema"] > self.cfg.get("slip_label_threshold", 0.25) and self.plan.kind == "forward"
                    and self.cfg.get("patch_update", "monitor") != "none" and self.cfg.get("alarm_propagation", True)):
                # the wheels say soft: revise the belief at the scale of the assumption
                mon.inject_configured_evidence(self.belief, self.plan, idx, proprio["slip_ema"], pose[2], self.cfg)
            if "att" in alarms:
                tilt = np.degrees(max(abs(proprio["roll"]), abs(proprio["pitch"])))
                self.belief.inject_slope_floor(self.plan.path_xy[idx:], float(tilt))
            return self.decide(t, pose, traversed_xy, "+".join(sorted(alarms)))
        return None


class OMRNoRevert(OMR):
    name = "omr_norevert"

    def __init__(self, belief, goal_xy, cfg=None):
        cfg = dict(cfg or {}); cfg["allow_revert"] = False
        super().__init__(belief, goal_xy, cfg)


class ThresholdRevert(OMR):
    """Ablation: fixed-threshold trigger (no sequential test, no corridor evidence) but with the
    same continue / revise / revert meta-decision."""
    name = "thr_revert"

    def __init__(self, belief, goal_xy, cfg=None):
        super().__init__(belief, goal_xy, cfg)
        self.tau = self.cfg.get("tau", 0.25)

    @timed("supervisor.policy_step")
    def step(self, t, pose, proprio, map_updated, traversed_xy):
        self.monitor.begin_tick()
        response=self.retry_controller_stop(t,pose)
        if response is not None:return response
        idx = self.tracker.idx
        self.cooldown = max(0.0, self.cooldown - self.control_dt)
        if self.plan is None and self.cfg.get("feasibility_mode", "legacy") == "checked":
            self.hold = True
            if self.can_replan(t):
                self.replan(pose, t, "retry_initial")
                self.t_last_replan = t
            if self.plan is None:
                return "hold"
            self.hold = False
        if self.plan.kind == "revert" and self.alt_start_index is not None and idx >= self.alt_start_index:
            fwd = pl.plan_path(self.belief, (pose[0], pose[1]), self.goal, lam=self.lam, t_now=t)
            if fwd is not None:
                self._commit(fwd, t, "alt_forward"); idx = 0
        since = t - self.t_last_decision
        if (self.blocked(idx) or self.off_path(pose, idx)) and since >= self.cfg.get("decision_interval_s", 1.0):
            return self.decide(t, pose, traversed_xy, "blocked")
        if map_updated and since >= self.cfg.get("decision_interval_s", 1.0):
            m, s, ps, _ = pl.evaluate_path(self.belief, self.plan.path_xy[idx:], skip_block_m=1.6)
            then = mon.committed_remaining_cost(self.monitor.assump, idx)
            if then > 1.0 and m > (1.0 + self.tau) * then:
                self.n_alarms += 1
                return self.decide(t, pose, traversed_xy, "threshold")
        return None


class Oracle(Reactive):
    """Terrain-information control (not a baseline): the belief is pre-filled with the true terrain
    before planning, so the first plan already avoids the hidden hazards. Shows what a perfect
    perception would achieve with the same planner and tracker."""
    name = "oracle"

    def prefill(self, terrain):
        b = self.belief
        X, Y = terrain.world_grid()
        pts = np.stack([X.ravel(), Y.ravel(), terrain.H.ravel()], 1)
        b.update_lidar(pts, np.array([terrain.start[0], terrain.start[1], 1.0]))
        soft = terrain.soft > 0.4
        b.a_soft[soft] += 50.0
        b.a_firm[~soft] += 50.0
        # the softness level: true core value
        core = float(terrain.soft.max()) if soft.any() else 0.5
        b.L_post[:] = 1e-6; b.L_post[np.argmin(np.abs(b.L_grid - core))] = 1.0; b.L_post /= b.L_post.sum()
        b._dirty = True


class OMRTruth(OMR):
    """Development diagnostic: same OMR policy with truth-prefilled initial belief."""
    name = "omr_truth"
    prefill = Oracle.prefill


REGISTRY = {c.name: c for c in [Periodic, FixedThreshold, Reactive, OMR, OMRNoRevert, ThresholdRevert, Oracle, OMRTruth]}


def make(name, belief, goal_xy, cfg=None):
    return REGISTRY[name](belief, goal_xy, cfg)
