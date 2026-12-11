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

from .configuration import enabled as switch_enabled

from copy import deepcopy
import numpy as np
from .instrumentation import timed

from . import planner as pl
from . import monitor as mon
from . import telemetry, actionlog as al


class Strategy:
    name = "base"

    def __init__(self, belief, goal_xy, cfg=None):
        self.belief, self.goal = belief, goal_xy
        self.cfg = deepcopy(cfg or {})
        self.lam_plan = self.cfg.get("lam_plan", 0.7)   # risk weight used when planning (same for all)
        self.t_last_replan = -1e9                       # replans are at least 1 s apart, for every policy
        self.plan = None
        self._execution_pose = None
        self.controller_retry_origin = None
        self.last_commit_rejection = None
        from .control import make_tracker
        self.tracker = make_tracker(belief,self.cfg)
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
        if self.cfg.get("shared_admissibility",False):
            from .feasibility import admissible
            if self._execution_pose is None:
                self.last_commit_rejection="missing_pose"
                return False
            if self.cfg.get("route_contract")=="layered" and plan.kind=="revert":
                from types import SimpleNamespace
                from .feasibility import Screen
                end=getattr(plan,"return_end_index",None)
                anchor=getattr(plan,"return_anchor_xy",None)
                alternative=getattr(plan,"return_alternative",None)
                if end is None or anchor is None or alternative is None or not 0<=end<len(plan.path_xy):
                    screen=Screen(False,"missing_return_metadata")
                else:
                    screen=admissible(self.belief,SimpleNamespace(path_xy=plan.path_xy[:end+1]),
                                      self._execution_pose,allow_start_exit=True)
                    if screen.ok:
                        screen=admissible(self.belief,alternative,anchor,self.goal,allow_start_exit=False)
            else:
                screen=admissible(self.belief,plan,self._execution_pose,
                                  self.goal if plan.kind!="revert" else None,allow_start_exit=True)
            if not screen.ok:
                self.last_commit_rejection=screen.reason
                al.event("commit_rejected","supervisor",reason=screen.reason,layer=screen.layer,
                         cell=screen.cell,proposed_reason=reason)
                return False
        self.last_commit_rejection=None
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
        self._execution_pose = pose
        self.belief.execution_pose=tuple(pose)
        lam = self.lam_plan if lam is None else lam
        avoid = None
        corridor=self.cfg.get("controller_corridor_avoidance","inherit")
        use_corridor=(self.cfg.get("tracker","legacy")!="legacy" or self.cfg.get("controller_retry_progress_m",0.)>0) if corridor=="inherit" else corridor=="on"
        if reason=="controller_stop_replan" and use_corridor and self.plan is not None:
            # A reversible search penalty, not a new hard map obstacle.
            i=self.tracker.idx
            avoid=pl.corridor_mask(self.belief,self.plan.path_xy[i+1:i+7],radius=.75)
        plan = pl.plan_path(self.belief, (pose[0], pose[1]), self.goal, lam=lam, t_now=t,avoid_mask=avoid,allow_start_exit=True)
        ok = self._commit(plan, t, reason)
        if ok:
            self.t_last_replan = t
        elif self.cfg.get("shared_admissibility",False):
            from .feasibility import admissible
            self.hold=not admissible(self.belief,self.plan,pose,self.goal,allow_start_exit=True).ok
        return ok

    def can_replan(self, t):
        return t - self.t_last_replan >= self.cfg.get("decision_interval_s", 1.0)

    def retry_controller_stop(self,t,pose):
        """A tracker veto invalidates execution even if grid-route costs look fine.

        Shared checked-mode repair, not a new slip inference or blind reverse.
        Retry at the existing decision interval; never wait forever on zero
        command when the physical stuck detector cannot apply.
        """
        self._execution_pose=pose
        if getattr(self, "external_departure_supervisor", False):
            return None
        required=self.cfg.get("controller_retry_progress_m",0.)
        if (required>0 and self.controller_retry_origin is not None
                and np.linalg.norm(np.asarray(pose[:2])-self.controller_retry_origin)>=required):
            self.controller_retry_count=0
            self.controller_retry_origin=np.array(pose[:2],float,copy=True) if self.controller_stop_reason else None
        if self.cfg.get("feasibility_mode","legacy")!="checked" or self.controller_stop_reason is None:
            return None
        if self.controller_retry_origin is None:
            self.controller_retry_origin=np.array(pose[:2],float,copy=True)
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
        if self.controller_retry_count>=3 and self.cfg.get("bounded_execution",False):
            self.hold=True
            return "controller_bounded_hold"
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

    def retarget(self, pose, t, goal, *, plan=None):
        """Release goal-specific state and commit normally against the current belief."""
        self.goal = np.asarray(goal, dtype=float)
        self.plan = self.last_decision = self.committed_remaining = None
        self.controller_stop_reason = self.controller_stop_started = None
        self.controller_retry_origin = None
        self.controller_retry_count = 0
        self.controller_retry_at = 0.
        self.hold = True
        if hasattr(self, "dp_memory"):
            # Alternatives and their costs refer to the outgoing goal.
            self.dp_memory.clear()
            self.used_dps.clear()
            self.used_dp_ids.clear()
            self.alt_start_index = None
            self.last_alarms.clear()
            self.cooldown = 0.
        self.tracker.reset()
        if plan is not None:
            self._execution_pose = pose
            self.belief.execution_pose = tuple(pose)
            self.t_last_replan = t
            return self._commit(plan, t, "mission_staging_target")
        return self.replan(pose, t, "mission_target")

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
        if self.cfg.get("shared_admissibility",False):
            if not len(path):return True
            from types import SimpleNamespace
            from .feasibility import admissible
            pose=self._execution_pose if self._execution_pose is not None else path[0]
            return not admissible(self.belief,SimpleNamespace(path_xy=path),pose,allow_start_exit=True).ok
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

    def acknowledge_command(self, v, w, pose=None):
        """Clear a veto only after a nonzero final command was accepted."""
        if abs(v)+abs(w)>1e-10:
            self.controller_stop_reason=None
            self.controller_stop_started=None
            required=self.cfg.get("controller_retry_progress_m",0.)
            progressed=(pose is not None and self.controller_retry_origin is not None
                        and np.linalg.norm(np.asarray(pose[:2])-self.controller_retry_origin)>=required)
            if required==0. or progressed:
                self.controller_retry_count=0
                self.controller_retry_origin=None
            self.controller_retry_at=0.0

    def return_arrived(self, pose):
        anchor=getattr(self.plan,"return_anchor_xy",None)
        if anchor is not None:
            return bool(np.linalg.norm(np.asarray(pose[:2])-anchor)<=.45)
        end=getattr(self.plan,"alt_start_index",None)
        return end is not None and self.tracker.idx>=end

    def resume_return(self, t, pose):
        """Reach the recorded anchor before revalidating an onward departure."""
        if self.plan is None or self.plan.kind!="revert" or not self.return_arrived(pose):
            return None
        self.hold=True
        if not self.can_replan(t):return "return_departure_hold"
        self._execution_pose=pose
        forward=None
        if self.cfg.get("retain_return_alternative",False):
            from .feasibility import admissible
            selected=getattr(self.plan,"return_alternative",None)
            if self.cfg.get("shared_admissibility",False):
                screen=admissible(self.belief,selected,pose,self.goal,allow_start_exit=True)
                valid=screen.ok
                rejection=screen.reason
            else:
                valid=selected is not None and not pl.path_blocked(self.belief,selected.path_xy,skip_block_m=1.6)
                rejection="legacy_path_blocked"
            if valid:
                forward=selected
            else:
                al.event("return_alternative_rejected","supervisor",reason=rejection)
                forward=pl.plan_path(self.belief,pose[:2],self.goal,lam=self.lam_plan,t_now=t,
                                    avoid_mask=getattr(self.plan,"return_avoid_mask",None),allow_start_exit=True)
        else:
            forward=pl.plan_path(self.belief,pose[:2],self.goal,lam=self.lam_plan,t_now=t,allow_start_exit=True)
        self.t_last_replan=t
        if forward is None:return "return_departure_hold"
        if not self._commit(forward,t,"alt_forward"):return "return_departure_hold"
        return "alt_forward"

    def command(self, pose):
        self._execution_pose=pose
        if self.cfg.get("feasibility_mode", "legacy") == "checked" and (self.plan is None or self.hold):
            if self.cfg.get("tracker","legacy")!="legacy" and self.hold:
                v,w=self.tracker.sensing_turn(pose)
                return v,w,self.tracker.idx
            return 0.0, 0.0, self.tracker.idx
        rev = self.plan.kind == "revert" and not self.return_arrived(pose)
        path=self.plan.path_xy
        if rev and hasattr(self.plan,"return_end_index"):
            path=path[:self.plan.return_end_index+1]
        v, w, idx = self.tracker.step(pose, path, self.belief, reverse_ok=rev)
        if self.cfg.get("feasibility_mode","legacy")=="checked":
            reason=getattr(self.tracker,"last_stop_reason",None)
            if v==0.0 and w==0.0 and reason is not None:
                self.controller_stop_reason=reason
            # A proposal does not acknowledge execution. The runner confirms
            # only the final command after all executive validation.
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
                                             validity_gate=c.get("monitor_validity_gate",False),
                                             corrected_writes=switch_enabled(c,"monitor_corrected_writes"),
                                             max_yaw=c.get("contact_max_yaw_rate",.35),max_tilt_deg=c.get("contact_max_tilt_deg",12.),
                                             slip_sigma=c.get("slip_sigma", 0.15), att_sigma_deg=c.get("att_sigma_deg", 6.0))
        self.cooldown = 0.0
        self.alt_start_index = None
        self.last_alarms = set()
        self.t_last_decision = -1e9
        self.dp_memory = []
        self.used_dps = []
        self.used_dp_ids = set()
        self.hold_retry_events = []
        self._alarm_write_keys = set()

    def _commit(self, plan, t, reason):
        ok = super()._commit(plan, t, reason)
        if ok:
            self._alarm_write_keys.clear()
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
            identity=tuple(round(float(v),6) for v in dp.xy)
            return identity not in self.used_dp_ids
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

    def after_contradiction(self,event,t,pose):
        if not self.cfg.get("omr_contradiction_handoff",False) or event is None:return None
        self.belief.note("contradiction_handoffs")
        if self.cfg.get("omr_local_revision_cost",False):
            self.belief.local_traction_observation(event["pose"],event["proprio"],event["time_s"])
        if self.plan is None:return self.replan(pose,t,"mobility_contact")
        self.tracker.idx=int(np.argmin(np.linalg.norm(self.plan.path_xy-np.asarray(pose[:2]),axis=1)))
        history=np.asarray([h["xy"] for h in self.mobility_recovery.history])
        self.decide(t,pose,history,"mobility_contact")
        return self.plan is not None and not self.hold

    def decide(self, t, pose, traversed_xy, reason):
        self._execution_pose = pose
        self.belief.execution_pose=tuple(pose)
        self.belief.note("selector_decisions")
        if self.cfg.get("omr_local_revision_cost",False) and any(k in reason for k in ("slip","reserve")):
            self.belief.local_traction_observation(pose,getattr(self,"_latest_proprio",{}),t)
        idx = self.tracker.idx
        dps = self._candidate_dps(pose, idx, traversed_xy)
        forecast = getattr(self, "mobility_forecast", None)
        d = mon.meta_decide(self.belief, self.plan, idx, pose, traversed_xy, dps, self.goal, t,
                            lam=self.lam, allow_revert=self.allow_revert and self.plan.kind == "forward",
                            hysteresis=self.cfg.get("switch_margin_fraction", 0.05),
                            switch_margin_s=self.cfg.get("switch_margin_s", 3.0),
                            return_margin_s=self.cfg.get("return_margin_s", 4.0),
                            return_margin_fraction=self.cfg.get("return_margin_fraction", 0.08),
                            turn_cost_s=self.cfg.get("turn_cost_s", 6.0),
                            feasibility_mode=self.cfg.get("feasibility_mode", "legacy"),
                            max_candidate_stuck=self.cfg.get("max_candidate_stuck", 1.0),
                            capture_paths=getattr(self, "diagnostics", False),
                            local_motion_penalty=(forecast.local_penalty if forecast is not None else None))
        self.last_decision = d
        if not np.isfinite(d.J_revert):
            self.belief.note("revert_nonfinite_decisions")
            if not self.allow_revert:self.belief.note("revert_disabled")
            elif not dps:self.belief.note("revert_no_candidate_anchor")
        for item in d.detail.get("candidates",[]):
            if item.get("rejection"):
                self.belief.note(item["action"]+"_rejected_"+item["rejection"])
        self.belief.note("decision_"+d.action)
        if np.isfinite(d.J_revert) and np.isfinite(d.J_revise):
            gap=float(d.J_revert-d.J_revise)
            self.belief.mechanism_counts["minimum_revert_revise_gap_s"]=min(gap,self.belief.mechanism_counts.get("minimum_revert_revise_gap_s",float("inf")))
        self.hold = d.action == "hold"
        self.events.append((t, f"decide:{reason}:{d.action}"))
        al.event("decide","supervisor",reason=reason,chosen=d.action,
                 J_cont=d.J_cont,J_rev=d.J_revise,J_ret=d.J_revert,detail=d.detail)
        if d.action == "revert":
            # each fork is tried once: mark the decision point used
            if not self._commit(d.plan,t,"revert"):
                self.hold=True
                self.t_last_decision=self.t_last_replan=t
                d.detail.update(commit_accepted=False,applied_action="hold")
                return "hold"
            self.n_reverts+=1
            self.used_dps.append(np.asarray(d.plan.return_anchor_xy,float))
            self.used_dp_ids.add(d.plan.return_anchor_id)
        elif d.action == "revise":
            if not self._commit(d.plan,t,"revise"):
                self.hold=True
                self.t_last_decision=self.t_last_replan=t
                d.detail.update(commit_accepted=False,applied_action="hold")
                return "hold"
        else:
            self.monitor.reset_alarms()
        d.detail.update(commit_accepted=d.action in ("revise","revert"),applied_action=d.action)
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
        forecast = getattr(self, "mobility_forecast", None)
        if (forecast is not None and forecast.deteriorating and response is None
                and not self.hold and not self.navigation_failure
                and self.plan is not None and self.plan.kind == "forward"
                and self.can_replan(t) and self.cooldown <= 0
                and t - self.t_last_decision >= self.cfg.get("decision_interval_s", 1.0)):
            return self.decide(t, pose, traversed_xy, "mobility_forecast")
        return response

    def _policy_step(self, t, pose, proprio, map_updated, traversed_xy):
        self._latest_proprio=dict(proprio)
        if self.cfg.get("omr_reserve_monitor",False) and hasattr(self,"mobility_recovery"):
            reserve=self.mobility_recovery.reserve(pose)
            key=reserve["firm_time_s"]
            if reserve["depleted"] and key!=getattr(self,"_reserve_notified",None):
                self._reserve_notified=key;self.belief.note("reserve_assumption_events")
                if self.plan is not None:
                    return self.decide(t,pose,traversed_xy,"reserve_depletion")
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
        transition=self.resume_return(t,pose)
        if transition is not None:return transition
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
            hygiene=self.cfg.get("alarm_write_hygiene",False)
            from .contracts import qualified_slip
            valid=qualified_slip(proprio,self.cfg.get("contact_max_yaw_rate",.35),self.cfg.get("contact_max_tilt_deg",12.))
            slip_evidence=proprio["slip_ema"]
            if self.monitor.corrected_writes and self.cfg.get("monitor_validity_gate",False):
                slip_evidence=self.monitor.qualified_slip_ema
                if slip_evidence is None:slip_evidence=proprio["slip"]
            wrote=False
            before=(mon.snapshot(self.belief,self.plan,t) if hygiene and self.monitor.corrected_writes else None)
            cell=self.belief.xy_to_ij(*pose[:2])
            if (slip_evidence > self.cfg.get("slip_label_threshold", .25) and self.plan.kind == "forward"
                    and self.cfg.get("patch_update", "monitor") != "none" and self.cfg.get("alarm_propagation", True)
                    and (not hygiene or valid) and (not hygiene or ("traction",cell) not in self._alarm_write_keys)):
                mon.inject_configured_evidence(self.belief,self.plan,idx,slip_evidence,pose[2],self.cfg)
                self._alarm_write_keys.add(("traction",cell));wrote=True
            if ("att" in alarms and (not hygiene or self.cfg.get("alarm_propagation",True))
                    and (not hygiene or ("attitude",cell) not in self._alarm_write_keys)):
                tilt=np.degrees(max(abs(proprio["roll"]),abs(proprio["pitch"])))
                # Existing implementation is already bounded to 3m, never the whole suffix.
                path=np.asarray([pose[:2]]) if hygiene else self.plan.path_xy[idx:]
                self.belief.inject_slope_floor(path,float(tilt))
                self._alarm_write_keys.add(("attitude",cell));wrote=True
            if hygiene and wrote:
                if before is not None:
                    self.monitor.record_own_write(before,mon.snapshot(self.belief,self.plan,t))
                else:self.monitor.rebase_map(self.belief,self.plan,t)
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
        transition = self.resume_return(t, pose)
        if transition is not None:
            return transition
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
        if getattr(b,"adaptive",None) is not None:
            from scipy.special import logsumexp,logit
            # Explicit oracle/initial-information control only. Normal mapping
            # never reads terrain softness or its hidden mask.
            values=-.5*((b.adaptive.grid-terrain.soft[...,None])/.08)**2
            b.adaptive.log_q[:]=values-logsumexp(values,axis=-1,keepdims=True)
            b.adaptive.log_odds[:]=logit(np.where(soft,.99,.01))
            b.adaptive.version+=1
            b.invalidate_reads()
        b._dirty = True


class OMRTruth(OMR):
    """Development diagnostic: same OMR policy with truth-prefilled initial belief."""
    name = "omr_truth"
    prefill = Oracle.prefill


REGISTRY = {c.name: c for c in [Periodic, FixedThreshold, Reactive, OMR, OMRNoRevert, ThresholdRevert, Oracle, OMRTruth]}


def make(name, belief, goal_xy, cfg=None):
    if name in ("slip_relative", "slip_absolute"):
        # These names promise the matched slip-only evidence contract, even
        # when an earlier experiment already registered their implementations.
        if (cfg or {}).get("patch_update") != "none" or (cfg or {}).get("alarm_propagation") is not False:
            raise ValueError("Slip-only policies require patch_update='none' and alarm_propagation=False; use configs/experiments/slip_only.json")
        if name not in REGISTRY:
            from .experimental import register
            register()
    return REGISTRY[name](belief, goal_xy, cfg)
