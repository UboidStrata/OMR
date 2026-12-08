"""Shared bounded execution: hard raw body, soft padding, no evaluator access.

Kinematic square/rectangle checks do not certify physical dynamics. A known-map
body violation is a software invariant breach; new belief conflicts get only
stationary normal re-observation before an explicit terminal outcome.
"""
from __future__ import annotations
import math
import numpy as np
from .control import FootprintValidator


class ExecutionGuard:
    def __init__(self,belief,cfg):
        self.belief,self.cfg=belief,cfg
        self.previous_raw=None
        self.conflict_since=self.hold_since=None
        self.last_replan=-math.inf
        self.progress_pose=None
        self.progress_time=0.
        self.escapes=0
        self.escape=None
        self.escape_until=0.
        self.failure=self.reason=None
        self.maximum_hold_s=0.

    def validators(self):
        bare=FootprintValidator(self.belief,dict(self.cfg,footprint_margin_m=0.),include_exclusion=False)
        padded=FootprintValidator(self.belief,self.cfg,include_exclusion=False)
        return bare,padded

    def _current_cells(self,validator,pose):
        iy,ix,outside,inside=validator._indices(np.asarray(pose,float)[None,None,:])
        return iy[inside],ix[inside],bool((outside&inside).any())

    def _safe(self,validator,pose,v,w):
        states=validator.rollout(pose,np.tile([v,w],(8,1)),.1)
        return bool(validator.valid(states,observed_rotation=abs(v)<1e-9 and abs(w)>1e-9)[0])

    def _escape(self,now,pose,validator):
        if self.escape is not None:
            if now<self.escape_until and self._safe(validator,pose,*self.escape):return self.escape
            self.escape=None
        if self.escapes>=3:return None
        initial=validator.clearance(pose)
        if not np.isfinite(initial):return None
        candidates=[]
        for v,w in [(-.25,0.),(.25,0.),(0.,.45),(0.,-.45),(-.2,.35),(-.2,-.35)]:
            states=validator.rollout(pose,np.tile([v,w],(20,1)),.1)
            if not validator.valid(states,observed_rotation=abs(v)<1e-9)[0]:continue
            clearance=validator.clearance(states[0,-1])
            if clearance>initial+.01:candidates.append((clearance,v,w))
        if not candidates:return None
        _,v,w=max(candidates)
        self.escape=(v,w);self.escape_until=now+2.;self.escapes+=1
        self.belief.note("validated_escape_primitives")
        return self.escape

    def filter(self,now,pose,command,strategy,recovery):
        b=self.belief;bare,padded=self.validators();pose=np.asarray(pose,float);v,w=map(float,command)
        b.execution_pose=tuple(pose)
        if self.failure:return 0.,0.
        iy,ix,outside=self._current_cells(bare,pose)
        colliding=bare.blocked[iy,ix]
        if outside or colliding.any():
            self.escape=None
            if self.conflict_since is None:
                known=outside or (self.previous_raw is not None and bool(self.previous_raw[iy[colliding],ix[colliding]].any()))
                if known:
                    b.note("raw_body_invariant_breaches");self.failure="execution_body_invariant"
                    self.reason="known_geometry_body_conflict";return 0.,0.
                self.conflict_since=now;b.note("new_belief_body_conflicts")
            self.reason="body_conflict_reobserve"
            if now-self.conflict_since+1e-9>=self.cfg.get("body_conflict_observe_s",2.):
                self.failure="halted_belief_body_conflict"
            return 0.,0.
        self.previous_raw=bare.blocked.copy()
        if self.conflict_since is not None:
            b.note("body_conflicts_cleared_by_observation");self.conflict_since=None
        if self.progress_pose is None:
            self.progress_pose=pose[:2].copy();self.progress_time=now
        if np.linalg.norm(pose[:2]-self.progress_pose)>=.35:
            self.progress_pose=pose[:2].copy();self.progress_time=now;self.escapes=0;self.escape=None
        limit=self.cfg.get("execution_hold_limit_s",15.)
        safe=self._safe(bare,pose,v,w)
        # A valid stationary turn may take several seconds. Translational lack
        # of progress remains bounded even if an actuator keeps accepting turns.
        stalled=now-self.progress_time>=limit
        if safe and abs(v)+abs(w)>1e-9 and not stalled and self.escape is None:
            if not self._safe(padded,pose,v,w):
                scale=min(1.,.4/max(abs(v),1e-9),.6/max(abs(w),1e-9))
                v*=scale;w*=scale;b.note("margin_limited_commands")
                safe=self._safe(bare,pose,v,w)
            if safe:
                self.hold_since=None;self.reason=None;return v,w
        if self.hold_since is None:self.hold_since=self.progress_time if stalled else now
        elapsed=now-self.hold_since;self.maximum_hold_s=max(self.maximum_hold_s,elapsed)
        self.reason="bounded_hold"
        if elapsed+1e-9>=limit:
            self.failure="halted_no_validated_progress";return 0.,0.
        if recovery.state in ("retreating","replan"):
            return (v,w) if safe else (0.,0.)
        if self.escape is not None:
            chosen=self._escape(now,pose,bare)
            if chosen is not None:self.reason="validated_escape";return chosen
        if elapsed>=1. and now-self.last_replan>=1.:
            self.last_replan=now;b.note("executive_replans")
            if strategy.replan(tuple(pose),now,"executive_replan"):
                # Apply through the usual policy and final validation next tick.
                self.reason="executive_replanned";return 0.,0.
        if elapsed>=2.:
            chosen=self._escape(now,pose,bare)
            if chosen is not None:self.reason="validated_escape";return chosen
        return 0.,0.

    def snapshot(self):
        return dict(reason=self.reason,failure=self.failure,maximum_hold_s=self.maximum_hold_s,
                    escapes=self.escapes,body_conflict_active=self.conflict_since is not None)
