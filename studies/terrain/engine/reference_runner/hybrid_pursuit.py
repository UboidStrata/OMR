"""Hybrid OMR local tracker: original Pure Pursuit normally; collision-checked
short-horizon arc rescue ONLY for native obstacle/avoidance chord blockage.

A bounded, progress-checked rescue cannot silently turn into a lengthy local
search. When it fails, the controller restores the native stop reason so the
existing OMR strategy's checked-mode controller-stop retry/replan flow runs.

All hard native safety reasons, deliberate reverse segments and all native
motion-admission checks remain authoritative. Experimental simulation code.
"""
from __future__ import annotations
from collections import Counter
import math
import numpy as np
from improved_pursuit import install as install_arc

CONTROLLER_ID = 'hybrid_native_arc_watchdog_v1'
# Native runner uses control steps ~0.1 s. These are evaluations, not seconds.
MAX_NO_PROGRESS_STEPS = 32   # ~3.2 s to rotate/advance on a blocked chord
MAX_RESCUE_STEPS_PER_PLAN = 65  # cap local-rescue effort before native replan
MIN_PATH_ADVANCE_M = 0.45


def _route_position(path, xy):
    """Arc length of nearest projection onto each path segment (metres)."""
    p = np.asarray(path, dtype=float)
    q = np.asarray(xy[:2], dtype=float)
    if len(p) < 2:
        return 0.0
    seg = p[1:] - p[:-1]
    seg_sq = np.einsum('ij,ij->i', seg, seg)
    t = np.clip(np.einsum('ij,ij->i', q-p[:-1], seg) /
                np.maximum(seg_sq, 1.e-12), 0., 1.)
    closest = p[:-1] + t[:,None]*seg
    j = int(np.argmin(np.einsum('ij,ij->i', closest-q, closest-q)))
    lengths = np.sqrt(seg_sq)
    return float(np.sum(lengths[:j])+t[j]*lengths[j])


def install():
    from omr import planner as pl
    if getattr(pl.PurePursuit, 'controller_id', None) == CONTROLLER_ID:
        return pl.PurePursuit
    # Before arc-install the codebase's own original class is still installed.
    Native = pl.PurePursuit
    Arc = install_arc()    # existing guarded arc fallback, shares Native base class

    class HybridPursuit(Arc):
        controller_id = CONTROLLER_ID
        # Run each episode in an isolated process. Reports all created trackers.
        _counters = Counter()

        def reset(self):
            super().reset()
            self._hybrid_active = False
            self._hybrid_best_route_s = 0.
            self._hybrid_baseline_route_s = 0.
            self._hybrid_no_progress_steps = 0
            self._hybrid_rescue_steps = 0
            self._hybrid_latched_stop = False
            self._hybrid_initial_reason = None
            self._hybrid_call_count = 0

        def step(self, pose, path_xy, belief=None, speed_scale=1., reverse_ok=False):
            self._hybrid_call_count = getattr(self, '_hybrid_call_count', 0) + 1
            # Original is authoritative in normal conditions, strategic reverse,
            # missing belief/path, hazardous horizons, and rotation checks.
            v,w,idx = Native.step(self, pose, path_xy, belief,
                                  speed_scale=speed_scale, reverse_ok=reverse_ok)
            reason = getattr(self, 'last_stop_reason', None)
            HybridPursuit._counters['native_steps'] += 1
            if reverse_ok or belief is None or path_xy is None or len(path_xy)<2:
                return v,w,idx
            # Do not intervene for ordinary navigable commands or hard stops.
            blocked = (abs(v)<1e-9 and abs(w)<1e-9 and
                       reason in ('obstacle_chord','avoidance_chord'))
            if not blocked:
                if self._hybrid_active:
                    # Native control recovered, without another arc computation.
                    HybridPursuit._counters['native_resumed_steps'] += 1
                return v,w,idx
            if self._hybrid_latched_stop:
                HybridPursuit._counters['fallback_to_supervisor_steps'] += 1
                return v,w,idx

            now_s = _route_position(path_xy, pose)
            if not self._hybrid_active:
                self._hybrid_active = True
                self._hybrid_best_route_s = now_s
                self._hybrid_baseline_route_s = now_s
                self._hybrid_no_progress_steps = 0
                self._hybrid_rescue_steps = 0
                self._hybrid_initial_reason = reason
                HybridPursuit._counters['rescue_windows_started'] += 1
            if now_s > self._hybrid_best_route_s:
                self._hybrid_best_route_s = now_s
            # A minimum path-wise advance, not a sideways oscillation, counts
            # as useful progress. Must be observed at next control step.
            if self._hybrid_best_route_s-self._hybrid_baseline_route_s >= MIN_PATH_ADVANCE_M:
                self._hybrid_baseline_route_s = self._hybrid_best_route_s
                self._hybrid_no_progress_steps = 0
                HybridPursuit._counters['progress_checkpoints'] += 1
            else:
                self._hybrid_no_progress_steps += 1
            self._hybrid_rescue_steps += 1
            if (self._hybrid_no_progress_steps >= MAX_NO_PROGRESS_STEPS or
                    self._hybrid_rescue_steps >= MAX_RESCUE_STEPS_PER_PLAN):
                # Do NOT invent a new action. Stop with the original reason;
                # native checked supervisor retries/replans on this veto.
                self._hybrid_latched_stop=True
                self.last_stop_reason=reason
                HybridPursuit._counters['watchdog_vetoes'] += 1
                return v,w,idx

            # Fallback uses the earlier improved arc algorithm, which checks
            # sampled footprints and checked stacks' original geometry validator.
            cv,cw,ci=Arc.step(self, pose, path_xy, belief,
                              speed_scale=speed_scale, reverse_ok=False)
            HybridPursuit._counters['rescue_attempts'] += 1
            if not np.isfinite(cv) or not np.isfinite(cw):
                self.last_stop_reason=reason
                self._hybrid_latched_stop=True
                HybridPursuit._counters['invalid_arc_vetoes'] += 1
                return 0.,0.,idx
            if abs(cv)<1e-9 and abs(cw)<1e-9:
                self.last_stop_reason=reason
                self._hybrid_latched_stop=True
                HybridPursuit._counters['no_arc_vetoes'] += 1
                return 0.,0.,idx
            self.last_stop_reason=None
            HybridPursuit._counters['rescue_commands'] += 1
            return cv,cw,ci

        @classmethod
        def report(cls):
            return dict(cls._counters)

    HybridPursuit.__name__='HybridPursuit'
    pl.PurePursuit=HybridPursuit
    return HybridPursuit
