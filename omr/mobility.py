"""Optional measured-mobility supervisor with a bounded, checked backtrack.

No terrain truth is read. A warning combines sustained wheel slip and failure
to track the previous forward command. Retreat uses recently driven low-slip
history. The avoidance footprint is an explicit conservative spatial prior,
not a discovered patch boundary or a physical safety certificate.
"""
from __future__ import annotations

import math
from copy import deepcopy
import numpy as np
from .contracts import qualified_slip, traction_evidence
from .instrumentation import timed, span


def wrap(angle):
    return (angle + math.pi) % (2 * math.pi) - math.pi


class MobilityRecovery:
    def __init__(self, belief, cfg=None, *, escape_graded=False, preserve_return_reserve=False):
        self.belief = belief
        self.cfg = deepcopy(cfg or {})
        self.escape_graded = escape_graded
        self.preserve_return_reserve = preserve_return_reserve
        if escape_graded:
            # This supervisor uses a speed cap at caution and writes geometry-
            # independent failed-passage evidence only on a committed retreat.
            retreat_slip = min(.65,self.cfg.get("mobility_retreat_slip",.65))
            self.cfg.update(mobility_response="graded", mobility_retreat_slip=retreat_slip)
        self.enabled = self.cfg.get("mobility_guard", False)
        self.state = "driving"
        self.history = []
        self.events = []
        self.path = None
        self.index = 0
        self.anchor = None
        self.contact_event = None
        self.contact = None
        self.contacts = []
        self.reason = None
        self.last_time = None
        self.warning_elapsed = 0.0
        self.forward_elapsed = 0.0
        self.last_proprio = None
        self.started_at = None
        self.warnings = self.retreats_started = self.retreats_completed = 0
        self.retreats_at_leg_start = 0
        self.contacts_at_leg_start = 0
        self.forward_resumptions = 0
        self.diagnostic = {}
        self.alignment_started = None
        self.caution_active = False
        self.no_progress_elapsed = 0.
        from .progress_state import MotionWindow
        self.motion=MotionWindow()
        self.return_extension=0.
        self.arc_samples=[]
        self.traction_settled_s=0.
        self.return_target_index=None
        self.mission_horizon = math.inf
        self.reverse_firm_since = None
        self.next_checkpoint_check = 0.

    def value(self, key, default):
        return self.cfg.get(key, default)

    def begin_leg(self):
        """Refresh the effort budget when a continuous mission reaches a new leg."""
        self.retreats_at_leg_start = self.retreats_started
        self.contacts_at_leg_start = len(self.contacts)
        self.warning_elapsed = self.forward_elapsed = self.traction_settled_s = 0.
        self.caution_active = False
        self.no_progress_elapsed = 0.

    def snapshot(self):
        diagnostic=dict(self.diagnostic)
        if self.state!="retreating":diagnostic.pop("return_control",None)
        result = dict(enabled=self.enabled, state=self.state, reason=self.reason,
                    warning_elapsed_s=self.warning_elapsed,
                    forward_elapsed_s=self.forward_elapsed,
                    anchor=None if self.anchor is None else self.anchor.tolist(),
                    contact=self.contact, retreats_started=self.retreats_started,
                    retreats_completed=self.retreats_completed,
                    forward_resumptions=self.forward_resumptions,
                    avoidance_cells=int(self.belief.mobility_exclusion.sum()),
                    diagnostic=diagnostic, sampled_at_s=self.last_time,
                    return_extension_s=self.return_extension)
        if self.cfg.get("mobility_response")=="graded":
            result.update(caution_active=self.caution_active,no_progress_elapsed_s=self.no_progress_elapsed)
        return result

    def abort(self, now, reason):
        self.state, self.reason = "failed", reason
        self.events.append((float(now), "mobility_abort:" + reason))
        return 0.0, 0.0

    def remember(self, now, pose, proprio):
        while self.history and now-self.history[0]["t"]>40.0:
            self.history.pop(0)
        xy = np.array(pose[:2], dtype=float, copy=True)
        checked = (self.preserve_return_reserve or self.cfg.get("route_contract") == "layered"
                   or self.cfg.get("mobility_avoidance_mode") == "core_plus_soft")
        eligible = not checked or qualified_slip(proprio, self.value("contact_max_yaw_rate", .35),
                                                  self.value("contact_max_tilt_deg", 12.))
        firm=(float(proprio["slip_ema"]) <= self.value("mobility_firm_slip", .15)
              and float(proprio["v"]) >= .3 and eligible)
        if firm and self.cfg.get("mobility_avoidance_mode")=="core_plus_soft":
            b=self.belief;iy,ix=b.xy_to_ij(*xy)
            region=np.s_[max(0,iy-1):iy+2,max(0,ix-1):ix+2]
            if b.mobility_exclusion[region].any() or b.mobility_extent[region].any():
                b.mobility_exclusion[region]=False;b.mobility_extent[region]=0.;b.touch_mobility()
        if self.cfg.get("firm_history_consistent",False):
            firm=traction_evidence(proprio,self.cfg).firm
        if self.cfg.get("failed_attempt_memory",False):
            if firm:self.belief.revise_failed_passage(xy,now)
            else:self.belief._firm_dwell.clear()
        if self.history and np.linalg.norm(xy - self.history[-1]["xy"]) < .20:
            return
        sample = dict(t=float(now), xy=xy, yaw=float(pose[2]), firm=firm)
        if self.preserve_return_reserve:
            sample["soft"] = eligible and proprio["v"] >= .03 and proprio["v_wheel"] > .3 and (
                proprio["slip_ema"] >= self.value("mobility_slip_threshold", .3))
        self.history.append(sample)
        # Bound memory by a fixed physical horizon; retain a little extra for
        # the maximum requested return. This is a pose history, not map truth.

    def avoidance(self, pose, *, emergency=False):
        if self.cfg.get("mobility_avoidance_mode")=="hypothesis":
            p=self.last_proprio or {}
            if (float(p.get("slip_ema",0.))>=self.value("mobility_slip_threshold",.3)
                    and abs(p.get("yaw_rate",0.))<=self.value("contact_max_yaw_rate",.35)
                    and math.degrees(max(abs(p.get("roll",0.)),abs(p.get("pitch",0.))))<=self.value("contact_max_tilt_deg",12.)):
                # Align the hypothesis with measured travel when velocity is
                # reliable; body yaw alone can be wrong while skid steering.
                heading=pose[2]
                if float(p.get("v",0.))>.2:
                    heading+=math.atan2(float(p.get("v_lat",0.)),float(p["v"]))
                    self.belief.add_traction_hypothesis((pose[0],pose[1],heading),source="mobility",forward=6.,lateral=3.,
                        target="severe" if emergency and self.cfg.get("hypothesis_severity") else "soft")
                else:
                    # Near standstill the velocity direction is unreliable;
                    # use a smaller isotropic hypothesis, not a long yaw arrow.
                    self.belief.add_traction_hypothesis((pose[0],pose[1],0.),source="mobility",forward=3.,lateral=3.,rear=3.,
                        target="severe" if emergency and self.cfg.get("hypothesis_severity") else "soft")
            return
        b = self.belief
        half = (b.N - 1) * b.res / 2
        coords = np.arange(b.N) * b.res - half
        dx = coords[None, :] - pose[0]
        dy = coords[:, None] - pose[1]
        c, s = math.cos(pose[2]), math.sin(pose[2])
        forward, lateral = dx * c + dy * s, -dx * s + dy * c
        length = self.value("mobility_avoid_forward_m", 24.0)
        width = self.value("mobility_avoid_lateral_m", 14.0)
        mask = ((forward / length) ** 2 + (lateral / width) ** 2 <= 1.0)
        mask &= forward >= -self.value("mobility_avoid_rear_m", .5)
        core=None
        if self.cfg.get("mobility_avoidance_mode")=="core_plus_soft":
            p=self.last_proprio or {}
            if not qualified_slip(p,self.value("contact_max_yaw_rate",.35),self.value("contact_max_tilt_deg",12.)):
                return
            if float(p["slip_ema"])<self.value("mobility_slip_threshold",.3):return
            # The contact core is an explicit local assumption, not a measured
            # boundary. The large extent contributes only finite seconds/metre.
            core=(forward-.5)**2+lateral**2<=self.value("mobility_core_radius_m",1.5)**2
            b.mobility_extent=np.maximum(b.mobility_extent,
                mask.astype(float)*self.value("mobility_extent_penalty_s_m",60.))
        # An inferred footprint must not paint over recent measured low-slip
        # travel. This protects a narrow exit, without rewriting Beta evidence
        # or clearing any exclusion from an earlier warning.
        for sample in self.history:
            if sample["firm"] and (self.last_time is None or self.last_time-sample["t"] <= 40):
                iy, ix = b.xy_to_ij(*sample["xy"])
                mask[max(0,iy-1):iy+2,max(0,ix-1):ix+2] = False
                if core is not None:
                    region=np.s_[max(0,iy-1):iy+2,max(0,ix-1):ix+2]
                    core[region]=False
                    b.mobility_exclusion[region]=False
                    b.mobility_extent[region]=0.
        b.mobility_exclusion |= mask if core is None else core
        b.touch_mobility()

    @timed("mobility.anchor_search")
    def choose_backtrack(self, pose):
        points = [np.asarray(pose[:2], float)]
        distance = 0.0
        fallback = None
        scheduled = self.cfg.get("mobility_anchor_policy") == "time_reserve"
        ranked = []
        stats = dict(history_samples=len(self.history), firm_samples=sum(p["firm"] for p in self.history),
                     preferred_min_m=self.value("mobility_backoff_m",3.), max_distance_m=self.value("mobility_max_backtrack_m",8.),
                     candidates=[])
        self.diagnostic["anchor_search"] = stats
        active=None
        if self.cfg.get("route_contract")=="layered":
            from .feasibility import layers
            physical,planning,exclusion=layers(self.belief)
            active=physical|planning|exclusion
            if self.cfg.get("geometry_contract",False):
                active=(self.belief.p_geometry_slope()>=.5)|(self.belief.p_lethal_slope()>=.5)|planning|exclusion
                from .control import FootprintValidator
                anchor_validator=FootprintValidator(self.belief,self.validation_config(),include_exclusion=False)
        for sample in reversed(self.history):
            if self.last_time is not None and self.last_time-sample["t"]>40.0:
                break
            point = sample["xy"]
            d = float(np.linalg.norm(point - points[-1]))
            if d < .1:
                continue
            distance += d
            if distance > self.value("mobility_max_backtrack_m", 8.0):
                break
            points.append(point)
            iy, ix = self.belief.xy_to_ij(*point)
            excluded = bool(self.belief.mobility_exclusion[iy,ix])
            if active is not None:excluded=bool(active[iy,ix])
            if self.cfg.get("geometry_contract",False):
                excluded|=not bool(anchor_validator.valid([[*point,sample["yaw"]]])[0])
            if sample["firm"]:
                stats["candidates"].append(dict(distance_m=distance, age_s=None if self.last_time is None else self.last_time-sample["t"],
                    excluded=excluded, xy=point.tolist(), yaw=float(sample["yaw"])))
            if scheduled:
                minimum = self.value("mobility_anchor_fallback_m", 0.) or self.value("mobility_backoff_m", 3.)
                if sample["firm"] and not excluded and distance >= minimum:
                    path = np.asarray(points)
                    slack = self.return_slack(pose, path, self.last_time or 0.)
                    stats["candidates"][-1]["estimated_slack_s"] = slack
                    if slack is not None and slack >= 0:
                        preferred = distance >= self.value("mobility_backoff_m", 3.)
                        ranked.append(((preferred, slack), path, distance))
                continue
            if distance >= self.value("mobility_backoff_m",3.) and sample["firm"] and not excluded:
                stats["selected_distance_m"] = distance
                stats["selection"] = "preferred"
                return np.asarray(points)
            minimum = self.value("mobility_anchor_fallback_m",0.)
            if minimum > 0 and distance >= minimum and sample["firm"] and not excluded:
                fallback = (np.array(points),distance)
        if ranked:
            (_, slack), path, distance = max(ranked, key=lambda option: option[0])
            stats.update(selection="modeled_time_reserve", selected_distance_m=distance,
                         estimated_slack_s=slack)
            return path
        if fallback is not None:
            stats.update(selection="shorter_firm_fallback",selected_distance_m=fallback[1],
                         reported_risk="less separation from slip contact than preferred anchor")
            return fallback[0]
        stats["selection"] = "none_eligible"
        return None

    def return_slack(self, pose, path, now):
        """Screen the known reverse route and estimate spare time in seconds."""
        target = next((point for point in path[1:] if np.linalg.norm(point-path[0]) >= .8), path[-1])
        offset = target - path[0]
        alignment = abs(wrap(math.atan2(offset[1], offset[0]) - pose[2] - math.pi)) > .8
        if alignment and (self.value("mobility_return_controller", "legacy") != "checked_alignment"
                          or not self.rotation_clear(pose)):
            return None
        if not self.geometry_clear(pose, path):
            return None
        length = float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())
        expected = length / min(.4, self.value("mobility_reverse_speed", .6))
        expected += 4. if alignment else 1.
        return min(self.mission_horizon - now, self.value("mobility_return_timeout_s", 20.)) - expected

    def reverse_checkpoint(self, now, pose, previous_command, requested, strategy):
        """Return control early after firm reverse travel and a checked onward route."""
        if self.state != "retreating" or requested is None or requested[0] >= -.05:
            self.reverse_firm_since = None
            return requested
        p = self.last_proprio or {}
        keys = ("v", "v_wheel", "slip", "slip_ema", "slip_age_s", "yaw_rate", "roll", "pitch")
        firm = (previous_command[0] < -.3 and p.get("slip_valid")
                and all(k in p and math.isfinite(p[k]) for k in keys)
                and p["v"] <= -.3 and p["v_wheel"] <= -.3
                and p["slip"] <= .2 and p["slip_ema"] <= self.value("mobility_firm_slip", .15)
                and 0 <= p["slip_age_s"] <= .21 and abs(p["yaw_rate"]) <= .35
                and max(abs(p["roll"]), abs(p["pitch"])) <= math.radians(8))
        if not firm:
            self.reverse_firm_since = None
            return requested
        if self.reverse_firm_since is None:
            self.reverse_firm_since = now
        if now - self.reverse_firm_since < .7 or now < self.next_checkpoint_check:
            return requested
        xy = np.asarray(pose[:2])
        contact = np.asarray(self.contact[:2])
        if (np.linalg.norm(xy - contact) < self.value("mobility_backoff_m", 3.)
                or np.linalg.norm(xy - self.anchor) <= .75):
            return requested
        self.next_checkpoint_check = now + .5
        from . import planner
        from .feasibility import screen_path
        route = planner.plan_path(self.belief, tuple(xy), strategy.goal, lam=strategy.lam_plan,
                                  t_now=now, allow_start_exit=False)
        if (route is None or not screen_path(self.belief, route.path_xy, pose,
                                            allow_start_exit=False, goal_xy=strategy.goal).ok
                or np.min(np.linalg.norm(route.path_xy - contact, axis=1)) < 1.5
                or route.cost + strategy.lam_plan * route.std >= self.mission_horizon - now):
            return requested
        self.anchor = xy.copy()
        self.state, self.reason = "replan", None
        self.retreats_completed += 1
        self.reverse_firm_since = None
        self.events.append((now, "mobility_reverse_checkpoint"))
        self.belief.note("mobility_reverse_checkpoints")
        return 0., 0.

    @timed("mobility.geometry_screen")

    def geometry_clear(self, pose, path):
        """Screen the driven return; exact swept body when geometry_contract is on.

        This is a kinematic belief check, not a traction/dynamics certificate.
        """
        if path is None or len(path) == 0:
            return False
        if self.cfg.get("geometry_contract",False):
            from .feasibility import motion_samples,SLOPE_RAW_LIMIT
            from .control import FootprintValidator
            validator=FootprintValidator(self.belief,dict(self.cfg,footprint_margin_m=0.),include_exclusion=False)
            points=np.vstack([pose[:2],path]);yaw=pose[2]
            pieces=[np.array([[*pose[:2],yaw]])]
            for a,b in zip(points[:-1],points[1:]):
                if np.linalg.norm(b-a)<1e-9:continue
                states=motion_samples(a,b,yaw,reverse=True);pieces.append(states);yaw=states[-1,2]
            states=np.vstack(pieces)
            half=(self.belief.N-1)*self.belief.res/2
            cells=np.array([self.belief.xy_to_ij(*xy) for xy in states[:,:2]])
            return bool((np.abs(states[:,:2])<=half-2.).all() and validator.valid(states)[0]
                        and not (self.belief.p_lethal_slope()[tuple(cells.T)]>=SLOPE_RAW_LIMIT).any())
        if self.cfg.get("route_contract")=="layered":
            from .feasibility import layers
            # Physical backtracking may cross traction memory, but not measured
            # geometry. Resample rather than jumping between recorded poses.
            physical,_,_=layers(self.belief)
            points=np.vstack([pose[:2],path])
            for a,b in zip(points[:-1],points[1:]):
                n=max(1,int(np.ceil(np.linalg.norm(b-a)/(.5*self.belief.res))))
                for xy in np.linspace(a,b,n+1):
                    half=(self.belief.N-1)*self.belief.res/2
                    if (np.abs(xy)>half-2.).any() or physical[self.belief.xy_to_ij(*xy)]:return False
            return True
        half = (self.belief.N - 1) * self.belief.res / 2
        if (np.abs(path) > half - .5).any():
            return False
        segment = np.r_[np.asarray(pose[:2], float)[None, :], path]
        dist = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(segment, axis=0), axis=1))]
        geometry = self.belief.p_lethal_slope()
        obstacles = self.belief.measured_obstacles() if hasattr(self.belief,"measured_obstacles") else None
        for point, d in zip(segment, dist):
            if d <= 1.6:
                continue  # Same local geometric exception as the checked stack.
            iy, ix = self.belief.xy_to_ij(*point)
            if geometry[iy, ix] > .5 or (obstacles is not None and obstacles[iy,ix]):
                return False
        return True

    def return_budget_available(self, pose):
        limit = self.value("mobility_max_returns", 3)
        used = self.retreats_started - self.retreats_at_leg_start
        if not self.preserve_return_reserve:
            return used < limit
        # Changing heading or backing up does not replenish attempts at a site.
        radius = self.value("mobility_avoid_forward_m", 4.)
        leg_limit = 8
        nearby = sum(math.dist(pose[:2], contact["xy"]) <= radius
                     for contact in self.contacts[self.contacts_at_leg_start:])
        self.diagnostic["return_budget"] = dict(used=used, nearby=nearby, nearby_limit=limit,
                                               radius_m=radius, leg_limit=leg_limit)
        return used < leg_limit and nearby < limit

    def penalize_slipping_approach(self, since):
        """Bias replanning away from the observed slipping approach."""
        centers = np.zeros_like(self.belief.mobility_exclusion)
        for sample in reversed(self.history):
            if sample["t"] <= since:
                break
            if sample.get("soft"):
                centers[self.belief.xy_to_ij(*sample["xy"])] = True
        if centers.any():
            from scipy.ndimage import distance_transform_edt
            nearby = distance_transform_edt(~centers, sampling=self.belief.res) <= 1.
            penalty = self.value("mobility_extent_penalty_s_m", 2.)
            np.maximum(self.belief.mobility_extent, nearby * penalty, out=self.belief.mobility_extent)
            self.belief.touch_mobility()

    def start(self, now, pose, *, reserve=None):
        if reserve is not None:
            # Moderate slip warrants an early return only while a screened
            # escape is still available. A denied check leaves caution active.
            path = self.choose_backtrack(pose)
            slack = None if path is None else self.return_slack(pose, path, now)
            if slack is None or slack < 0.:
                return None
            reserve = dict(reserve, estimated_slack_s=slack)
        self.warnings += 1
        self.belief.note("mobility_warnings")
        self.events.append((float(now), "mobility_warning"))
        self.contact = [float(v) for v in pose]
        budget_available = self.return_budget_available(pose)
        self.contacts.append(dict(time_s=float(now),xy=self.contact[:2]))
        legacy_avoidance=self.cfg.get("mobility_avoidance_mode","legacy")=="legacy"
        if legacy_avoidance:
            self.avoidance(pose)
        if self.cfg.get("mobility_return_scope","independent") == "legacy_shared" and not self.cfg.get("allow_revert", True):
            return self.abort(now, "return_disabled")
        self.diagnostic.pop("reserve_at_return", None)
        if reserve is not None:
            self.diagnostic["reserve_at_return"] = reserve
        if not budget_available:
            return self.abort(now, "return_budget_exhausted")
        if reserve is None:
            path = self.choose_backtrack(pose)
            if path is None:
                return self.abort(now, "no_recent_firm_anchor")
            if not self.geometry_clear(pose, path):
                return self.abort(now, "backtrack_geometry_blocked")
        if reserve is not None and self.cfg.get("mobility_avoidance_mode") == "core_plus_soft":
            self.penalize_slipping_approach(reserve["firm_time_s"])
        if not legacy_avoidance:
            self.avoidance(pose,emergency=True)
        evidence=traction_evidence(self.last_proprio or {},self.cfg)
        self.contact_event=dict(time_s=float(now),pose=list(pose),proprio=deepcopy(self.last_proprio or {}),qualified=evidence.qualified)
        if self.cfg.get("failed_attempt_memory",False):
            self.belief.remember_failed_departure(pose,now,evidence.qualified)
        self.path, self.anchor, self.index = path, path[-1].copy(), 0
        reason = "return_reserve_low" if reserve is not None else "sustained_slip_and_slowdown"
        self.state, self.started_at, self.reason = "retreating", now, reason
        self.reverse_firm_since = None
        self.alignment_started = None
        self.return_extension=0.;self.arc_samples=[]
        self.return_target_index=None
        self.retreats_started += 1
        self.events.append((float(now), "mobility_retreat"))
        return self.retreat_command(now, pose)

    @timed("mobility.return_control")
    def retreat_command(self, now, pose):
        xy = np.asarray(pose[:2], float)
        extension=self.value("mobility_return_extension_s",0.)
        duration=rate=remaining=0.
        if extension or self.cfg.get("route_contract")=="layered":
            from .progress_state import route_projection
            along,remaining=route_projection(xy,self.path,self.index)
            self.arc_samples=[x for x in self.arc_samples if now-x[0]<=2.5]
            self.arc_samples.append((now,along))
            duration=now-self.arc_samples[0][0]
            rate=(along-self.arc_samples[0][1])/duration if duration>0 else 0.
        elapsed=now-self.started_at
        base=self.value("mobility_return_timeout_s",20.)
        extension=self.value("mobility_return_extension_s",0.)
        if elapsed>base and not self.return_extension:
            eta=max(0.,remaining-.45)/max(rate,1e-6)+.5
            if extension and duration>=1.8 and rate>=self.value("mobility_return_extension_min_rate",.25) and remaining<2. and eta<=extension and self.geometry_clear(pose,self.path[self.index:]):
                self.return_extension=extension
                self.events.append((float(now),"mobility_return_extended"))
            else:return self.abort(now,"return_timeout")
        if elapsed>base+self.return_extension:
            return self.abort(now,"return_timeout")
        if elapsed>base+.5 and duration>=1.8 and rate<.1:
            return self.abort(now,"return_extension_no_progress")
        if np.linalg.norm(xy - self.anchor) <= .45:
            self.state, self.reason = "replan", None
            self.retreats_completed += 1
            self.events.append((float(now), "mobility_anchor_reached"))
            return 0.0, 0.0
        # A local monotone window prevents jumping across a looping history.
        stop = min(len(self.path), self.index + 10)
        d = np.linalg.norm(self.path[self.index:stop] - xy, axis=1)
        self.index += int(np.argmin(d))
        if float(d.min()) > .8:
            return self.abort(now, "backtrack_deviation")
        if not self.geometry_clear(pose, self.path[self.index:]):
            return self.abort(now, "backtrack_geometry_changed")
        target = self.index
        while target < len(self.path) - 1 and np.linalg.norm(self.path[target] - xy) < .8:
            target += 1
        if self.cfg.get("route_contract")=="layered":
            old=self.return_target_index
            if old is not None and (self.alignment_started is not None or
                    (old>=self.index and np.linalg.norm(self.path[old]-xy)>.45)):
                target=old
            self.return_target_index=target
        delta = self.path[target] - xy
        error = wrap(math.atan2(delta[1], delta[0]) - pose[2] - math.pi)
        self.diagnostic["return_control"] = dict(time_s=float(now),remaining_arc_m=remaining,
            arc_rate_m_s=rate,error_rad=float(error),error_deg=math.degrees(error),
            target_xy=self.path[target].tolist(), index=self.index, target_index=target,
            elapsed_s=float(now-self.started_at), immediate=abs(now-self.started_at)<1e-8,
            anchor_distance_m=float(np.linalg.norm(xy-self.anchor)))
        if self.value("mobility_return_controller","legacy") == "checked_alignment" and (abs(error) > .8 or self.alignment_started is not None):
            if abs(error) <= .35:
                self.events.append((float(now),"mobility_alignment_complete"))
                self.alignment_started = None
            else:
                if self.alignment_started is None:
                    self.alignment_started = now
                    self.events.append((float(now),"mobility_alignment_start"))
                self.rotation_direction=1. if error>=0 else -1.
                if now-self.alignment_started > self.value("mobility_alignment_timeout_s",8.):
                    return self.abort(now,"alignment_timeout")
                if not self.rotation_clear(pose):
                    return self.abort(now,"alignment_disc_unverified_or_blocked")
                self.diagnostic["return_control"]["phase"] = "checked_alignment"
                return 0., float(np.clip(1.5*error,-.6,.6))
        elif abs(error) > .8:
            return self.abort(now, "reverse_heading_incompatible")
        speed = self.value("mobility_reverse_speed", .6)
        # "constant" keeps the original reverse speed (and so its matching yaw
        # rate below) during checked-alignment reverse tracking.
        if (self.value("mobility_return_controller","legacy") == "checked_alignment"
                and self.value("mobility_reverse_speed_mode", "cosine") != "constant"):
            speed *= max(.4,math.cos(error))
        self.diagnostic["return_control"]["phase"] = "reverse_tracking"
        yaw_rate = 2 * speed * math.sin(error) / max(.5, float(np.linalg.norm(delta)))
        command=(-speed,float(np.clip(yaw_rate,-.8,.8)))
        if self.cfg.get("tracker","legacy")!="legacy" or self.cfg.get("geometry_contract",False):
            from .control import FootprintValidator
            validator=FootprintValidator(self.belief,self.validation_config(),include_exclusion=False)
            # Includes the requested command followed by a stopping tail.
            controls=[command]*5
            v,w=command
            while abs(v)+abs(w)>1e-8:
                v=math.copysign(max(0.,abs(v)-.12),v)
                w=math.copysign(max(0.,abs(w)-.15),w)
                controls.append((v,w))
            states=validator.rollout(pose,np.asarray(controls),.1)
            if not validator.valid(states)[0]:
                return self.abort(now,"backtrack_footprint_blocked")
        return command

    def validation_config(self):
        return dict(self.cfg,footprint_margin_m=0.) if self.cfg.get("geometry_contract",False) else self.cfg

    @timed("mobility.rotation_screen")
    def rotation_clear(self, pose):
        """Require observed, non-obstacle, non-lethal cells over a swept disc.

        An inferred soft avoidance ellipse is not a geometric collision, but
        unknown slope/obstacles remain unverified. No evaluator truth is used.
        """
        b = self.belief
        if self.cfg.get("tracker","legacy")!="legacy" or self.cfg.get("geometry_contract",False):
            from .control import FootprintValidator
            validator=FootprintValidator(b,self.validation_config(),include_exclusion=False)
            for direction in (getattr(self,"rotation_direction",1.),):
                states=validator.rollout(pose,np.tile([0.,direction*.6],(20,1)),.1)
                if not validator.valid(states,observed_rotation=True)[0]:
                    return False
            return True
        radius = self.value("mobility_rotation_radius_m",2.)
        half = (b.N-1)*b.res/2
        if abs(pose[0])+radius > half-2. or abs(pose[1])+radius > half-2.:
            return False
        coords = np.arange(b.N)*b.res-half
        disc = (coords[None,:]-pose[0])**2+(coords[:,None]-pose[1])**2 <= radius**2
        pl = (np.maximum(b.p_geometry_slope(),b.p_lethal_slope())
              if self.cfg.get("route_contract")=="layered" else b.p_lethal_slope())
        obstacles = b.measured_obstacles()
        blocked=(pl[disc]>=.5 if self.cfg.get("route_contract")=="layered" else pl[disc]>.5)
        return bool(disc.any() and np.all(b.n_obs[disc]>0) and not np.any(blocked) and not np.any(obstacles[disc]))

    def resume(self, now, pose, strategy, *, bypass_window=None):
        if self.state != "replan":
            return False
        goal = None if bypass_window is None else bypass_window("traction_retreat")
        if goal is None:
            handled = strategy.after_contradiction(self.contact_event,now,pose) if hasattr(strategy,"after_contradiction") else None
            ready = strategy.replan(pose,now,"mobility_replan") if handled is None else handled
        else:
            ready = strategy.retarget(pose,now,goal)
            while not ready:
                goal = bypass_window("no_route_from_anchor")
                if goal is None:
                    break
                ready = strategy.retarget(pose,now,goal)
        if not ready and not self.cfg.get("bounded_execution",False):
            self.diagnostic["failed_replan"]=dict(search=getattr(self.belief,"last_search",None),
                screen=getattr(self.belief,"last_path_screen",None),commit=getattr(strategy,"last_commit_rejection",None))
            self.abort(now, "no_route_after_backtrack")
            return False
        # Replanning is a new commitment. Do not carry suspended policy timers
        # across a period in which this supervisor owned vehicle commands.
        if hasattr(strategy,"cooldown"):strategy.cooldown=0.0
        if hasattr(strategy,"last_alarms"):strategy.last_alarms=set()
        if hasattr(strategy,"t_last_decision"):strategy.t_last_decision=now
        if hasattr(strategy,"t_last"):strategy.t_last=now
        self.state, self.reason, self.warning_elapsed = "driving", None, 0.0
        self.caution_active=False
        self.no_progress_elapsed=0.
        self.forward_elapsed = 0.0
        self.forward_resumptions += 1
        # Discard the outbound excursion beyond the return anchor, retaining
        # the earlier route. Clearing all history made a second warning lose
        # its only recently verified escape evidence (observed seed 80000).
        if self.history:
            nearest = min(range(len(self.history)),key=lambda i:float(np.linalg.norm(self.history[i]["xy"]-self.anchor)))
            self.history = self.history[:nearest+1]
        p = self.last_proprio or {}
        firm = (float(p.get("slip_ema",1)) <= self.value("mobility_firm_slip",.15)
                and abs(float(p.get("v",0))) >= .3)
        if self.cfg.get("firm_history_consistent",False):
            firm=traction_evidence(p,self.cfg).firm
        self.history.append(dict(t=float(now),xy=np.array(pose[:2],float,copy=True),
                                 yaw=float(pose[2]),firm=firm))
        self.events.append((float(now), "mobility_forward_resumed"))
        return True

    def reserve(self,pose):
        previous=np.asarray(pose[:2],float);distance=0.
        for sample in reversed(self.history):
            if self.last_time is not None and self.last_time-sample["t"]>40:break
            point=np.asarray(sample["xy"]);distance+=float(np.linalg.norm(point-previous));previous=point
            if sample["firm"]:
                return dict(distance_m=distance,firm_time_s=sample["t"],
                    depleted=distance>=self.value("reserve_fraction",.75)*self.value("mobility_max_backtrack_m",8.))
        return dict(distance_m=None,firm_time_s=None,depleted=False)

    @timed("mobility.update")
    def update(self, now, pose, proprio, previous_command):
        if not self.enabled:
            return None
        if self.cfg.get("mobility_progress_mode")=="windowed":
            self.motion.update(now,pose,proprio,previous_command)
        dt = 0.0 if self.last_time is None else max(0.0, now - self.last_time)
        self.last_time = now
        self.traction_settled_s=(self.traction_settled_s+dt
            if previous_command[0]>=.4 and abs(previous_command[1])<=.25 else 0.)
        self.last_proprio = dict(proprio)
        if self.state == "failed" or self.state == "replan":
            return 0.0, 0.0
        if self.state == "retreating":
            return self.retreat_command(now, pose)
        self.remember(now, pose, proprio)
        command = float(previous_command[0])
        minimum=.15 if self.cfg.get("mobility_response")=="graded" else .4
        forward_intent = command >= minimum
        self.forward_elapsed = self.forward_elapsed + dt if forward_intent else 0.0
        warning = (now >= 1.0 and command >= minimum and float(proprio["v_wheel"]) >= minimum
                   and self.forward_elapsed + 1e-9 >= self.value("mobility_forward_settle_s",.8)
                   and float(proprio["slip_ema"]) >= self.value("mobility_slip_threshold", .30)
                   and float(proprio["v"]) < .75 * command)
        if self.cfg.get("progress_qualification",False) or self.preserve_return_reserve:
            evidence=traction_evidence(proprio,self.cfg,command)
            if not evidence.qualified and evidence.progress:
                warning=False
                self.belief.note("unqualified_progress_warning_suppressed")
        if self.cfg.get("mobility_response")=="graded":
            # High yaw makes the scalar longitudinal slip proxy ambiguous.
            straight=abs(float(proprio.get("yaw_rate",0.)))<=self.value("contact_max_yaw_rate",.35)
            settled=now>=1. and self.forward_elapsed+1e-9>=self.value("mobility_forward_settle_s",.8)
            poor_progress=(settled and straight and command>=minimum and float(proprio["v_wheel"])>=minimum
                           and float(proprio["v"])<max(.04,.25*command))
            warning=(warning or poor_progress) and straight
            if self.cfg.get("mobility_progress_mode")=="windowed":
                window=self.motion.summary()
                poor_progress=(command>=.4 and window["eligible_s"]>=.8 and
                               (window["speed"]<.25 or window["advance"]<.25*command))
                # Motion deficit remains meaningful during steering; only the
                # traction-severity interpretation requires straight/low tilt.
                warning=warning or poor_progress
                self.diagnostic["progress"]=window
        self.warning_elapsed = self.warning_elapsed + dt if warning else 0.0
        if self.cfg.get("mobility_response")=="graded":
            if self.cfg.get("mobility_progress_mode")=="windowed":
                if poor_progress:self.no_progress_elapsed+=dt
                elif window["eligible_s"]>=.8 and window["speed"]>.3:self.no_progress_elapsed=0.
                elif command<0:self.no_progress_elapsed=0.
                else:self.no_progress_elapsed=max(0.,self.no_progress_elapsed-.25*dt)
            else:self.no_progress_elapsed=self.no_progress_elapsed+dt if poor_progress else 0.
            if self.warning_elapsed+1e-9>=self.value("mobility_warning_s",.3):
                if not self.caution_active:
                    self.events.append((float(now),"mobility_caution"))
                    if not self.escape_graded:
                        self.avoidance(pose)
                self.caution_active=True
                severe=float(proprio["slip_ema"])>=self.value("mobility_retreat_slip",.75)
                if self.cfg.get("mobility_severity_cue",False):
                    qualified=(straight and self.traction_settled_s>=1. and math.degrees(max(abs(proprio.get("roll",0.)),abs(proprio.get("pitch",0.))))<=self.value("contact_max_tilt_deg",12.))
                    saturated=(proprio.get("slip_valid",abs(proprio["v_wheel"])>.25) and proprio.get("slip",proprio["slip_ema"])>.25 and proprio["v_wheel"]>=.3)
                    severity=1-max(0.,float(proprio["v"]))/self.value("v_max",2.)
                    severe=severe or (qualified and saturated and severity>=self.value("mobility_retreat_slip",.75))
                if severe or self.no_progress_elapsed+1e-9>=self.value("mobility_no_progress_s",1.2):
                    return self.start(now,pose)
                if (self.preserve_return_reserve and evidence.qualified
                        and proprio["slip_ema"] >= self.value("mobility_slip_threshold", .3)):
                    reserve = self.reserve(pose)
                    if reserve["depleted"] and reserve["distance_m"] <= self.value("mobility_max_backtrack_m", 8.):
                        return self.start(now, pose, reserve=reserve)
            elif not warning:
                self.caution_active=False
            return None
        if self.warning_elapsed + 1e-9 >= self.value("mobility_warning_s", .3):
            return self.start(now, pose)
        return None

    def limit_command(self, v, w):
        """Caution scales both velocities to preserve curvature; no second actuation."""
        if self.caution_active and self.state=="driving" and v>self.value("mobility_caution_speed",.6):
            scale=self.value("mobility_caution_speed",.6)/v
            return v*scale,w*scale
        return v,w
