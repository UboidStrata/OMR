"""Optional measured-mobility supervisor with a bounded, checked backtrack.

No terrain truth is read. A warning combines sustained wheel slip and failure
to track the previous forward command. Retreat uses recently driven low-slip
history. The avoidance footprint is an explicit conservative spatial prior,
not a discovered patch boundary or a physical safety certificate.
"""
from __future__ import annotations

import math
import numpy as np
from .instrumentation import timed, span


def wrap(angle):
    return (angle + math.pi) % (2 * math.pi) - math.pi


class MobilityRecovery:
    def __init__(self, belief, cfg=None):
        self.belief = belief
        self.cfg = dict(cfg or {})
        self.enabled = self.cfg.get("mobility_guard", False)
        self.state = "driving"
        self.history = []
        self.events = []
        self.path = None
        self.index = 0
        self.anchor = None
        self.contact = None
        self.reason = None
        self.last_time = None
        self.warning_elapsed = 0.0
        self.forward_elapsed = 0.0
        self.last_proprio = None
        self.started_at = None
        self.warnings = self.retreats_started = self.retreats_completed = 0
        self.forward_resumptions = 0
        self.diagnostic = {}
        self.alignment_started = None

    def value(self, key, default):
        return self.cfg.get(key, default)

    def snapshot(self):
        return dict(enabled=self.enabled, state=self.state, reason=self.reason,
                    warning_elapsed_s=self.warning_elapsed,
                    forward_elapsed_s=self.forward_elapsed,
                    anchor=None if self.anchor is None else self.anchor.tolist(),
                    contact=self.contact, retreats_started=self.retreats_started,
                    retreats_completed=self.retreats_completed,
                    forward_resumptions=self.forward_resumptions,
                    avoidance_cells=int(self.belief.mobility_exclusion.sum()),
                    diagnostic=dict(self.diagnostic))

    def abort(self, now, reason):
        self.state, self.reason = "failed", reason
        self.events.append((float(now), "mobility_abort:" + reason))
        return 0.0, 0.0

    def remember(self, now, pose, proprio):
        while self.history and now-self.history[0]["t"]>40.0:
            self.history.pop(0)
        xy = np.array(pose[:2], dtype=float, copy=True)
        if self.history and np.linalg.norm(xy - self.history[-1]["xy"]) < .20:
            return
        self.history.append(dict(t=float(now), xy=xy, yaw=float(pose[2]),
             firm=(float(proprio["slip_ema"]) <= self.value("mobility_firm_slip", .15)
                   and float(proprio["v"]) >= .3)))
        # Bound memory by a fixed physical horizon; retain a little extra for
        # the maximum requested return. This is a pose history, not map truth.

    def avoidance(self, pose):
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
        # An inferred footprint must not paint over recent measured low-slip
        # travel. This protects a narrow exit, without rewriting Beta evidence
        # or clearing any exclusion from an earlier warning.
        for sample in self.history:
            if sample["firm"] and (self.last_time is None or self.last_time-sample["t"] <= 40):
                iy, ix = b.xy_to_ij(*sample["xy"])
                mask[max(0,iy-1):iy+2,max(0,ix-1):ix+2] = False
        b.mobility_exclusion |= mask
        b.invalidate_reads()

    @timed("mobility.anchor_search")
    def choose_backtrack(self, pose):
        points = [np.asarray(pose[:2], float)]
        distance = 0.0
        fallback = None
        stats = dict(history_samples=len(self.history), firm_samples=sum(p["firm"] for p in self.history),
                     preferred_min_m=self.value("mobility_backoff_m",3.), max_distance_m=self.value("mobility_max_backtrack_m",8.),
                     candidates=[])
        self.diagnostic["anchor_search"] = stats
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
            if sample["firm"]:
                stats["candidates"].append(dict(distance_m=distance, age_s=None if self.last_time is None else self.last_time-sample["t"],
                    excluded=excluded, xy=point.tolist(), yaw=float(sample["yaw"])))
            if distance >= self.value("mobility_backoff_m",3.) and sample["firm"] and not excluded:
                stats["selected_distance_m"] = distance
                stats["selection"] = "preferred"
                return np.asarray(points)
            minimum = self.value("mobility_anchor_fallback_m",0.)
            if minimum > 0 and distance >= minimum and sample["firm"] and not excluded:
                fallback = (np.array(points),distance)
        if fallback is not None:
            stats.update(selection="shorter_firm_fallback",selected_distance_m=fallback[1],
                         reported_risk="less separation from slip contact than preferred anchor")
            return fallback[0]
        stats["selection"] = "none_eligible"
        return None

    @timed("mobility.geometry_screen")

    def geometry_clear(self, pose, path):
        """Screen a driven centreline; this is not full footprint/traction validation."""
        if path is None or len(path) == 0:
            return False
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

    def start(self, now, pose):
        self.warnings += 1
        self.events.append((float(now), "mobility_warning"))
        self.contact = [float(v) for v in pose]
        self.avoidance(pose)
        if self.cfg.get("mobility_return_scope","independent") == "legacy_shared" and not self.cfg.get("allow_revert", True):
            return self.abort(now, "return_disabled")
        if self.retreats_started >= self.value("mobility_max_returns", 3):
            return self.abort(now, "return_budget_exhausted")
        path = self.choose_backtrack(pose)
        if path is None:
            return self.abort(now, "no_recent_firm_anchor")
        if not self.geometry_clear(pose, path):
            return self.abort(now, "backtrack_geometry_blocked")
        self.path, self.anchor, self.index = path, path[-1].copy(), 0
        self.state, self.started_at, self.reason = "retreating", now, "sustained_slip_and_slowdown"
        self.alignment_started = None
        self.retreats_started += 1
        self.events.append((float(now), "mobility_retreat"))
        return self.retreat_command(now, pose)

    @timed("mobility.return_control")
    def retreat_command(self, now, pose):
        if now - self.started_at > self.value("mobility_return_timeout_s", 20.0):
            return self.abort(now, "return_timeout")
        xy = np.asarray(pose[:2], float)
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
        delta = self.path[target] - xy
        error = wrap(math.atan2(delta[1], delta[0]) - pose[2] - math.pi)
        self.diagnostic["return_control"] = dict(error_rad=float(error),error_deg=math.degrees(error),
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
        return -speed, float(np.clip(yaw_rate, -.8, .8))

    @timed("mobility.rotation_screen")
    def rotation_clear(self, pose):
        """Require observed, non-obstacle, non-lethal cells over a swept disc.

        An inferred soft avoidance ellipse is not a geometric collision, but
        unknown slope/obstacles remain unverified. No evaluator truth is used.
        """
        b = self.belief
        radius = self.value("mobility_rotation_radius_m",2.)
        half = (b.N-1)*b.res/2
        if abs(pose[0])+radius > half-2. or abs(pose[1])+radius > half-2.:
            return False
        coords = np.arange(b.N)*b.res-half
        disc = (coords[None,:]-pose[0])**2+(coords[:,None]-pose[1])**2 <= radius**2
        pl = b.p_lethal_slope()
        obstacles = b.measured_obstacles()
        return bool(disc.any() and np.all(b.n_obs[disc]>0) and not np.any(pl[disc]>.5) and not np.any(obstacles[disc]))

    def resume(self, now, pose, strategy):
        if self.state != "replan":
            return False
        if not strategy.replan(pose, now, "mobility_replan"):
            self.abort(now, "no_route_after_backtrack")
            return False
        # Replanning is a new commitment. Do not carry suspended policy timers
        # across a period in which this supervisor owned vehicle commands.
        if hasattr(strategy,"cooldown"):strategy.cooldown=0.0
        if hasattr(strategy,"last_alarms"):strategy.last_alarms=set()
        if hasattr(strategy,"t_last_decision"):strategy.t_last_decision=now
        if hasattr(strategy,"t_last"):strategy.t_last=now
        self.state, self.reason, self.warning_elapsed = "driving", None, 0.0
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
        self.history.append(dict(t=float(now),xy=np.array(pose[:2],float,copy=True),
                                 yaw=float(pose[2]),firm=firm))
        self.events.append((float(now), "mobility_forward_resumed"))
        return True

    @timed("mobility.update")
    def update(self, now, pose, proprio, previous_command):
        if not self.enabled:
            return None
        dt = 0.0 if self.last_time is None else max(0.0, now - self.last_time)
        self.last_time = now
        self.last_proprio = dict(proprio)
        if self.state == "failed" or self.state == "replan":
            return 0.0, 0.0
        if self.state == "retreating":
            return self.retreat_command(now, pose)
        self.remember(now, pose, proprio)
        command = float(previous_command[0])
        forward_intent = command >= .4
        self.forward_elapsed = self.forward_elapsed + dt if forward_intent else 0.0
        warning = (now >= 1.0 and command >= .4 and float(proprio["v_wheel"]) >= .4
                   and self.forward_elapsed + 1e-9 >= self.value("mobility_forward_settle_s",.8)
                   and float(proprio["slip_ema"]) >= self.value("mobility_slip_threshold", .30)
                   and float(proprio["v"]) < .75 * command)
        self.warning_elapsed = self.warning_elapsed + dt if warning else 0.0
        if self.warning_elapsed + 1e-9 >= self.value("mobility_warning_s", .3):
            return self.start(now, pose)
        return None
