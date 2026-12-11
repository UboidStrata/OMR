"""Opt-in continuous Combined Escape mission and observed departure control."""
from __future__ import annotations

import csv
from collections import Counter, deque
from dataclasses import asdict, dataclass, field, replace
import gzip
import json
import math

import numpy as np

from .control import FootprintValidator, wrap
from .feasibility import motion_samples
from .profiling import eligibility, precontact_sample
from .actionlog import to_jsonable

STOP = (0., 0.)
BAND_CENTERS = (2.5, -2.5, 7.5, -7.5, -13., 13., -20., 20.)
BRAKE_MPS2 = .4
ANGULAR_BRAKE_RPS2 = 1.
REACTION_S = .3
MARGIN_M = .2
PROBE_SPEED = .6
PROBE_DISTANCE = 1.
PROBE_TIME = 2.
MOTION_TOL = .01
APPROACH_RADIUS = .42
SETTLED_V = .08
SETTLED_W = .12


def stopping_distance(speed, deceleration=BRAKE_MPS2, latency=REACTION_S, margin=MARGIN_M):
    speed = abs(speed)
    return speed*latency + speed**2/(2*deceleration) + margin


def stop_controls(v, w, dt):
    """Upper-step integration of the assumed linear and angular brake profiles."""
    duration = REACTION_S + max(abs(v)/BRAKE_MPS2, abs(w)/ANGULAR_BRAKE_RPS2)
    elapsed = np.maximum(0., np.arange(max(1, math.ceil(duration/dt)))*dt - REACTION_S)
    linear = np.sign(v)*np.maximum(0., abs(v) - elapsed*BRAKE_MPS2)
    angular = np.sign(w)*np.maximum(0., abs(w) - elapsed*ANGULAR_BRAKE_RPS2)
    return np.column_stack((linear, angular))


@dataclass(frozen=True)
class Sweep:
    reason: str
    cell: tuple | None = None
    pose: tuple | None = None
    cells: tuple = ()
    command: tuple | None = None
    duration_s: float = 0.

    @property
    def ok(self):
        return self.reason == "clear"


class TraversedFootprint:
    """Short-lived coverage of complete subcells inside measured body poses."""

    divisions = 5
    pose_allowance_m = .04
    lifetime_s = 40.

    def __init__(self, validator):
        belief = validator.belief
        step = belief.res/self.divisions
        count = belief.N*self.divisions
        self.axis = (np.arange(count)-(count-1)/2)*step
        self.step = step
        cfg = validator.cfg
        self.length = cfg.get("footprint_length_m", 1.2)/2
        self.width = cfg.get("footprint_width_m", .85)/2
        self.last_inside = np.full((count, count), -np.inf)
        self.poses = deque()

    def _overlap(self, poses, x, y, length, width, sign):
        dx, dy = x-poses[..., 0], y-poses[..., 1]
        c, s = np.cos(poses[..., 2]), np.sin(poses[..., 2])
        corner = self.step/2*(np.abs(c)+np.abs(s))
        return ((abs(dx*c+dy*s) <= length+sign*corner) &
                (abs(-dx*s+dy*c) <= width+sign*corner))

    def record(self, pose, now):
        self.poses.append((now, tuple(pose)))
        while self.poses and self.poses[0][0] < now-self.lifetime_s:
            self.poses.popleft()
        x, y, _ = pose
        radius = math.hypot(self.length, self.width)
        ix = np.flatnonzero(abs(self.axis-x)<=radius)
        iy = np.flatnonzero(abs(self.axis-y)<=radius)
        xx, yy = np.meshgrid(ix, iy)
        fits = self._overlap(np.asarray(pose), self.axis[xx], self.axis[yy],
                             self.length-self.pose_allowance_m, self.width-self.pose_allowance_m, -1.)
        self.last_inside[yy[fits], xx[fits]] = now

    def supports(self, validator, poses, iy, ix, now):
        offsets = np.arange(self.divisions)
        xx, yy = np.meshgrid(offsets, offsets)
        x = ix[:, None]*self.divisions+xx.ravel()
        y = iy[:, None]*self.divisions+yy.ravel()
        touched = self._overlap(poses[:, None, :], self.axis[x], self.axis[y],
                                validator.half_length, validator.half_width, 1.)
        return np.all(~touched | (self.last_inside[y, x]>=now-self.lifetime_s), axis=1)


def observed_sweep(validator, poses, *, detail=False, traversal=None, now=0.):
    """Check occupied raster cells in chronological order, using only belief."""
    poses = np.asarray(poses, float).reshape(-1, 3)
    if not len(poses) or not np.isfinite(poses).all():
        return Sweep("invalid_motion")
    iy, ix, outside, inside = validator._indices(poses)
    initial = np.zeros_like(validator.observed)
    occupied = inside[0] & ~outside[0]
    initial[iy[0, occupied], ix[0, occupied]] = True
    blocked = validator.blocked[iy, ix]
    observed = validator.observed[iy, ix]
    unknown = inside & ~outside & ~blocked & ~observed & ~initial[iy, ix]
    if traversal is not None:
        rows, cols = np.nonzero(unknown)
        if len(rows):
            supported = traversal.supports(validator, poses[rows], iy[rows, cols], ix[rows, cols], now)
            unknown[rows[supported], cols[supported]] = False
    bad = inside & (outside | blocked | unknown)
    first = np.argwhere(bad)
    inspected = ()
    if detail or len(first):
        inspected = tuple(
            (int(y), int(x), bool(validator.observed[y, x]), bool(validator.blocked[y, x]))
            for y, x in sorted(set(zip(iy[inside & ~outside], ix[inside & ~outside])))
        )
    if len(first):
        stage = first[0, 0]
        choices = np.flatnonzero(bad[stage])
        # A hard constraint takes precedence over unknown space at the same pose.
        index = min(choices, key=lambda i: (not outside[stage, i], not blocked[stage, i], i))
        out = outside[stage, index]
        reason = "out_of_bounds" if out else "blocked" if blocked[stage, index] else "unobserved"
        cell = None if out else (int(iy[stage, index]), int(ix[stage, index]))
        return Sweep(reason, cell, tuple(poses[stage]), inspected)
    return Sweep("clear", cells=inspected)


@dataclass(frozen=True)
class Gate:
    x: float
    y: float
    half_x: float = 2.
    half_y: float = 1.25

    def contains(self, xy):
        return abs(xy[0]-self.x) <= self.half_x and abs(xy[1]-self.y) <= self.half_y

    def target(self, direction, entered):
        # Two explicit approach targets inside the rectangle. They prevent a
        # fallback near the center from silently counting as a through crossing.
        offset = self.half_x - .25
        return (self.x + direction*offset*(1 if entered else -1), self.y)

    def reached_exit(self, xy, direction):
        return self.contains(xy) and direction*(xy[0]-self.x) >= max(.25, self.half_x-.7)


@dataclass(frozen=True)
class Leg:
    target: tuple
    direction: int
    gates: tuple = ()


def eight_legs(west, east):
    return tuple(
        Leg(tuple(east if i % 2 == 0 else west), 1 if i % 2 == 0 else -1,
            tuple(Gate(x, y) for x in ((-10., 16.) if i % 2 == 0 else (16., -10.))))
        for i, y in enumerate(BAND_CENTERS)
    )


class ContinuousRoute:
    """Goal-scoped plan state, with evidence attributed to the executing leg."""

    def __init__(self, legs, leg_limit=160., *, approaches=None, optional_windows=False):
        self.legs = tuple(legs)
        if not self.legs:
            raise ValueError("Continuous route requires a leg")
        self.approaches = (None,)*len(self.legs) if approaches is None else tuple(approaches)
        if len(self.approaches) != len(self.legs):
            raise ValueError("One approach slot is required per leg")
        self.leg_limit = leg_limit
        self.optional_windows = optional_windows
        self.index = 0
        self.approach_reached = False
        self.gate_index = 0
        self.entered = False
        self.done = False
        self.cells = set()
        self.passed = []
        self.skipped = []
        self.leg_reports = []
        self.start_metrics = (0., 0., 0., 0., 0)
        self.last_position = None
        self.samples = []
        self.profile_cells = set()
        self.staging = None

    @property
    def leg(self):
        return self.legs[self.index]

    @property
    def gate(self):
        return self.leg.gates[self.gate_index] if self.gate_index < len(self.leg.gates) else None

    @property
    def approach(self):
        return None if self.approach_reached else self.approaches[self.index]

    @property
    def target(self):
        if self.approach is not None:
            return self.approach
        if self.gate is not None:
            return self.gate.target(self.leg.direction, self.entered)
        return self.leg.target if self.staging is None else self.staging

    @property
    def sampling_window(self):
        return self.optional_windows and self.approach is None and self.gate is not None

    def skip_window(self, now, reason):
        self.skipped.append(dict(leg=self.index+1, gate=self.gate_index+1, time_s=now,
                                 target=self.target, reason=reason, cells=sorted(self.cells)))
        self.gate_index += 1
        self.entered = False
        self.cells.clear()
        return "gate_skipped"

    def observe(self, belief, pose, prop, now, applied, previous_command):
        previous = self.last_position
        self.last_position = tuple(pose[:2])
        eligible, reason = eligibility(prop, belief.cfg)
        advance = 0. if previous is None else float(np.dot(
            np.subtract(pose[:2], previous), (math.cos(pose[2]), math.sin(pose[2]))))
        measured = (eligible and applied and prop["v"] > .03 and advance > MOTION_TOL
                    and previous_command[0] > 0 and 0 <= prop.get("slip_age_s", math.inf) <= .2)
        sample = dict(leg=self.index+1, direction=self.leg.direction, qualified_forward=bool(measured),
                      qualification=reason, actual_forward_m=advance,
                      native_contact_applied=int(applied),
                      **precontact_sample(belief, pose, prop, now, applied))
        self.samples.append(sample)
        if measured:
            cell = (sample["iy"], sample["ix"])
            self.profile_cells.add(cell)
            if (self.approach is None and self.gate is not None and self.entered and self.gate.contains(pose[:2])
                    and self.leg.direction*(pose[0]-previous[0]) > MOTION_TOL):
                self.cells.add(cell)

    def advance(self, pose, metrics):
        """Commit progress after the tick; the caller changes the navigation goal."""
        if metrics[0]-self.start_metrics[0] >= self.leg_limit + 1e-8:
            return "leg_timeout"
        if self.approach is not None:
            if math.dist(pose[:2], self.approach) < 1.5:
                self.approach_reached = True
                return "lane_start"
            return None
        gate = self.gate
        if gate is None:
            if math.dist(pose[:2], self.leg.target) >= 1.5:
                return None
            if self.staging is not None and math.dist(pose[:2], self.staging) > APPROACH_RADIUS:
                return None
            self.record_leg(metrics, complete=True)
            if self.index == len(self.legs)-1:
                self.done = True
                return "complete"
            self.index += 1
            self.approach_reached = False
            self.staging = None
            self.gate_index = 0
            self.start_metrics = metrics
            self.last_position = tuple(pose[:2])
            self.profile_cells.clear()
            return "next_leg"

        if not self.entered:
            if gate.contains(pose[:2]) and math.dist(pose[:2], self.target) <= APPROACH_RADIUS:
                self.entered = True
                return "gate_entry"
            return None
        if not gate.contains(pose[:2]):
            if self.optional_windows:
                return self.skip_window(metrics[0], "left_window")
            self.entered = False
            self.cells.clear()
            return "gate_reapproach"
        if gate.reached_exit(pose[:2], self.leg.direction):
            if len(self.cells) >= 2:
                self.passed.append(dict(leg=self.index+1, gate=self.gate_index+1,
                                        cells=sorted(self.cells), time_s=metrics[0]))
                self.gate_index += 1
                self.entered = False
                self.cells.clear()
                return "gate_passed"
            if math.dist(pose[:2], self.target) <= .25:
                if self.optional_windows:
                    return self.skip_window(metrics[0], "insufficient_samples")
                return "gate_evidence_missing"
        return None

    def record_leg(self, metrics, *, complete):
        elapsed, distance, work, hazard, critical = tuple(b-a for a, b in zip(self.start_metrics, metrics))
        self.leg_reports.append(dict(leg=self.index+1, complete=complete, time_s=elapsed,
                                     distance_m=distance, positive_work_j=work, hazard_s=hazard,
                                     critical_ticks=critical, qualified_cells=len(self.profile_cells)))


class Probe:
    """A bounded increment, with reserve verified on entry and every moving tick."""

    def __init__(self):
        self.start = None
        self.previous = None
        self.distance = 0.
        self.start_slip = 0.
        self.attempts = []
        self.last = None
        self.braking = False
        self.end_reason = None

    @staticmethod
    def reserve(recovery, pose, now, screen=None):
        path = recovery.choose_backtrack(pose)
        if path is None:
            return None
        slack = recovery.return_slack(pose, path, now)
        return slack if slack is not None and (screen is None or screen(path)) else None

    def apply(self, command, pose, prop, now, recovery, cfg, dt, *, screen_return=None):
        self.last = None
        if recovery.state != "driving":
            self.start = None
            self.braking = False
            return command
        valid, _ = eligibility(prop, cfg)
        valid = valid and 0 <= prop.get("slip_age_s", math.inf) <= .2
        v, w = command
        xy = tuple(pose[:2])
        if self.braking:
            self.distance += math.dist(xy, self.previous)
            self.previous = xy
            if self.distance > PROBE_DISTANCE+1e-6 or now-self.start > PROBE_TIME+1e-6:
                self.end_reason = "probe_envelope_exceeded"
            if abs(prop["v"]) > SETTLED_V:
                self.last = "probe_braking"
                return STOP
            self.last = self.end_reason
            self.start = None
            self.braking = False
            return STOP
        if self.start is None:
            if not (valid and v >= .4 and abs(w) <= .1 and .25 <= prop["slip_ema"] < .65
                    and prop["v"] > .12 and len(self.attempts) < 2
                    and all(math.dist(xy, x) >= 1. for x in self.attempts)):
                return command
            reserve = self.reserve(recovery, pose, now, screen_return)
            if reserve is None or reserve < 4.:
                self.last = "probe_denied_reserve"
                return STOP
            # A full control tick, reaction time and braking must fit at entry.
            if self.speed_bound(PROBE_TIME, PROBE_DISTANCE, dt) <= abs(prop["v"])+.03:
                self.last = "probe_denied_stopping_room"
                return STOP
            self.start, self.previous, self.distance = now, xy, 0.
            self.start_slip = prop["slip_ema"]
            self.attempts.append(xy)
        else:
            self.distance += math.dist(xy, self.previous)
            self.previous = xy
            reserve = self.reserve(recovery, pose, now, screen_return)

        if (not valid or reserve is None or reserve < 1.5 or prop["slip_ema"] >= .65
                or prop["slip_ema"] > self.start_slip+.12
                or (now-self.start >= .4 and prop["v"] < .12)):
            self.braking = True
            self.end_reason = "probe_yield"
            self.last = "probe_braking"
            return STOP

        time_left = PROBE_TIME-(now-self.start)
        distance_left = PROBE_DISTANCE-self.distance
        cap = self.speed_bound(time_left, distance_left, dt)
        if v <= 0 or abs(w) > .1 or cap <= abs(prop["v"])+.03 or cap < .15:
            # Brake first, then hand back only on stable forward evidence.
            self.braking = True
            self.end_reason = "probe_finished" if prop["slip_ema"] <= self.start_slip-.05 else "probe_yield"
            self.last = "probe_braking"
            return STOP
        self.last = "probe_forward"
        speed = min(v, cap-.03)
        return speed, w*speed/v

    @staticmethod
    def speed_bound(time_left, distance_left, dt):
        # One dispatch tick plus a full integration tick for rounding the tail.
        delay = 2*dt+REACTION_S
        # Positive root of u*delay + u**2/(2*a) = remaining distance.
        distance_cap = math.sqrt((BRAKE_MPS2*delay)**2+2*BRAKE_MPS2*max(0., distance_left))
        return min(PROBE_SPEED+.03, distance_cap-BRAKE_MPS2*delay, BRAKE_MPS2*(time_left-delay))


@dataclass
class Departure:
    limit_s: float = 15.
    started: float | None = None
    last_progress: tuple | None = None
    last_replan: float = -math.inf
    last_signature: tuple | None = None
    attempts: set = field(default_factory=set)
    active: tuple | None = None
    until: float = 0.
    fault: str | None = None
    progress_at: float | None = None
    screened: list = field(default_factory=list)

    def reset_progress(self, pose):
        self.last_progress = tuple(pose)
        self.started = None
        self.attempts.clear()
        self.last_signature = None
        self.progress_at = None

    def progress(self, pose, now):
        if self.last_progress is None:
            self.last_progress = tuple(pose)
        if (math.dist(pose[:2], self.last_progress[:2]) >= .25
                or abs(wrap(pose[2]-self.last_progress[2])) >= .18):
            self.reset_progress(pose)
        if self.progress_at is None:
            self.progress_at = now

    @staticmethod
    def aim(strategy, pose, target):
        if strategy.plan is not None:
            path = strategy.plan.path_xy
            index = min(strategy.tracker.idx, len(path)-1)
            for point in path[index:]:
                if math.dist(pose[:2], point) >= .65:
                    target = point
                    break
        if math.dist(pose[:2], target) < .06:
            return 0.
        return float(wrap(math.atan2(target[1]-pose[1], target[0]-pose[0])-pose[2]))

    @staticmethod
    def candidates(error):
        desired = 1. if error >= 0 else -1.
        return [(0., .42*desired), (0., .24*desired), (.24, .30*desired),
                (.24, -.30*desired), (.22, 0.), (0., -.24*desired)]

    def choose(self, validator, pose, prop, command, now, dt, strategy, recovery, target, detail,
               traversal=None, *, probe_only=False):
        self.screened.clear()
        self.progress(pose, now)
        observed_v = float(prop.get("v", math.nan))
        observed_w = float(prop.get("yaw_rate", math.nan))
        observed_lat = float(prop.get("v_lat", math.nan))
        if not all(map(math.isfinite, (observed_v, observed_w, observed_lat, *command))):
            self.fault = "invalid_motion_estimate"
            return STOP, Sweep("invalid_motion"), "stop"
        if abs(observed_lat) > .18:
            return self.wait(now, Sweep("lateral_motion_outside_envelope"), "brake")
        if now-self.progress_at >= self.limit_s:
            self.fault = "departure_exhausted:no_measured_progress"
            return STOP, Sweep("no_measured_progress"), "stop"
        # Stationary commands never authorize coasting across an unscreened area.
        # Evaluate the current measured stop and the requested stop independently.
        current = (0. if abs(observed_v) < SETTLED_V else observed_v + math.copysign(.03, observed_v),
                   0. if abs(observed_w) < SETTLED_W else observed_w + math.copysign(.04, observed_w))
        retreating = recovery.state == "retreating"
        present = observed_sweep(validator, validator.rollout(pose, stop_controls(*current, dt), dt),
                                 detail=detail, traversal=traversal if retreating and current[0]<0 else None,
                                 now=now)
        if not present.ok:
            self.active = None
            return self.wait(now, present, "brake_current_motion")

        def check(move, duration=dt):
            if any(requested*measured < 0 for requested, measured in zip(move,current)):
                return Sweep("direction_change_requires_braking",command=move,duration_s=duration)
            v, w = (max((requested, measured), key=abs) for requested, measured in zip(move,current))
            controls = stop_controls(v, w, dt)
            if duration:
                controls = np.concatenate((np.tile(move, (math.ceil(duration/dt), 1)), controls))
            use_traversal = traversal if move[0]<0 else None
            path = validator.rollout(pose, controls, dt)
            screen = observed_sweep(validator, path, detail=detail, traversal=use_traversal, now=now)
            self.screened.append(dict(command=move, reason=screen.reason, cell=screen.cell,
                                      swept_pose=screen.pose, duration_s=duration, cells=screen.cells,
                                      modeled_controls=controls.tolist()))
            return replace(screen,command=move,duration_s=duration)

        if recovery.state in ("retreating", "replan", "failed"):
            self.active = None
            trial = rejected = check(command)
            if command != STOP:
                for scale in (1., .6, .35):
                    move = command if scale==1. else tuple(component*scale for component in command)
                    trial = rejected if scale==1. else check(move)
                    if trial.ok:
                        return move, trial, "checked_native_recovery" if scale==1. else "checked_recovery_cap"
                trial = rejected
            return self.wait(now, trial, "recovery_brake")
        if probe_only:
            self.active = None
        if self.active is not None:
            latched = self.active
            if now < self.until:
                trial = check(latched, self.until-now)
                if trial.ok:
                    return latched, trial, "checked_departure"
            self.active = None

        if command != STOP:
            rejected = None
            for scale in (1., .6, .35):
                candidate = (command[0]*scale, command[1]*scale)
                trial = check(candidate)
                if trial.ok:
                    return candidate, rejected or trial, "pass" if scale == 1. else "braking_speed_cap"
                rejected = rejected or trial
            if probe_only:
                return self.wait(now, rejected, "probe_sweep_veto")
        else:
            error = self.aim(strategy, pose, target)
            if getattr(strategy, "controller_stop_reason", None) == "rotation_unverified_or_blocked":
                yaw_rate = float(np.clip(2.*error, -strategy.tracker.w_max, strategy.tracker.w_max))
                trial = check((0.,yaw_rate),1.)
            else:
                trial = check((0.,math.copysign(.42,error))) if abs(error)>.65 else Sweep("tracker_hold")

        if abs(observed_v) > SETTLED_V or abs(observed_w) > SETTLED_W:
            return self.wait(now, trial, "brake_before_departure")
        signature = (trial.reason, trial.cell, trial.cells if not trial.ok else ())
        if signature != self.last_signature:
            self.last_signature = signature
            self.attempts.clear()

        error = self.aim(strategy, pose, target)
        deliberate_hold = (command == STOP and getattr(strategy,"hold",False)
                           and not getattr(strategy,"controller_stop_reason",None))
        if strategy.plan is not None and deliberate_hold:
            return self.wait(now, Sweep("policy_hold"), "respect_policy_hold")
        if strategy.plan is not None:
            choices = self.candidates(error)
            # Reverse alternatives follow a screened, previously driven corridor.
            path = recovery.choose_backtrack(pose)
            if path is not None and len(path)>1:
                slack = recovery.return_slack(pose,path,now)
                to = next((point for point in path[1:] if math.dist(point,pose[:2])>=.4),path[-1])
                rear_error = wrap(math.atan2(to[1]-pose[1],to[0]-pose[0])-pose[2]-math.pi)
                if slack is not None and slack >= 1.5 and abs(rear_error) <= .65:
                    choices.append((-.22,float(np.clip(rear_error,-.25,.25))))
            accepted = []
            for candidate in choices:
                if candidate in self.attempts or (abs(error) < .45 and candidate[0] == 0.):
                    continue
                selected = check(candidate, .5)
                if selected.ok:
                    v, w = candidate
                    # Compare projected heading and advance along the next route
                    # segment. Available visibility still comes from the sensor.
                    score = abs(wrap(error-.5*w))/math.pi - .5*v*math.cos(error)/.65
                    accepted.append((score, candidate))
                else:
                    self.attempts.add(candidate)
            if accepted:
                _, candidate = min(accepted)
                self.attempts.add(candidate)
                self.active, self.until = candidate, now+.5
                return candidate, trial, "checked_departure"
        # Replan once for a particular query state; repeat only after progress or
        # a change to the cells or reason that actually affected that query.
        replan_key = ("replan", signature)
        if replan_key not in self.attempts and now-self.last_replan >= 1.:
            self.attempts.add(replan_key)
            self.last_replan = now
            strategy.replan(pose, now, "observed_departure_replan")
        return self.wait(now, trial, "wait_for_observation")

    def wait(self, now, trial, action):
        if self.started is None:
            self.started = now
        if now-self.started >= self.limit_s:
            self.fault = "departure_exhausted:" + trial.reason
        return STOP, trial, action


class BodyContacts:
    """Classify loaded terrain contacts by the robot-side link index."""

    def __init__(self, wheels):
        self.wheels = frozenset(wheels)
        if len(self.wheels) != 4:
            raise ValueError("Combined Escape requires the four Husky wheel links")
        self.initial_contact = False
        self.active_ticks = 0
        self.body_links = set()

    def links(self, points):
        return {point[3] for point in points if point[3] not in self.wheels and point[9] > 0.}

    def record(self, points):
        active = self.links(points)
        self.active_ticks += bool(active)
        self.body_links.update(active)

    def summary(self):
        return dict(initial_contact=self.initial_contact, active_substeps=self.active_ticks,
                    robot_link_ids=sorted(self.body_links))


class BrakeEvidence:
    """Measure actual stopping on consecutive zero-command ticks."""

    def __init__(self):
        self.current = None
        self.completed = 0
        self.worst_excess_m = 0.
        self.first_excess = None

    def add(self, pre_pose, post_pose, prop, command, now, dt):
        if command != STOP:
            self.current = None
            return
        if self.current is None:
            speed = math.hypot(prop["v"],prop["v_lat"])+.03
            if speed < SETTLED_V:
                return
            self.current = dict(start=now-dt,bound_m=stopping_distance(speed),distance_m=0.)
        q = self.current
        q["distance_m"] += math.dist(pre_pose[:2],post_pose[:2])
        excess = q["distance_m"]-q["bound_m"]
        self.worst_excess_m = max(self.worst_excess_m,excess)
        if excess > 1e-6 and self.first_excess is None:
            self.first_excess = dict(q,observed_at_s=now,pose=post_pose)
        if abs(prop["v"]) < SETTLED_V and math.dist(pre_pose[:2],post_pose[:2])/dt < SETTLED_V:
            self.completed += 1
            self.current = None


class EscapeMission:
    """Runner adapter. Evaluation fields never feed back into action selection."""

    def __init__(self, route, directory=None, *, supervise=True, data=True, diagnostics=True,
                 probing=True, graded_mobility=False, out_and_back=False, reserve_recovery_from_leg=None):
        self.route = route
        self.directory = directory
        self.supervise = supervise
        self.graded_mobility = graded_mobility
        self.reserve_recovery_from_leg = reserve_recovery_from_leg
        self.out_and_back = out_and_back
        self.write_data = data
        self.write_diagnostics = diagnostics
        self.probe = Probe() if supervise and probing else None
        self.departure = Departure()
        self.trace = []
        self.diagnostics = []
        self.first_veto = None
        self.phase_vetoes = {}
        self.transitions = []
        self.last_query = {}
        self.staging_trials = set()
        self.motion_counts = Counter()
        self.stable_s = 0.
        self.braking = BrakeEvidence()
        self.traversal = None
        self.terminal_reason = None
        self.stop_deadline = None
        self.window_progress = None

    @property
    def preserve_return_reserve(self):
        return self.reserve_recovery_from_leg is not None and self.route.index+1 >= self.reserve_recovery_from_leg

    def begin(self, sim, pose, strategy):
        strategy.goal = np.array(self.route.target)
        if self.supervise:
            strategy.external_departure_supervisor = True
        if self.write_data:
            self.trace.append(self.row(sim, pose, 0., 0))

    def row(self, sim, pose, distance, tick):
        return dict(tick=tick, time_s=sim.time, x_m=pose[0], y_m=pose[1], yaw_rad=pose[2],
                    distance_m=distance, positive_work_j=sim.work.positive_j, executing_leg=self.route.index+1,
                    terminal=False)

    def bypass_window(self, pose, now, reason):
        if not self.route.sampling_window:
            return None
        transition = self.route.skip_window(now, reason)
        self.transitions.append(dict(event=transition, t=now, executing_leg=self.route.index+1,
                                     pose=pose, target=self.route.target))
        return self.route.target

    def window_failure(self, pose, now, strategy, map_updated):
        route = self.route
        if not route.sampling_window or getattr(strategy.plan, "kind", None)=="revert":
            self.window_progress = None
            return None
        target = route.target
        key = route.index, route.gate_index, route.entered
        distance = math.dist(pose[:2], target)
        new_target = self.window_progress is None or self.window_progress[0] != key
        if new_target:
            self.window_progress = (key, distance, now, now+12.+distance/.6)
        _, best, last_progress, deadline = self.window_progress
        if best-distance >= .2:
            best, last_progress = distance, now
            self.window_progress = (key, best, last_progress, deadline)
        if new_target or map_updated:
            from .feasibility import layers
            cell = strategy.belief.xy_to_ij(*target)
            physical, slope, exclusion = layers(strategy.belief)
            if exclusion[cell]:
                return "target_excluded_after_slip"
            if physical[cell] or slope[cell]:
                return "target_blocked_by_geometry"
        if strategy.plan is None:
            return "no_route_to_window"
        end = strategy.plan.path_xy[-1]
        usable = (route.gate.reached_exit(end,route.leg.direction) if route.entered else
                  route.gate.contains(end) and math.dist(end,target)<=APPROACH_RADIUS)
        if not usable:
            return "fallback_outside_window"
        if now-last_progress >= 8. or now >= deadline:
            return "window_no_progress" if now-last_progress >= 8. else "window_time_budget"
        return None

    def filter(self, belief, pose, prop, sim_time, dt, strategy, recovery, command):
        if not self.supervise:
            return command
        stop_time = self.stop_time(prop, dt)
        if self.terminal_reason is None:
            failure = strategy.navigation_failure
            if recovery.state == "failed":
                failure = "recovery_failed"
            elif sim_time+stop_time >= recovery.mission_horizon:
                failure = "timeout"
            elif sim_time+stop_time >= self.route.start_metrics[0]+self.route.leg_limit:
                failure = "leg_timeout"
            if failure:
                self.latch_stop(failure, sim_time, stop_time)
        if self.terminal_reason is not None:
            self.last_query = dict(reason="terminal_braking", cause=self.terminal_reason, final=STOP)
            return STOP
        lateral_speed = abs(prop.get("v_lat", 0.))+.03
        lateral_room = stopping_distance(lateral_speed,margin=0.) if math.isfinite(lateral_speed) else .12
        cfg = dict(strategy.cfg, footprint_margin_m=MARGIN_M + max(.12,lateral_room),
                   geometry_contract=True)
        validator = FootprintValidator(belief, cfg, include_exclusion=False)
        if self.traversal is None:
            self.traversal = TraversedFootprint(validator)
        level = max(abs(prop.get("pitch", math.inf)), abs(prop.get("roll", math.inf))) <= math.radians(12.)
        if recovery.state == "driving" and level and np.isfinite(pose).all():
            self.traversal.record(pose, sim_time)

        def screen_return(path):
            return self.checked_return(validator, pose, path, sim_time)

        if self.probe is not None:
            command = self.probe.apply(command, pose, prop, sim_time, recovery, strategy.cfg, dt,
                                       screen_return=screen_return)
            if self.probe.last == "probe_envelope_exceeded":
                self.departure.fault = self.probe.last
                self.last_query = dict(reason=self.probe.last, final=STOP)
                return STOP
            if self.probe.last in ("probe_yield", "probe_denied_reserve"):
                slack = self.probe.reserve(recovery, pose, sim_time, screen_return)
                if slack is not None and slack>=0.:
                    command = recovery.start(sim_time, pose)
                else:
                    self.latch_stop("probe_return_unavailable", sim_time, stop_time)
                    self.last_query = dict(reason=self.terminal_reason, probe=self.probe.last, final=STOP)
                    return STOP
            elif self.probe.last in ("probe_braking", "probe_finished", "probe_denied_stopping_room"):
                self.last_query = dict(reason=self.probe.last, final=STOP)
                return STOP
        probe_forward = self.probe is not None and self.probe.last == "probe_forward"
        selected, trial, action = self.departure.choose(
            validator, pose, prop, command, sim_time, dt, strategy, recovery, self.route.target,
            False, self.traversal, probe_only=probe_forward)
        if probe_forward:
            if selected[0] > 0:
                self.motion_counts["probe_forward_dispatched"] += 1
            else:
                self.probe.braking = True
                self.probe.end_reason = "probe_yield"
        self.last_query = dict(action=action, reason=trial.reason, cell=trial.cell, swept_pose=trial.pose,
                               proposed=command, final=selected,
                               probe=None if self.probe is None else self.probe.last)
        self.motion_counts["sweep:"+trial.reason] += 1
        self.motion_counts["action:"+action] += 1
        if action == "checked_departure" and not trial.ok:
            self.motion_counts["alternative_after:"+trial.reason] += 1
        phase = (self.route.index+1, recovery.state, recovery.retreats_started, trial.reason)
        if not trial.ok and self.write_diagnostics and phase not in self.phase_vetoes:
            snapshot = dict(time_s=sim_time, pose=pose, query=asdict(trial),
                            decision=self.last_query.copy(), proprio=dict(prop),
                            alternatives=list(self.departure.screened), dt=dt,
                            footprint=dict(half_length=validator.half_length, half_width=validator.half_width),
                            traversed_poses=list(self.traversal.poses) if recovery.state=="retreating" else [])
            self.phase_vetoes[phase] = snapshot
            if self.first_veto is None:
                self.first_veto = snapshot
        return selected

    def checked_return(self, validator, pose, path, now):
        """Recheck the driven reverse corridor with its headings and padding."""
        start = tuple(pose)
        segments = []
        for end in path[1:]:
            segment = motion_samples(start[:2], end, start[2], reverse=True)
            segments.append(segment)
            start = segment[-1]
        return bool(segments) and observed_sweep(
            validator, np.concatenate(segments), traversal=self.traversal, now=now).ok

    @staticmethod
    def stop_time(prop, dt):
        speed = math.hypot(prop.get("v", 0.), prop.get("v_lat", 0.))
        rate = abs(prop.get("yaw_rate", 0.))
        if not math.isfinite(speed+rate):
            return REACTION_S + 2./BRAKE_MPS2 + .5 + dt
        return REACTION_S + max((speed+.03)/BRAKE_MPS2, (rate+.04)/ANGULAR_BRAKE_RPS2) + .5 + dt

    def latch_stop(self, reason, now, duration):
        self.terminal_reason = reason
        self.stop_deadline = now+duration

    def stage_arrival(self, belief, pose, now, strategy, recovery):
        route = self.route
        if (self.out_and_back or not self.supervise or route.gate is not None or route.staging is not None
                or route.index >= len(route.legs)-1 or recovery.state != "driving"
                or math.dist(pose[:2], route.leg.target) > 5.):
            return
        current = belief.xy_to_ij(*pose[:2])
        key = route.index, current
        if key in self.staging_trials:
            return
        self.staging_trials.add(key)
        from .feasibility import admissible
        from .planner import plan_many
        endpoint = np.asarray(route.leg.target)
        nxt = route.legs[route.index+1]
        next_target = nxt.gates[0].target(nxt.direction, False) if nxt.gates else nxt.target
        cfg = dict(strategy.cfg, footprint_margin_m=MARGIN_M+.12)
        validator = FootprintValidator(belief, cfg, include_exclusion=False)
        targets = []
        for offset in ((0.,0.),(0.,.5),(0.,-.5),(-.5,0.),(.5,0.)):
            target = endpoint + offset
            cell = belief.xy_to_ij(*target)
            target = np.asarray(belief.ij_to_xy(*cell))
            if math.dist(target, endpoint) >= 1.5 or (target[0],target[1]) in targets:
                continue
            targets.append(tuple(target))
        ranked = []
        plans = plan_many(belief, pose[:2], targets, lam=strategy.lam_plan,
                          t_now=now, allow_start_exit=True)
        for target, plan in zip(targets, plans):
            if not admissible(belief, plan, pose, target, allow_start_exit=True).ok or len(plan.path_xy)<2:
                continue
            dx, dy = plan.path_xy[-1] - plan.path_xy[-2]
            inbound_yaw = math.atan2(dy, dx)
            target_yaw = math.atan2(next_target[1]-target[1],next_target[0]-target[0])
            lead = np.array(target) + .35*np.array([math.cos(target_yaw), math.sin(target_yaw)])
            samples = motion_samples(target,lead,inbound_yaw)
            # Occupation of a future staging pose cannot establish new observations.
            iy, ix, _, inside = validator._indices(samples[:1])
            if not validator.observed[iy[inside],ix[inside]].all() or not observed_sweep(validator,samples).ok:
                continue
            ranked.append((float(plan.cost), abs(float(wrap(target_yaw-inbound_yaw))), target, plan))
        if ranked:
            _, _, target, plan = min(ranked, key=lambda item: item[:3])
            if strategy.retarget(pose, now, target, plan=plan):
                route.staging = target
                self.transitions.append(dict(event="staging_selected",t=now,executing_leg=route.index+1,
                                             pose=pose,target=target))
            else:
                strategy.retarget(pose, now, route.leg.target)

    def post_step(self, sim, pose, pre_pose, prop, command, selected, dist, tick, hazard, critical, strategy,
                  recovery, fail, map_updated):
        stopped = math.dist(pre_pose[:2],pose[:2]) <= .007 and abs(wrap(pose[2]-pre_pose[2])) <= .012
        self.stable_s = self.stable_s+sim.control_dt if stopped and command == STOP else 0.
        self.braking.add(pre_pose,pose,prop,command,sim.time,sim.control_dt)
        if self.write_data:
            self.trace.append(self.row(sim, pose, dist, tick))
        current = getattr(strategy, "monitor", None)
        if self.write_diagnostics:
            self.diagnostics.append(dict(tick=tick, leg=self.route.index+1, pre_t=sim.time-sim.control_dt,
                post_t=sim.time, pre_pose=pre_pose, post_pose=pose, fresh_scan=map_updated, plan_id=strategy.plan_version,
                proprio=dict(prop), proposed=selected, accepted=command, query=self.last_query.copy(),
                monitor=None if current is None else dict(current.last), retreat=recovery.snapshot(),
                critical_causes=dict(zip(("soft","rock","slope"),critical)), hazard=bool(hazard),
                body_contact_substeps=sim.body_contacts.active_ticks))
        failure = fail or strategy.navigation_failure or ("recovery_failed" if recovery.state == "failed" else None)
        if sim.body_contacts.active_ticks and self.route.optional_windows:
            return "body_collision"
        if (failure == "controller_blocked" and fail is None and recovery.state == "driving"
                and self.route.sampling_window):
            target = self.bypass_window(pose, sim.time, failure)
            strategy.navigation_failure = None
            strategy.retarget(pose, sim.time, target)
            return None
        if failure and (not self.supervise or fail not in (None, "stuck")):
            return failure
        if sim.body_contacts.active_ticks and self.supervise:
            return "body_collision"
        if self.braking.first_excess is not None and self.supervise:
            return "braking_envelope_exceeded"
        failure = failure or self.departure.fault
        if self.supervise and failure and self.terminal_reason is None:
            self.latch_stop(failure, sim.time, self.stop_time(prop, sim.control_dt))
        if self.terminal_reason is not None:
            if self.stable_s >= .5-1e-7:
                return self.terminal_reason
            if sim.time >= self.stop_deadline-1e-7:
                return "stop_unconfirmed:"+self.terminal_reason
            return None
        # The geometric gate state can advance only when no physical retreat
        # has control and no active failure took precedence.
        if (self.supervise or self.out_and_back) and recovery.state != "driving":
            return None
        metrics = (sim.time, dist, sim.work.positive_j, sim.hazard_time, sim.violations)
        transition = self.route.advance(pose, metrics)
        if transition is None:
            reason = self.window_failure(pose, sim.time, strategy, map_updated)
            if reason is not None:
                target = self.bypass_window(pose, sim.time, reason)
                strategy.retarget(pose, sim.time, target)
            return None
        completed_leg = self.route.index if transition == "next_leg" else self.route.index+1
        self.transitions.append(dict(event=transition, t=sim.time, executing_leg=completed_leg,
                                     pose=pose, target=self.route.target))
        if transition in ("leg_timeout","gate_evidence_missing"):
            if self.supervise:
                self.latch_stop(transition, sim.time, self.stop_time(prop, sim.control_dt))
                return None
            return transition
        if transition != "complete":
            self.departure.reset_progress(pose)
            self.departure.active = None
            if self.out_and_back and transition == "next_leg":
                recovery.begin_leg()
                recovery.preserve_return_reserve = self.preserve_return_reserve
            strategy.retarget(pose, sim.time, self.route.target)
        return None

    def finish(self, sim, result, terrain):
        if not self.route.done:
            self.route.record_leg((sim.time,result["distance"],sim.work.positive_j,sim.hazard_time,sim.violations),
                                  complete=False)
        profile = self.route.samples
        qualified = { (s["iy"],s["ix"]) for s in profile if s["qualified_forward"] }
        softness = np.array([terrain.soft[cell] for cell in qualified])
        coverage = dict(firm=int((softness==0).sum()), low=int(((softness>0)&(softness<=.5)).sum()),
                        moderate=int(((softness>.5)&(softness<=.85)).sum()), critical=int((softness>.85).sum()))
        result["combined_escape"] = dict(
            completed_legs=sum(x["complete"] for x in self.route.leg_reports),
            total_legs=len(self.route.legs), passed_gates=len(self.route.passed),
            required_gates=sum(len(x.gates) for x in self.route.legs), gates=self.route.passed,
            legs=self.route.leg_reports, transitions=self.transitions,
            body_contacts=sim.body_contacts.summary(), qualified_cells=len(qualified), softness_cells=coverage,
            motion_counts=dict(self.motion_counts), stable_stop_s=self.stable_s,
            braking=dict(completed=self.braking.completed,worst_excess_m=self.braking.worst_excess_m,
                         first_excess=self.braking.first_excess),
            probe_attempts=0 if self.probe is None else len(self.probe.attempts),
            success=bool(self.route.done and result["safe_success"] and not sim.body_contacts.active_ticks
                         and not sim.body_contacts.initial_contact and sim.time <= result["horizon_s"]+1e-8))
        if self.route.optional_windows:
            result["combined_escape"].update(optional_windows=True, skipped_windows=self.route.skipped)
        if self.directory is None:
            return
        if self.trace:
            self.trace[-1]["terminal"] = True
            filename = "pose_work.csv" if self.out_and_back else "pose_work.csv.gz"
            self.write_csv(filename, self.trace)
        if self.write_data and profile:
            self.write_csv("contact_profile.csv.gz", profile)
        if self.write_diagnostics:
            with gzip.open(self.directory/"diagnostics.jsonl.gz","wt",encoding="utf-8") as f:
                for row in self.diagnostics:
                    f.write(json.dumps(to_jsonable(row), allow_nan=False)+"\n")
            snapshot = dict(first_veto=self.first_veto,
                            phase_vetoes=[dict(leg=leg, phase=phase, retreat=retreat, **row)
                                          for (leg, phase, retreat, _), row in self.phase_vetoes.items()],
                            terminal=self.diagnostics[-1] if self.diagnostics else None)
            (self.directory/"departure_snapshots.json").write_text(json.dumps(to_jsonable(snapshot),indent=2)+"\n")

    def write_csv(self, name, rows):
        opener = gzip.open if name.endswith(".gz") else open
        with opener(self.directory/name, "wt", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
