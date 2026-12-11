"""
Episode loop: sensors -> belief -> decision policy -> tracker -> physics, with logging.
"""
from __future__ import annotations

import math
from copy import deepcopy
import time

import numpy as np

from . import terrain as tr
from . import mapping as mp
from . import strategies as st
from .sim import OffroadSim
from .mobility import MobilityRecovery
from .instrumentation import timer_start, timer_end, span, timed, paused
from . import actionlog as al
from .native_output import capture_episode
from .contracts import STACK_VERSION, METRIC_VERSION


@capture_episode
@timed("runner.episode")
def run_episode(kind="soft_field", seed=0, strategy="omr", cfg=None, max_time=160.0,
                frame_cb=None, frame_every=5, verbose=False, with_texture=None, *,
                terrain_override=None, sensor_seed=None, diagnostics=False,
                progress_cb=None, progress_interval_s=1.0,fast_reads=True,
                sample_cb=None, initial_contacts=None, escape=None):
    """Run an episode with the repaired profile by default, closing on errors.

    Returns (result, log, terrain). Optional injected terrain and sensor seed permit
    physical-world pairing without changing the historic scenario generators.
    """
    from .configuration import load
    cfg = load() if cfg is None else deepcopy(cfg)
    t0_wall = time.perf_counter()
    if progress_cb is not None:
        progress_cb(dict(stage="initializing", simulation_s=0.0, horizon_s=max_time,
                         wall_s=0.0, real_time_factor=0.0))
    terrain = tr.make_terrain(kind, seed) if terrain_override is None else terrain_override
    if with_texture is None:
        with_texture=bool(getattr(frame_cb,"requires_texture",False))
    with span("runner.simulator_initialization"):
        extra={}
        if cfg.get("terrain_contact_mode","center")!="center":
            extra["terrain_contact_mode"]=cfg["terrain_contact_mode"]
        if escape is not None:
            extra["record_body_contacts"] = True
            if escape.route.optional_windows:
                extra["relative_stuck_speed"] = True
        sim = OffroadSim(terrain, seed=seed if sensor_seed is None else sensor_seed, with_texture=with_texture,
                         energy_model=cfg.get("energy_model"),**extra)
    try:
        return _run_episode_impl(sim, terrain, strategy, cfg, max_time, frame_cb, frame_every,
                                 verbose, t0_wall, diagnostics, kind, seed, progress_cb, progress_interval_s,fast_reads,
                                 sample_cb, initial_contacts, escape)
    finally:
        with span("runner.simulator_teardown"):
            sim.close()


def _run_episode_impl(sim, terrain, strategy, cfg, max_time, frame_cb, frame_every,
                       verbose, t0_wall, diagnostics, kind, seed, progress_cb=None, progress_interval_s=1.0,fast_reads=True,
                       sample_cb=None, initial_contacts=None, escape=None):
    """Drain the identical stepping engine used by bounded learning sessions."""
    engine = _episode_steps(sim, terrain, strategy, cfg, max_time, frame_cb, frame_every,
                            verbose, t0_wall, diagnostics, kind, seed, progress_cb, progress_interval_s, fast_reads,
                            sample_cb, initial_contacts, escape)
    try:
        while True:
            try:
                next(engine)
            except StopIteration as finished:
                return finished.value
    finally:
        engine.close()


def _episode_steps(sim, terrain, strategy, cfg, max_time, frame_cb, frame_every,
                   verbose, t0_wall, diagnostics, kind, seed, progress_cb=None, progress_interval_s=1.0, fast_reads=True,
                   sample_cb=None, initial_contacts=None, escape=None):
    # Evaluator-only truth masks: the terrain is fixed, so build them once.
    truth_hazard = terrain.hazard.copy()
    truth_lethal = terrain.lethal.copy()
    from .terrain import SOFT_LETHAL, SLOPE_LETHAL_DEG
    truth_rock = getattr(terrain,"rock",np.zeros_like(truth_lethal))
    from .snapshots import current
    capture = current()
    critical = dict(soft=0, rock=0, slope=0, overlap=0, union=0)
    belief = mp.BeliefMap(terrain.N, terrain.res, v_max=cfg.get("v_max", 2.0), cfg=cfg,
                         prior_soft=cfg.get("prior_soft", 0.15), prior_strength=cfg.get("prior_strength", 2.0),
                         soft_prior_level=cfg.get("soft_prior_level", 0.75),
                         prior_slope_deg=cfg.get("prior_slope_deg", 6.0), prior_slope_std=cfg.get("prior_slope_std", 12.0))
    belief.fast_path_checks=fast_reads
    if cfg.get("information_mode", "normal") == "readonly_terrain":
        from .truth import TerrainTruthMap
        belief = TerrainTruthMap(terrain, v_max=cfg.get("v_max", 2.), cfg=cfg)
        belief.fast_path_checks = fast_reads
    belief.diagnostics=diagnostics
    if initial_contacts is not None:
        from .profiling import world_identity
        initial_contacts.apply(belief, world_identity(terrain))
    strat = st.make(strategy, belief, terrain.goal, cfg)
    strat.control_dt = sim.control_dt
    strat.diagnostics = diagnostics
    recovery = MobilityRecovery(belief, strat.cfg,
                                escape_graded=escape is not None and escape.graded_mobility,
                                preserve_return_reserve=escape is not None and escape.preserve_return_reserve)
    recovery.mission_horizon = max_time
    legacy_tracker = cfg.get("tracker", "legacy")=="legacy"
    local_turns = legacy_tracker and cfg.get("turn_unknown_policy")=="nearfield_prior"
    forecast_mode = cfg.get("mobility_forecast", "off")
    forecast = forecast_validator = None
    if forecast_mode != "off":
        from .prediction import MobilityForecast
        forecast = MobilityForecast(forecast_mode, cfg.get("mobility_forecast_model", "full_interactions"))
        if forecast_mode in ("deliberate", "combined") and isinstance(strat, st.OMR):
            strat.mobility_forecast = forecast
        if forecast_mode in ("speed_cap", "probe", "matched_cap", "combined"):
            from .control import RegulatedTracker
            forecast_validator = RegulatedTracker(belief, strat.cfg)
    from .executive import ExecutionGuard
    guard=ExecutionGuard(belief,cfg) if cfg.get("bounded_execution",False) and not (escape and escape.supervise) else None
    if recovery.enabled and cfg.get("feasibility_mode","legacy") != "checked":
        raise ValueError("Mobility recovery requires checked feasibility mode")
    strat.mobility_recovery = recovery
    goal = np.array(terrain.goal)
    action_log=al.get_logger()
    if action_log is not None:action_log.set_clock(sim.time,None,"init")
    next_progress = 0.0

    def emit(stage, force=False, **extra):
        nonlocal next_progress
        if progress_cb is None:
            return
        wall = time.perf_counter() - t0_wall
        if not force and wall < next_progress:
            return
        next_progress = wall + progress_interval_s
        progress_cb(dict(stage=stage, simulation_s=sim.time, horizon_s=max_time,
                         wall_s=wall, real_time_factor=sim.time / max(wall, 1e-9),
                         mobility_state=recovery.state if recovery.enabled else "disabled", **extra))

    # first look around before planning
    emit("initial_sensing", True)
    pts, origin = sim.lidar()
    if capture is not None:capture.observe_lidar(pts,origin,sim.time,belief)
    belief.update_lidar(pts, origin)
    if getattr(belief,"adaptive",None) is not None:
        belief.begin_observation(sim.time)
        belief.update_semantic(*sim.semantic_obs(pts, origin),origin=origin,time_s=sim.time)
    else:
        belief.update_semantic(*sim.semantic_obs(pts, origin))
    if escape is not None and escape.supervise:
        close_points, close_origin = sim.nearfield_lidar()
        belief.update_lidar(close_points, close_origin)
    pose = sim.state()
    if hasattr(strat, "prefill"):
        strat.prefill(terrain)
    elif cfg.get("information_mode", "normal") == "initial_truth":
        st.Oracle.prefill(strat, terrain)
    emit("initial_planning", True)
    if escape is not None:
        escape.begin(sim, pose, strat)
    with belief.read_cycle(fast_reads):
        if escape is None or not (escape.supervise and sim.body_contacts.initial_contact):
            strat.reset(pose, sim.time)

    log = dict(t=[], x=[], y=[], yaw=[], v=[], slip=[], soft_gt=[], slope_gt=[], z_map=[], z_slip=[], z_att=[],
               S_map=[], S_slip=[], S_att=[], event=[], plan_id=[], J=[], hazard=[])
    if diagnostics:
        log["diagnostics"] = []
    traversed = [pose[:2]]
    result = dict(kind=kind, seed=seed, strategy=strategy, success=False, failure=None, time=0.0,
                  distance=0.0, n_replans=0, n_reverts=0, n_alarms=0, hazard_time=0.0, violations=0,
                  max_roll=0.0, max_soft=0.0, first_hazard_t=None, first_action_t=None, wall=0.0,
                  action_time_semantics="first_post_initial_commit", plan_id_semantics="commit_version",
                  events=[], decisions=[])
    plan_id = 0
    k = 0
    dist = 0.0
    last_patch_xy = (1e9, 1e9)
    stall_timer, recovery_left, n_recoveries = 0.0, 0.0, 0
    xy_prev = np.array(pose[:2])
    last_xy = np.array(pose[:2])
    sim.set_cmd(0.0, 0.0)
    previous_command = (0.0, 0.0)
    previous_override = None
    hold_since = None
    if escape is not None and escape.supervise and sim.body_contacts.initial_contact:
        result["failure"] = "body_contact_at_initialization"
    horizon_margin = 1e-8 if escape is not None else 0.
    while sim.time+horizon_margin < max_time and result["failure"] is None:
        cycle_start = timer_start(tick=k, simulation_s=sim.time, budget_s=sim.control_dt)
        pre_t = sim.time
        if action_log is not None:
            action_log.set_clock(pre_t,k,"tick")
            action_log.event("tick_start","runner",lvl="T")
        pose = sim.state()
        strat._execution_pose = pose
        prop = sim.proprio()
        if getattr(belief,"adaptive",None) is not None or cfg.get("attitude_inference_mode")=="local":
            belief.begin_observation(sim.time,{**prop,"command_w":previous_command[1]})
        if not legacy_tracker:
            strat.tracker.observe(prop,previous_command,sim.control_dt,time_s=sim.time)
        elif local_turns and recovery.state=="driving":
            strat.tracker.observe_turn(prop,previous_command,sim.control_dt)
        map_updated = False
        if k % sim.lidar_every == 0:
            pts, origin = sim.lidar()
            if capture is not None:capture.observe_lidar(pts,origin,sim.time,belief)
            belief.update_lidar(pts, origin)
            if getattr(belief,"adaptive",None) is not None:
                belief.update_semantic(*sim.semantic_obs(pts, origin),origin=origin,time_s=sim.time)
            else:
                belief.update_semantic(*sim.semantic_obs(pts, origin))
            if k > 0 and escape is not None and escape.supervise:
                close_points, close_origin = sim.nearfield_lidar()
                belief.update_lidar(close_points, close_origin)
            map_updated = True
        if action_log is not None:
            action_log.event("scan","perception",lvl="T",fresh=map_updated)
        contact_version=getattr(getattr(belief,"adaptive",None),"version",None)
        from .contracts import qualified_slip
        contact_gate=(prop["v_wheel"]>.3 and (not cfg.get("contact_validity_gate",False)
                      or qualified_slip(prop,cfg.get("contact_max_yaw_rate",.35),cfg.get("contact_max_tilt_deg",12.))))
        if local_turns:
            contact_gate &= previous_command[0] > 0.
        profile_sample = None
        if sample_cb is not None:
            from .profiling import precontact_sample
            profile_sample = precontact_sample(belief, pose, prop, sim.time, contact_gate)
        if contact_gate:
            belief.update_proprio(pose[0], pose[1], prop["slip_ema"])
            if action_log is not None:
                action_log.event("contact_update","mapping",lvl="T",v_wheel=prop["v_wheel"],
                    slip_ema=prop["slip_ema"],soft_label=prop["slip_ema"]>cfg.get("slip_label_threshold",.25))
            # optional: give EVERY strategy the patch-scale belief revision on confirmed slip
            # (cfg patch_update="common"); default "monitor" = only the monitor triggers it
            if cfg.get("patch_update", "monitor") == "common" and prop["slip_ema"] > cfg.get("common_patch_slip_threshold", 0.3):
                if np.hypot(pose[0] - last_patch_xy[0], pose[1] - last_patch_xy[1]) > cfg.get("common_patch_min_move_m", 2.0):
                    from .monitor import inject_patch_evidence, patch_settings
                    inject_patch_evidence(belief, pose[0], pose[1], heading=pose[2], **patch_settings(cfg))
                    last_patch_xy = (pose[0], pose[1])
        if sample_cb is not None:
            profile_sample["native_contact_applied"] = int(contact_gate)
            sample_cb(profile_sample)
        if escape is not None:
            escape.route.observe(belief, pose, prop, sim.time, contact_gate, previous_command)
        # The external learner may change only the bounded preference settings.
        # Pause timing while it selects an action; sensing and native decision
        # work retain their original order within this same control cycle.
        try:
            with paused():
                yield dict(sim=sim, belief=belief, strategy=strat, recovery=recovery,
                           pose=pose, proprio=prop, result=result, log=log)
        except GeneratorExit:
            timer_end("runner.control_cycle", cycle_start, cancelled=True,
                      fresh_scan=map_updated, post_simulation_s=sim.time)
            raise
        belief.execution_pose=tuple(pose)
        # decision policy
        n_ev = len(strat.events)
        version_before = strat.plan_version
        d_before = strat.last_decision
        m_before = getattr(strat, "monitor", None)
        epoch_before = getattr(m_before, "commit_count", None)
        recovery_event_count = len(recovery.events)
        with belief.read_cycle(fast_reads):
            if escape is not None and map_updated:
                escape.stage_arrival(belief, pose, sim.time, strat, recovery)
            stopping = escape is not None and escape.terminal_reason is not None
            recovery_command = (0., 0.) if stopping else recovery.update(sim.time, pose, prop, previous_command)
            if cfg.get("mobility_reverse_checkpoint", False):
                recovery_command = recovery.reverse_checkpoint(sim.time, pose, previous_command,
                                                               recovery_command, strat)
            if forecast is not None:
                if recovery_command is None:
                    forecast.observe(sim.time, prop, previous_command)
                else:
                    forecast.reset()
            policy_called = recovery_command is None
            if policy_called:
                event = strat.step(sim.time, pose, prop, map_updated, np.array(traversed))
                v, w, idx = strat.command(pose)
            else:
                if m_before is not None:
                    m_before.begin_tick()
                if recovery.state == "replan" and not stopping:
                    if escape is not None and escape.route.sampling_window:
                        recovery.resume(sim.time, pose, strat,
                            bypass_window=lambda reason: escape.bypass_window(pose,sim.time,reason))
                    else:
                        recovery.resume(sim.time, pose, strat)
                v, w = recovery_command
                idx = strat.tracker.idx
                event = "mobility:" + recovery.state
        if action_log is not None:
            action_log.event("policy_tick","runner",lvl="T",called=policy_called,
                             mobility_state=recovery.state,plan_version=strat.plan_version)
            for event_time,recovery_event in recovery.events[recovery_event_count:]:
                action_log.event(recovery_event.split(":",1)[0],"safety",t=event_time,
                    event_reason=recovery_event,**recovery.snapshot())
        strat.events.extend(recovery.events[recovery_event_count:])
        plan_id=strat.plan_version
        if strat.plan_version>version_before and result["first_action_t"] is None:
            result["first_action_t"]=sim.time
        # Optional bounded supervisor-hold diagnostic. This detects a livelock;
        # it does not claim that ending an episode early improves navigation.
        held = policy_called and (getattr(strat,"hold",False) or strat.plan is None) and abs(v)+abs(w)<1e-10
        hold_since = (sim.time if hold_since is None else hold_since) if held else None
        hold_budget = cfg.get("hold_watchdog_s",0.)
        if hold_budget > 0 and hold_since is not None and sim.time-hold_since >= hold_budget:
            strat.navigation_failure = "supervisor_hold_exhausted"
        selected_v, selected_w = v, w
        override = None if policy_called else "measured_mobility_supervisor"
        # crest protocol (vehicle-level rule shared by every policy): while pitched more than 8 deg
        # the ground beyond the crest / at the foot of the slope is not visible, so creep
        if abs(math.degrees(prop["pitch"])) > 8.0 and v > 0.8:
            if cfg.get("tracker","legacy")!="legacy":
                w*=.8/v
            v = 0.8
            override = "pitch_cap"
        # stall recovery (vehicle-level, every policy): if the safety stop has held the vehicle for
        # more than 2 s (likely-lethal ground within braking distance, e.g. nose over a crest), back
        # up ~1.8 m along the heading (3 s at 0.6 m/s) so that the planner has room to turn around
        if cfg.get("feasibility_mode", "legacy") == "checked":
            # A stop remains a stop. The old blind reverse override has no
            # current reverse-corridor validation and is not used for calibration.
            stall_timer, recovery_left = 0.0, 0.0
        elif recovery_left > 0.0:
            v, w = -0.6, 0.0
            override = "shared_stall_reverse"
            recovery_left -= sim.control_dt
        elif v == 0.0 and np.linalg.norm(xy_prev - goal) > 2.0:
            stall_timer += sim.control_dt
            if stall_timer > 2.0:
                recovery_left, stall_timer = 3.0, 0.0
                n_recoveries += 1
                strat.events.append((sim.time, "stall_recovery"))
        else:
            stall_timer = 0.0
        if recovery.value("mobility_response", "legacy")=="graded":
            limited=recovery.limit_command(v,w)
            if limited!=(v,w):
                override="mobility_caution_cap" if override is None else override+"+mobility_caution_cap"
            v,w=limited
        if (forecast_validator is not None and policy_called and strat.plan is not None
                and strat.plan.kind == "forward" and not getattr(strat, "hold", False)):
            candidate = forecast.speed_limit((v, w), now=sim.time, pose=pose,
                                             strategy=strat, recovery=recovery)
            if candidate != (v, w):
                forecast_validator.observe(prop, previous_command, sim.control_dt, time_s=sim.time)
                if candidate == (0., 0.) or forecast_validator.command_safe(pose, candidate):
                    v, w = candidate
                    override = "mobility_forecast_speed_cap" if v else "mobility_probe_yield"
                else:
                    forecast.probe = None
        elif forecast_validator is not None:
            forecast.probe = None
        if policy_called and cfg.get("tracker","legacy")!="legacy" and (v,w)!=(selected_v,selected_w):
            if not strat.tracker.command_safe(pose,(v,w)):
                v,w=0.,0.
                strat.controller_stop_reason="override_footprint_blocked"
                strat.tracker.last_stop_reason="override_footprint_blocked"
                override=(override or "executive_override")+":blocked"
        if guard is not None:
            v,w=guard.filter(sim.time,pose,(v,w),strat,recovery)
            if guard.failure:strat.navigation_failure=guard.failure
            if guard.reason:override=guard.reason
        if escape is not None:
            with belief.read_cycle(fast_reads):
                v, w = escape.filter(belief, pose, prop, sim.time, sim.control_dt, strat, recovery, (v,w))
        if hasattr(strat,"acknowledge_command"):
            strat.acknowledge_command(v,w,pose=pose)
        sim.set_cmd(v, w)
        if action_log is not None:
            if override != previous_override:
                action_log.event("override_transition","safety",lvl="E",previous=previous_override,
                    reason=override,v=v,w=w,pose=pose)
            previous_override=override
            action_log.event("tracker","tracker",lvl="T",called=policy_called,
                v=float(selected_v) if policy_called else None,w=float(selected_w) if policy_called else None,idx=idx,
                stop_reason=getattr(strat,"controller_stop_reason",None) if policy_called else None)
            if override is not None:
                action_log.event("override","safety",lvl="T",type=override,
                                 v_before=selected_v,v_after=v,w_after=w)
            action_log.event("cmd","safety",lvl="T",v=v,w=w)
        previous_command = (v, w)
        fail = sim.step()
        # bookkeeping
        post_pose=sim.state()
        xy = np.array(post_pose[:2])
        xy_prev = xy
        dist += float(np.linalg.norm(xy - last_xy)); last_xy = xy
        if np.linalg.norm(xy - np.array(traversed[-1])) > 0.25:
            traversed.append(tuple(xy))
        iy, ix = terrain.xy_to_ij(xy[0], xy[1])
        soft_gt = float(terrain.soft[iy, ix]); haz = bool(truth_hazard[iy, ix])
        causes = (soft_gt > SOFT_LETHAL, bool(truth_rock[iy, ix]), float(terrain.slope_deg[iy, ix]) > SLOPE_LETHAL_DEG)
        for name, present in zip(("soft", "rock", "slope"), causes):
            critical[name] += int(present)
        critical["overlap"] += int(sum(causes) > 1)
        critical["union"] += int(any(causes))
        if capture is not None:
            tick = dict(pre_t=pre_t, post_t=sim.time, pre_pose=list(pose), post_pose=list(post_pose),
                        proprio=prop, selected_command=[selected_v, selected_w], final_command=[v,w],
                        critical_causes=dict(zip(("soft","rock","slope"), causes)))
            if any(causes):capture.capture("first_critical", belief, strat, recovery, **tick)
            # Overwrite one bounded terminal slot; no growing map history.
            terminal = (fail or recovery.state == "failed" or getattr(strat,"navigation_failure",None)
                        or sim.time >= max_time or (critical["union"]>0 and np.linalg.norm(xy-goal)<1.5))
            if terminal:capture.capture("terminal", belief, strat, recovery, **tick)
        result["max_soft"] = max(result["max_soft"], soft_gt)
        if action_log is not None:
            action_log.event("step","sim",lvl="T",x=float(xy[0]),y=float(xy[1]),yaw=float(post_pose[2]),
                t_post=sim.time,plan_kind="mobility_return" if recovery.state=="retreating" else getattr(strat.plan,"kind",None),
                mobility_state=recovery.state,slip_ema=prop["slip_ema"],proprio_t=pre_t,
                eval=dict(soft=soft_gt,hazard=haz,lethal=bool(truth_lethal[iy,ix]),
                          rock=bool(terrain.rock[iy,ix]),slope_deg=float(terrain.slope_deg[iy,ix])))
        if haz and result["first_hazard_t"] is None:
            result["first_hazard_t"] = sim.time
        m = getattr(strat, "monitor", None)
        last = m.last if m is not None else dict(z_map=0, z_slip=0, z_att=0, S_map=0, S_slip=0, S_att=0)
        d = strat.last_decision
        log["t"].append(sim.time); log["x"].append(xy[0]); log["y"].append(xy[1]); log["yaw"].append(pose[2])
        log["v"].append(prop["v"]); log["slip"].append(prop["slip_ema"]); log["soft_gt"].append(soft_gt)
        log["slope_gt"].append(float(terrain.slope_deg[iy, ix])); log["hazard"].append(haz)
        for key in ("z_map", "z_slip", "z_att", "S_map", "S_slip", "S_att"):
            log[key].append(float(last[key]))
        log["event"].append(event); log["plan_id"].append(plan_id)
        log["J"].append((d.J_cont, d.J_revise, d.J_revert) if d is not None else None)
        if diagnostics:
            new_decision = d is not None and d is not d_before
            row = dict(pre_t=pre_t, post_t=sim.time, pre_pose=list(pose), post_xy=xy.tolist(),post_pose=list(post_pose),
                       proprio=dict(prop), fresh_scan=map_updated, contact_gate=contact_gate,
                       contact_updated=(contact_gate and (contact_version is None or belief.adaptive.version!=contact_version)),
                       monitor_updated=dict(getattr(m, "updated_this_tick", {})),
                       raw_alarms=sorted(getattr(m, "raw_alarms", set())),
                       commitment_epoch_before=epoch_before,
                       commitment_epoch_after=getattr(m, "commit_count", None),
                       plan_version=strat.plan_version, event=event,
                       policy_called=policy_called, mobility=recovery.snapshot(),
                       path_screen=getattr(belief,"last_path_screen",None),path_screen_scope="last_query",
                       controller_stop_reason=getattr(strat,"controller_stop_reason",None),
                       controller_retry_count=getattr(strat,"controller_retry_count",0),
                       supervisor_hold_s=0. if hold_since is None else sim.time-hold_since,
                       events=[list(e) for e in strat.events[n_ev:]],
                       selected_command=[float(selected_v), float(selected_w)],
                       final_command=[float(v), float(w)], override=override,
                       residuals={key: float(last[key]) for key in ("z_map", "z_slip", "z_att")},
                       scores={key: float(last[key]) for key in ("S_map", "S_slip", "S_att")},
                       decision=(dict(action=d.action, J_cont=d.J_cont, J_revise=d.J_revise,
                                      J_revert=d.J_revert, detail=d.detail) if new_decision else None))
            log["diagnostics"].append(row)
            if forecast is not None:
                row["mobility_forecast"] = forecast.snapshot()
            if getattr(belief,"adaptive",None) is not None:
                row["traction_evidence"]=belief.adaptive.snapshot()
                row["contact_qualified"]=belief.adaptive.contact_qualified()
                if belief.hypotheses is not None:
                    row["traction_hypotheses"]=belief.hypotheses.snapshot()
            if cfg.get("tracker","legacy")!="legacy":
                row["trajectory_control"]=dict(strat.tracker.diagnostic)
        if frame_cb is not None and k % frame_every == 0:
            frame_cb(sim, belief, strat, log, k)
        k += 1
        timer_end("runner.control_cycle", cycle_start, fresh_scan=map_updated,
                  policy_called=policy_called, event=event, mobility_state=recovery.state,
                  physics_substeps=getattr(sim,"sub",None), post_simulation_s=sim.time)
        emit("running", goal_distance_m=float(np.linalg.norm(xy-strat.goal if escape is not None else xy-goal)),
             event=event, speed_m_s=float(prop["v"]), slip=float(prop["slip_ema"]))
        if escape is not None:
            with belief.read_cycle(fast_reads):
                reason = escape.post_step(sim, post_pose, pose, prop, (v,w), (selected_v,selected_w),
                                          dist, k, haz, causes, strat, recovery, fail, map_updated)
            if reason or escape.route.done:
                result["failure"] = reason
                result["success"] = escape.route.done and reason is None
                break
            continue
        if fail and cfg.get("feasibility_mode", "legacy") == "checked":
            result["failure"] = fail
            break
        if recovery.state == "failed":
            result["failure"] = "recovery_failed"
            break
        if getattr(strat,"navigation_failure",None):
            result["failure"]=strat.navigation_failure
            break
        if np.linalg.norm(xy - goal) < 1.5:
            result["success"] = True
            break
        if fail:
            result["failure"] = fail
            break
        if verbose and k % 50 == 0:
            print(f"t={sim.time:5.1f} xy=({xy[0]:6.1f},{xy[1]:6.1f}) v={prop['v']:.2f} slip={prop['slip_ema']:.2f} "
                  f"soft={soft_gt:.2f} S=({last['S_map']:.1f},{last['S_slip']:.1f},{last['S_att']:.1f}) ev={event}")
    if not result["success"] and result["failure"] is None:
        terminal = None if escape is None else escape.terminal_reason
        result["failure"] = "timeout" if terminal is None else "stop_unconfirmed:"+terminal
    result.update(time=sim.time, distance=dist, n_replans=strat.n_replans, n_reverts=strat.n_reverts, n_recoveries=n_recoveries,
                  n_alarms=strat.n_alarms, hazard_time=sim.hazard_time, violations=sim.violations,
                  max_roll=sim.max_roll, wall=time.perf_counter() - t0_wall, events=list(strat.events),
                  mobility=recovery.snapshot(), n_mobility_returns=recovery.retreats_started,
                  n_mobility_returns_completed=recovery.retreats_completed)
    stage1=cfg.get("route_contract")=="layered" or cfg.get("mobility_avoidance_mode")=="core_plus_soft"
    if stage1 or cfg.get("evidence_mode","legacy")!="legacy" or cfg.get("tracker","legacy")!="legacy" or cfg.get("objective_mode","legacy")!="legacy":
        result["experimental_stack"]=dict(version="traction-control-20261117-v1",evidence_mode=cfg.get("evidence_mode","legacy"),
            tracker=cfg.get("tracker","legacy"),objective_mode=cfg.get("objective_mode","legacy"),
            native_qualified=False)
        if stage1:
            result["experimental_stack"].update(version="stage1-20261124",route_contract=cfg.get("route_contract","reference"),
                mobility_avoidance_mode=cfg.get("mobility_avoidance_mode","legacy"))
        if getattr(belief,"adaptive",None) is not None:
            result["experimental_stack"]["evidence"]=belief.adaptive.snapshot()
            if belief.hypotheses is not None:
                result["experimental_stack"]["hypotheses"]=belief.hypotheses.snapshot()
    if cfg.get("terrain_contact_mode")=="wheels":
        result["wheel_contact_max_soft"]=sim.max_contact_soft
    # Passive derived metrics do not alter terminal checks or evaluator limits.
    result.update(stack_version=STACK_VERSION, metric_version=METRIC_VERSION,
                  information_mode=("readonly_terrain" if cfg.get("information_mode") == "readonly_terrain"
                                    else "initial_truth" if hasattr(strat, "prefill") or cfg.get("information_mode") == "initial_truth"
                                    else "normal"),
                  safe_success=bool(result["success"] and result["violations"] == 0),
                  horizon_s=max_time, control_dt_s=sim.control_dt)
    result["capped_mission_time_s"] = min(result["time"], max_time) if result["safe_success"] else max_time
    result["critical_causes"] = critical
    result["decisions"] = [e for e in strat.events if e[1].startswith("decide")]
    result["controller_replan_attempts"]=getattr(strat,"controller_replans_total",0)
    result["controller_stop_reason"]=getattr(strat,"controller_stop_reason",None)
    result["retreat_contacts"]=list(recovery.contacts)
    result["mechanisms"]=dict(belief.mechanism_counts)
    result["mechanisms"]["global_severity_tail"]=belief.p_level_above(.85)
    if guard is not None:result["execution_status"]=guard.snapshot()
    if forecast is not None:
        result["mobility_forecast"] = forecast.snapshot()
    result["energy"] = sim.work.summary(dist, sim.mass) if hasattr(sim, "work") else None
    result["repairs"] = dict(goal_region_fallbacks=int(getattr(belief, "goal_region_fallbacks", 0)),
                             hold_retries=len(getattr(strat, "hold_retry_events", [])),
                             hold_retry_events=list(getattr(strat, "hold_retry_events", [])))
    actions = [e[1].rsplit(":", 1)[-1] for e in strat.events if e[1].startswith("decide:")]
    result["activity"] = dict(decisions=len(actions), continue_decisions=actions.count("continue"),
                              revise_decisions=actions.count("revise"), return_selections=actions.count("revert"),
                              hold_decisions=actions.count("hold"),
                              return_to_forward_transitions=sum(e[1] == "alt_forward" for e in strat.events),
                              committed_plan_versions=strat.plan_version)
    if escape is not None:
        escape.finish(sim, result, terrain)
    emit("done", True, success=result["success"], failure=result["failure"])
    if action_log is not None:
        action_log.event("goal" if result["success"] else "timeout" if result["failure"]=="timeout" else "failure",
                         "evaluator",t=sim.time,t_post=sim.time,type=result["failure"],
                         violations=result["violations"])
        action_log.close(**result)
    return result, log, terrain


class EpisodeSession:
    """Own one simulator while exposing the native predecision boundaries.

    A session has exactly the same sensors, evidence writes, policy, recovery,
    terminal checks and logs as run_episode. It must be closed by its caller.
    """
    def __init__(self, terrain, *, seed=0, strategy="omr", cfg=None, horizon_s=160., diagnostics=False):
        from .configuration import load
        from .native_output import episode_output
        self.cfg = load() if cfg is None else deepcopy(cfg)
        self.sim = self.engine = self._output = None
        self.frame = self.terminal_frame = self.outcome = None
        self.done = False
        try:
            self._output = episode_output()
            self._output.__enter__()
            with span("runner.simulator_initialization"):
                extra={}
                if self.cfg.get("terrain_contact_mode","center")!="center":
                    extra["terrain_contact_mode"]=self.cfg["terrain_contact_mode"]
                self.sim = OffroadSim(terrain, seed=seed, with_texture=False,
                                      energy_model=self.cfg.get("energy_model"),**extra)
            self.engine = _episode_steps(self.sim, terrain, strategy, self.cfg, horizon_s, None, 5, False,
                                         time.perf_counter(), diagnostics, terrain.name, terrain.seed)
            self.frame = next(self.engine)
        except BaseException:
            self.close()
            raise

    def tick(self):
        if self.done or self.engine is None:
            raise RuntimeError("Episode has terminated or is closed")
        try:
            self.frame = next(self.engine)
        except StopIteration as finished:
            # Only the learner consumes this post-termination observation. It
            # cannot affect the physical trajectory or native mission logs.
            try:
                self.terminal_frame = {**self.frame, "pose": self.sim.state(), "proprio": self.sim.proprio()}
                self.done = True
                self.outcome = finished.value
                self.frame = None
            except BaseException:
                self.close()
                raise
        except BaseException:
            self.close()
            raise
        return self.frame

    def close(self):
        try:
            if self.engine is not None:
                self.engine.close()
                self.engine = None
        finally:
            try:
                if self.sim is not None:
                    with span("runner.simulator_teardown"):
                        self.sim.close()
                    self.sim = None
            finally:
                if self._output is not None:
                    self._output.__exit__(None, None, None)
                    self._output = None

    def __enter__(self):
        return self

    def __exit__(self, *exception):
        self.close()
