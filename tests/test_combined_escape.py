import csv
import gzip
import importlib.util
import json
import math
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from contextlib import nullcontext
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

from omr.combined_escape import (REPLAY, cases, distance_ticks, heterogeneous_sweep_case, manifest,
                                 navigation_control, offline_checks, out_and_back_case, package,
                                 plot_case, result_gate, sweep_plot_events)
from omr.control import FootprintValidator, make_tracker
from omr.escape import (BRAKE_MPS2, REACTION_S, BodyContacts, BrakeEvidence, ContinuousRoute, Departure,
                        EscapeMission, Gate, Leg, Probe, STOP, TraversedFootprint, eight_legs, observed_sweep,
                        stop_controls, stopping_distance)
from omr.mapping import BeliefMap
from omr.mobility import MobilityRecovery
from omr.terrain import Terrain
from omr.terrain_experiments import make


def prop(**values):
    defaults = dict(v=.52, v_wheel=.61, yaw_rate=0., pitch=0., roll=0., v_lat=0.,
                    slip=.3, slip_ema=.3, slip_valid=True, slip_age_s=0.)
    return {**defaults, **values}


def known_grid(n=41, res=.25):
    zeros = np.zeros((n,n))
    raw = np.zeros((n,n),bool)
    b = SimpleNamespace(N=n,res=res,cfg={"route_contract":"layered"},n_obs=np.ones((n,n)),
                         slope_conf=zeros.copy(),p_geometry_slope=lambda:zeros,
                         p_lethal_slope=lambda:zeros,measured_obstacles=lambda:raw)
    return b,raw


class SweepTests(unittest.TestCase):
    def test_normal_turn_allows_local_unknown_and_preserves_geometry_veto(self):
        cfg = dict(route_contract="layered", checked_turns="on", turn_unknown_policy="nearfield_prior")
        belief = BeliefMap(41, .5, cfg=cfg)
        pose = (0., 0., 0.)
        path = np.array([(0., y) for y in np.arange(0.,-4.5,-.5)])
        tracker = make_tracker(belief, cfg)
        tracker.observe_turn(prop(v=0.), STOP, .1)
        self.assertEqual(tracker.step(pose,path,belief)[:2], (0., -1.3))

        blocked = np.zeros((belief.N,belief.N), bool)
        blocked[belief.xy_to_ij(0.,-1.)] = True
        with patch.object(belief, "measured_obstacles", return_value=blocked):
            self.assertEqual(tracker.step(pose,path,belief)[:2], STOP)

        tracker.observe_turn(prop(v=0., roll=math.radians(10.)), STOP, .1)
        self.assertEqual(tracker.step(pose,path,belief)[:2], STOP)
        tracker.observe_turn(prop(v=0.), STOP, .1)
        belief.cfg["turn_unknown_policy"] = "observed"
        self.assertEqual(tracker.step(pose,path,belief)[:2], STOP)

    def test_stalled_pivot_stays_stopped_across_replan_until_motion(self):
        cfg = dict(route_contract="layered", checked_turns="on", turn_unknown_policy="nearfield_prior")
        belief = BeliefMap(41, .5, cfg=cfg)
        tracker = make_tracker(belief, cfg)
        pose = (0., 0., 0.)
        path = np.array([(0., y) for y in np.arange(0.,-4.5,-.5)])
        for _ in range(10):
            tracker.observe_turn(prop(v=0., yaw_rate=-.4), (0., -1.3), .1)
        self.assertEqual(tracker.step(pose,path,belief)[:2], (0., -1.3))
        for _ in range(10):
            tracker.observe_turn(prop(v=0.), (0., -1.3), .1)
        self.assertEqual(tracker.step(pose,path,belief)[:2], STOP)
        self.assertEqual(tracker.last_stop_reason, "turn_no_progress")
        tracker.reset()
        tracker.observe_turn(prop(v=0.), STOP, .1)
        self.assertEqual(tracker.step(pose,path,belief)[:2], STOP)
        tracker.observe_turn(prop(v=.3), (.5, 0.), .1)
        self.assertEqual(tracker.step(pose,path,belief)[:2], (0., -1.3))

    def test_braking_bound_is_monotone_and_discrete_tail_overapproximates(self):
        for v in (.24,.6,1.2,2.):
            expected = v*REACTION_S+v*v/(2*BRAKE_MPS2)
            self.assertAlmostEqual(stopping_distance(v,margin=0.),expected)
            travel=float(stop_controls(v,.4,.1)[:,0].sum()*.1)
            self.assertGreaterEqual(travel+1e-8,expected)
            self.assertLessEqual(travel,expected+v*.105)
        self.assertAlmostEqual(stopping_distance(-.6),stopping_distance(.6))

    def test_observed_blocked_edge_and_initial_footprint_exception(self):
        b, raw = known_grid()
        validator=FootprintValidator(b,dict(footprint_margin_m=0.))
        path=validator.rollout((0.,0.,0.),np.tile([.45,.25],(20,1)),.1)
        self.assertTrue(observed_sweep(validator,path).ok)
        start = observed_sweep(validator,[(0,0,0)],detail=True)
        start_cells = {(y,x) for y,x,_,_ in start.cells}
        detail = observed_sweep(validator,path,detail=True)
        cell=next((y,x) for y,x,_,_ in detail.cells if (y,x) not in start_cells)
        b.n_obs[cell]=0
        validator.refresh()
        result=observed_sweep(validator,path)
        self.assertEqual((result.reason,result.cell),("unobserved",cell))
        raw[cell]=True
        validator.refresh()
        self.assertEqual(observed_sweep(validator,path).reason,"blocked")
        self.assertEqual(observed_sweep(validator,[(4.9,0,0)]).reason,"out_of_bounds")
        b.n_obs.fill(0)
        raw.fill(False)
        validator.refresh()
        self.assertTrue(observed_sweep(validator,[(0,0,0)]).ok)

    def test_unseen_corridor_uses_only_allowed_motion_then_bounds_wait(self):
        b, _ = known_grid()
        validator=FootprintValidator(b,dict(footprint_margin_m=0.))
        plan=SimpleNamespace(path_xy=np.array([[0.,0.],[2.,0.]]))
        replans=[]
        strategy=SimpleNamespace(plan=plan,tracker=SimpleNamespace(idx=0),
                                 replan=lambda *x: replans.append(x))
        recovery=SimpleNamespace(state="driving",choose_backtrack=lambda p:None)
        d=Departure(limit_s=1.)
        b.n_obs.fill(0)
        validator.refresh()
        for now in (0.,.5,1.05):
            command, check, reason = d.choose(validator,(0.,0.,0.),prop(v=0.),
                                  (1.,0.),now,.1,strategy,recovery,(2.,0.),False)
            self.assertEqual(command,STOP)
        self.assertLessEqual(len(replans),1)
        self.assertIsNotNone(d.fault)
        b.n_obs.fill(1)
        validator.refresh()
        result,_,_ = Departure().choose(validator,(0.,0.,0.),prop(v=0.),
                             (1.,0.),1.1,.1,strategy,recovery,(2.,0.),False)
        self.assertEqual(result,(1.,0.))

    def test_probe_veto_cannot_dispatch_a_latched_departure(self):
        b, _ = known_grid()
        b.n_obs.fill(0)
        validator = FootprintValidator(b, dict(footprint_margin_m=0.))
        strategy = SimpleNamespace()
        recovery = SimpleNamespace(state="driving")
        departure = Departure(active=(0., .24), until=2.)
        command, query, action = departure.choose(validator, (0., 0., 0.), prop(v=0.),
            (.5, 0.), 1., .1, strategy, recovery, (2., 0.), False, probe_only=True)
        self.assertEqual((command, query.reason, action), (STOP, "unobserved", "probe_sweep_veto"))
        self.assertIsNone(departure.active)

    def test_checked_escape_when_full_pivot_is_blocked(self):
        bank=list(cases())
        proof=offline_checks(bank)["4"]
        self.assertEqual(proof["pivot_rejection"]["reason"],"blocked")
        self.assertTrue(proof["arc_with_braking_clear"])

    def test_verified_reverse_coverage_expires_and_never_masks_current_obstacle(self):
        b, rocks = known_grid()
        validator = FootprintValidator(b, dict(footprint_margin_m=.0))
        poses = np.column_stack((np.linspace(.8, 0., 17), np.zeros((17, 2))))
        cell = (20, 19)
        b.n_obs[cell] = 0
        validator.refresh()
        history = TraversedFootprint(validator)
        for x in np.linspace(-.5, 1., 31):
            for y in (-.15, .15):
                history.record((x, y, 0.), 1.)
        self.assertEqual(observed_sweep(validator, poses).reason, "unobserved")
        self.assertTrue(observed_sweep(validator, poses, traversal=history, now=2.).ok)
        self.assertEqual(observed_sweep(validator, poses, traversal=history, now=42.).reason, "unobserved")
        rocks[cell] = True
        validator.refresh()
        self.assertEqual(observed_sweep(validator, poses, traversal=history, now=2.).reason, "blocked")

    def test_partial_cell_does_not_certify_wider_reverse_tail(self):
        b, _ = known_grid()
        validator = FootprintValidator(b, dict(footprint_margin_m=.20))
        poses = np.column_stack((np.linspace(.8, 0., 17), np.zeros((17, 2))))
        b.n_obs[22,18] = 0
        validator.refresh()
        history = TraversedFootprint(validator)
        for x in np.linspace(-.5, 1., 31):
            history.record((x, 0., 0.), 1.)
        self.assertEqual(observed_sweep(validator, poses, traversal=history, now=2.).reason, "unobserved")


class RouteTests(unittest.TestCase):
    def test_optional_window_exit_is_logged_once_and_navigation_continues(self):
        gate = Gate(5.5,-7.5,1.25,.7)
        route = ContinuousRoute((Leg((24.,-7.5),1,(gate,)),), optional_windows=True)
        self.assertEqual(route.advance((4.5,-7.5,0.),(1.,1.,1.,0.,0)),"gate_entry")
        route.cells.add((65,90))
        self.assertEqual(route.advance((5.05,-8.21,0.),(2.,2.,2.,0.,0)),"gate_skipped")
        self.assertEqual(route.target,(24.,-7.5))
        self.assertEqual(route.skipped[0]["reason"],"left_window")
        self.assertEqual(route.skipped[0]["cells"],[(65,90)])
        self.assertEqual(route.passed,[])
        self.assertEqual(route.advance((24.,-7.5,0.),(3.,3.,3.,0.,0)),"complete")

    def test_window_watch_skips_fallback_and_unproductive_turning(self):
        gate = Gate(5.5,-7.5,1.25,.7)
        route = ContinuousRoute((Leg((24.,-7.5),1,(gate,)),), optional_windows=True)
        mission = EscapeMission(route,supervise=False)
        belief = BeliefMap(81,.5,cfg={"route_contract":"layered"})
        strategy = SimpleNamespace(belief=belief,plan=SimpleNamespace(kind="forward",
            path_xy=np.array([(3.,-7.5),(5.,-8.5)])))
        self.assertEqual(mission.window_failure((3.,-7.5,0.),0.,strategy,True),"fallback_outside_window")
        strategy.plan.path_xy[-1] = (4.5,-7.5)
        self.assertIsNone(mission.window_failure((3.,-7.5,0.),1.,strategy,False))
        self.assertEqual(mission.window_failure((3.,-7.5,1.),8.,strategy,False),"window_no_progress")

    def test_sweep_requires_departure_edge_alignment_before_credit(self):
        gate = Gate(0., -5., 1.25, .7)
        route = ContinuousRoute((Leg((10., -5.), 1, (gate,)),), approaches=((-10., -5.),))
        self.assertEqual(route.target, (-10., -5.))
        self.assertIsNone(route.advance((-1., -5., 0.), (1., 1., 1., 0., 0)))
        self.assertFalse(route.entered)
        self.assertEqual(route.advance((-10., -5., 0.), (2., 2., 2., 0., 0)), "lane_start")
        self.assertEqual(route.target, gate.target(1, False))
        self.assertEqual(route.advance((-1., -5., 0.), (3., 3., 3., 0., 0)), "gate_entry")

    def test_eight_leg_targets_advance_only_on_ordered_position_and_contact(self):
        route=ContinuousRoute(eight_legs((-25.,0.),(25.,17.)))
        belief=BeliefMap(161,.5,cfg={})
        elapsed=0.
        def tick(x,y, expected):
            nonlocal elapsed
            elapsed+=.5
            pose=(x,y,0. if route.leg.direction==1 else math.pi)
            route.observe(belief,pose,prop(),elapsed,True,(.5,0.))
            metrics=(elapsed,elapsed*.5,elapsed*10,0.,0)
            self.assertEqual(route.advance(pose,metrics),expected)

        for i in range(8):
            direction=route.leg.direction
            self.assertEqual(direction,1 if i%2==0 else -1)
            for gate in route.leg.gates:
                x,y=gate.target(direction,False)
                tick(x,y,"gate_entry")
                for dx in (-.9,-.4,.2,.8):
                    tick(gate.x+dx*direction,gate.y,None)
                tick(gate.x+1.6*direction,gate.y,"gate_passed")
            tick(*route.leg.target,"complete" if i==7 else "next_leg")
        self.assertTrue(route.done)
        self.assertEqual(len(route.passed),16)
        self.assertEqual(len(route.leg_reports),8)
        self.assertAlmostEqual(sum(r["positive_work_j"] for r in route.leg_reports),10*elapsed)

    def test_momentum_reverse_and_outside_window_cannot_be_combined(self):
        route=ContinuousRoute((Leg((3.,0.),1,(Gate(0.,0.,1.,1.),)),))
        belief=BeliefMap(161,.5,cfg={})
        self.assertEqual(route.advance((-.75,0,0),(1,0,0,0,0)),"gate_entry")
        route.observe(belief,(-.75,0.,0.),prop(),1.,True,(.5,0.))
        route.observe(belief,(-.25,0.,0.),prop(),2.,True,(-.5,0.))
        self.assertEqual(route.cells,set())
        route.observe(belief,(.25,0.,0.),prop(),3.,True,(.5,0.))
        self.assertEqual(len(route.cells),1)
        self.assertEqual(route.advance((.30,1.8,0),(3,0,0,0,0)),"gate_reapproach")
        self.assertEqual(route.cells,set())
        self.assertFalse(route.done)


class ProbeTests(unittest.TestCase):
    @staticmethod
    def recovery(slack):
        return SimpleNamespace(state="driving",choose_backtrack=lambda p:[p[:2],(-1.,0.)],
                               return_slack=lambda *args:slack)

    def test_admission_and_margin_check_precede_any_capped_command(self):
        probe=Probe()
        self.assertEqual(probe.apply((1.,0),(0,0,0),prop(),0.,self.recovery(2.),{},.1),STOP)
        self.assertEqual(probe.last,"probe_denied_reserve")
        self.assertFalse(probe.attempts)
        self.assertEqual(probe.apply((1.,0),(0,0,0),prop(v=.9),0.,self.recovery(5.),{},.1),STOP)
        self.assertEqual(probe.last,"probe_denied_stopping_room")
        self.assertFalse(probe.attempts)
        move = probe.apply((1.,0),(0,0,0),prop(),0.,self.recovery(5.),{},.1)
        self.assertAlmostEqual(move[0], .57)
        self.assertAlmostEqual(move[1], 0.)
        self.assertEqual(probe.apply((1.,0),(.12,0,0),prop(slip_ema=.55),.2,self.recovery(5.),{},.1),STOP)
        self.assertEqual(probe.last,"probe_braking")
        self.assertEqual(probe.apply((1.,0),(.22,0,0),prop(v=0.,v_wheel=.02),.4,self.recovery(5.),{},.1),STOP)
        self.assertEqual(probe.last,"probe_yield")

    def test_improving_probe_stops_before_limits_then_finishes(self):
        probe=Probe()
        rec=self.recovery(5.)
        probe.apply((1.,0),(0,0,0),prop(),0.,rec,{},.1)
        self.assertEqual(probe.apply((1.,0),(.28,0,0),prop(slip_ema=.21),.5,rec,{},.1),STOP)
        self.assertEqual(probe.last,"probe_braking")
        probe.apply((1.,0),(.32,0,0),prop(v=0.,v_wheel=0.),.7,rec,{},.1)
        self.assertEqual(probe.last,"probe_finished")
        self.assertIsNone(probe.start)

    def test_modeled_time_reserve_cannot_override_missing_return_geometry(self):
        probe = Probe()
        recovery = self.recovery(5.)
        denied = probe.apply((1., 0.), (0., 0., 0.), prop(), 0., recovery, {}, .1,
                             screen_return=lambda path: False)
        self.assertEqual(denied, STOP)
        self.assertEqual(probe.last, "probe_denied_reserve")
        self.assertFalse(probe.attempts)
        probe.apply((1., 0.), (0., 0., 0.), prop(), .1, recovery, {}, .1,
                    screen_return=lambda path: True)
        denied = probe.apply((1., 0.), (.05, 0., 0.), prop(), .2, recovery, {}, .1,
                             screen_return=lambda path: False)
        self.assertEqual(denied, STOP)
        self.assertEqual(probe.last, "probe_braking")


class GradedRecoveryTests(unittest.TestCase):
    def test_completed_retreat_replans_past_the_failed_sampling_window(self):
        case = heterogeneous_sweep_case(list(cases()))
        route = ContinuousRoute(case["legs"], approaches=case["approaches"], optional_windows=True)
        route.approach_reached, route.gate_index, route.entered = True, 1, True
        self.assertEqual(route.target,(6.5,-7.5))
        world = case["terrain"]
        belief = BeliefMap(world.N,world.res,cfg=case["cfg"])
        belief.remember_failed_departure((5.8501,-6.9016,.04975),34.,True)
        anchor = (2.94175,-7.70664,0.)
        strategy = SimpleNamespace(belief=belief,plan=None,retarget=lambda p,t,goal: goal==(24.,-7.5))
        mission = EscapeMission(route,supervise=False)
        self.assertEqual(mission.window_failure(anchor,42.1,strategy,True),"target_excluded_after_slip")
        recovery = MobilityRecovery(belief,case["cfg"],escape_graded=True)
        recovery.state = "replan"
        self.assertTrue(recovery.resume(42.1,anchor,strategy,
            bypass_window=lambda reason: mission.bypass_window(anchor,42.1,reason)))
        self.assertEqual(route.target,(24.,-7.5))
        self.assertEqual(route.skipped[0]["target"],(6.5,-7.5))
        self.assertEqual(recovery.state,"driving")
        self.assertTrue(belief.failed_exclusion[belief.xy_to_ij(6.5,-7.5)])

    def test_caution_caps_speed_and_only_severe_warning_requests_retreat(self):
        cfg = dict(mobility_guard=True, mobility_avoidance_mode="core_plus_soft",
                   mobility_warning_s=.2, mobility_forward_settle_s=.2)
        belief = BeliefMap(41, .5, cfg=cfg)
        recovery = MobilityRecovery(belief, cfg, escape_graded=True)
        pose = (0., 0., 0.)
        command = (.8, .08)
        with patch.object(recovery, "start", return_value=(-.4, 0.)) as retreat:
            for now in (1., 1.1, 1.2, 1.3):
                self.assertIsNone(recovery.update(now, pose, prop(v=.4, slip_ema=.45), command))
            retreat.assert_not_called()
            self.assertFalse(belief.mobility_exclusion.any())
            self.assertAlmostEqual(recovery.limit_command(*command)[0], .6)
            self.assertEqual(recovery.update(1.4, pose, prop(v=.2, slip_ema=.7), command), (-.4, 0.))
            retreat.assert_called_once_with(1.4, pose)

    def test_out_and_back_renews_budget_without_erasing_return_count(self):
        cfg = dict(mobility_guard=True, mobility_avoidance_mode="core_plus_soft")
        recovery = MobilityRecovery(BeliefMap(41, .5, cfg=cfg), cfg)
        recovery.retreats_started = 3
        recovery.begin_leg()
        with patch.object(recovery, "choose_backtrack", return_value=None) as anchor:
            recovery.start(1., (0., 0., 0.))
            anchor.assert_called_once()
            self.assertEqual(recovery.reason, "no_recent_firm_anchor")
            self.assertEqual(recovery.retreats_started, 3)

    def test_moderate_slip_triggers_checked_return_before_firm_anchor_is_lost(self):
        cfg = dict(mobility_guard=True, mobility_avoidance_mode="core_plus_soft",
                   mobility_extent_penalty_s_m=2., mobility_avoid_forward_m=4.,
                   mobility_avoid_lateral_m=2., mobility_backoff_m=1.5)
        belief = BeliefMap(81,.5,cfg=cfg)
        recovery = MobilityRecovery(belief,cfg,escape_graded=True,preserve_return_reserve=True)
        recovery.remember(1.,(0.,0.,0.),prop(v=.7, slip_ema=.05))
        for i in range(1,13):
            xy = (i*.5, 0., 0.)
            measured = prop(v=.55,v_wheel=1.2,slip_ema=.39,yaw_rate=.6 if i==6 else 0.)
            self.assertIsNone(recovery.update(1.+i*.5,xy,measured,(.6,0.)))
        for now in (7.1,7.2,7.3,7.4,7.5,7.6,7.7,7.8,7.9,8.):
            command = recovery.update(now,(6.,0.,0.),prop(v=.55,v_wheel=1.2,slip_ema=.39),(1.,0.))
        self.assertLess(command[0],0.)
        self.assertEqual(recovery.reason,"return_reserve_low")
        self.assertEqual(recovery.diagnostic["reserve_at_return"]["distance_m"],6.)
        np.testing.assert_array_equal(recovery.anchor,(0.,0.))
        self.assertEqual(belief.mobility_extent[belief.xy_to_ij(3.5,0.)],2.)
        self.assertFalse(belief.mobility_exclusion[belief.xy_to_ij(3.5,0.)])
        self.assertFalse(belief.mobility_extent[belief.xy_to_ij(0.,0.)])

    def test_early_return_keeps_caution_if_no_checked_escape_is_available(self):
        cfg = dict(mobility_guard=True)
        recovery = MobilityRecovery(BeliefMap(81,.5,cfg=cfg),cfg,preserve_return_reserve=True)
        recovery.caution_active = True
        with patch.object(recovery, "choose_backtrack", return_value=np.array(((6.,0.),(0.,0.)))), \
             patch.object(recovery, "geometry_clear", return_value=False):
            self.assertIsNone(recovery.start(8.,(6.,0.,0.),reserve=dict(distance_m=6.,firm_time_s=1.)))
        self.assertTrue(recovery.caution_active)
        self.assertEqual(recovery.state,"driving")
        self.assertFalse(recovery.contacts)

    def test_repeated_site_and_leg_limits_still_stop_retries(self):
        cfg = dict(mobility_guard=True)
        recovery = MobilityRecovery(BeliefMap(81,.5,cfg=cfg),cfg,preserve_return_reserve=True)
        recovery.retreats_started = 3
        recovery.contacts = [dict(xy=(x,0.)) for x in (0.,.5,1.)]
        self.assertFalse(recovery.return_budget_available((1.5,0.,0.)))
        self.assertTrue(recovery.return_budget_available((6.,0.,0.)))
        recovery.retreats_started = 8
        self.assertFalse(recovery.return_budget_available((12.,0.,0.)))
        recovery.begin_leg()
        self.assertTrue(recovery.return_budget_available((1.5,0.,0.)))

class EvidenceTests(unittest.TestCase):
    def test_local_detours_narrow_the_finite_cost_without_weakening_exclusion(self):
        bank = list(cases())
        reference = heterogeneous_sweep_case(bank)
        variant = heterogeneous_sweep_case(bank,local_detours=True)
        controls = {k for k in reference["cfg"] if variant["cfg"][k]!=reference["cfg"][k]}
        self.assertEqual(controls,{"mobility_avoid_forward_m","mobility_avoid_lateral_m",
                                   "mobility_extent_penalty_s_m","mobility_backoff_m",
                                   "mobility_anchor_fallback_m","mobility_retreat_slip"})
        for key in ("sensor_seed","legs","approaches","horizon_s"):
            self.assertEqual(reference[key],variant[key])
        maps=[]
        for case in (reference,variant):
            cfg = case["cfg"]
            belief = BeliefMap(161,.5,cfg=cfg)
            recovery = MobilityRecovery(belief,cfg,escape_graded=True)
            recovery.last_proprio=prop(slip_ema=.66)
            recovery.avoidance((5.85,-6.90,.05),emergency=True)
            belief.remember_failed_departure((5.85,-6.90,.05),34.,True)
            maps.append(belief)
        broad,local=maps
        np.testing.assert_array_equal(broad.mobility_exclusion,local.mobility_exclusion)
        np.testing.assert_array_equal(broad.failed_exclusion,local.failed_exclusion)
        np.testing.assert_array_equal(broad.failed_cost,local.failed_cost)
        self.assertEqual(local.mobility_extent.max(),2.)
        self.assertLess(np.count_nonzero(local.mobility_extent),np.count_nonzero(broad.mobility_extent))

    def test_both_maps_use_the_short_retreat_without_moving_the_endpoints(self):
        bank = list(cases())
        baseline = out_and_back_case(bank,"combined")
        heterogeneous = heterogeneous_sweep_case(bank,local_detours=True)
        combined = out_and_back_case(bank,"combined",local_detours=True)
        self.assertEqual(combined["legs"],baseline["legs"])
        self.assertEqual(combined["sensor_seed"],baseline["sensor_seed"])
        self.assertTrue(all(not leg.gates for leg in combined["legs"]))
        self.assertFalse(combined["supervise"] or combined["probing"])
        self.assertTrue(combined["optional_windows"] and combined["graded_mobility"])
        self.assertEqual(combined["cfg"],heterogeneous["cfg"])
        cfg = combined["cfg"]
        belief = BeliefMap(81,.5,cfg=cfg)
        recovery = MobilityRecovery(belief,cfg,escape_graded=True)
        self.assertEqual(recovery.value("mobility_retreat_slip",None),.60)
        for i in range(9):
            recovery.remember(float(i),(i*.5,0.,0.),prop(v=.5,slip_ema=.05))
        path = recovery.choose_backtrack((4.,0.,0.))
        np.testing.assert_allclose(path[-1],(2.5,0.))
        self.assertTrue(recovery.geometry_clear((4.,0.,0.),path))
        recovery.history = [sample for sample in recovery.history if sample["xy"][0]>=3.]
        np.testing.assert_allclose(recovery.choose_backtrack((4.,0.,0.))[-1],(3.,0.))
        self.assertEqual(recovery.diagnostic["anchor_search"]["selection"],"shorter_firm_fallback")

    def test_plot_ids_distinguish_retreats_policy_revisions_and_mission_events(self):
        events = [(2.,"mobility_warning"),(2.,"mobility_retreat"),(3.,"revise"),
                  (6.,"decide:slip:continue"),(7.,"mobility_retreat")]
        transitions = [dict(t=5.,event="next_leg"),dict(t=7.,event="gate_skipped")]
        self.assertEqual(list(sweep_plot_events(events,transitions)),
                         [(2.,"R","R1"),(3.,"P","P1"),(5.,"T","T1"),
                          (7.,"B","B1"),(7.,"R","R2")])

    def test_sweep_has_alternating_full_width_passes_and_sand_windows(self):
        case = heterogeneous_sweep_case(list(cases()))
        world = case["terrain"]
        original = make("heterogeneous", 314159)
        np.testing.assert_array_equal(world.soft, original.soft)
        np.testing.assert_array_equal(world.hidden, world.soft > 0.)
        x, y = world.world_grid()
        for i,(start,leg) in enumerate(zip(case["approaches"],case["legs"])):
            self.assertEqual((start[0],leg.target[0]), (-24.,24.) if i%2==0 else (24.,-24.))
            self.assertEqual(start[1],leg.gates[0].y)
            self.assertEqual(leg.target[1],leg.gates[-1].y)
            self.assertEqual(start[1]>0., i%2==1)
            for gate in leg.gates:
                inside = (abs(x-gate.x)<=gate.half_x)&(abs(y-gate.y)<=gate.half_y)
                self.assertGreaterEqual((world.soft[inside]>0.).sum(), 2)
                self.assertFalse(world.lethal[inside].any())
        self.assertEqual(sum(len(leg.gates) for leg in case["legs"]), 6)
        self.assertEqual(case["legs"][2].gates[0].y, -2.)
        self.assertEqual(case["cfg"]["turn_unknown_policy"], "nearfield_prior")
        self.assertTrue(case["graded_mobility"])
        self.assertFalse(case["supervise"] or case["probing"])
        outcome = {"combined_escape": dict(success=True,passed_gates=6,required_gates=6,
                   sand_windows_passed=5, body_contacts=dict(initial_contact=False))}
        self.assertEqual(result_gate(outcome,11),"gate_sand_missing")
        outcome["combined_escape"].update(optional_windows=True,completed_legs=4,total_legs=4)
        self.assertEqual(result_gate(outcome,11),"navigation_pass")
        outcome["combined_escape"]["sand_windows_passed"] = 6
        self.assertEqual(result_gate(outcome,11),"pass")

    def test_diagonals_keep_first_four_passes_and_stage_each_crossing(self):
        bank = list(cases())
        standard = heterogeneous_sweep_case(bank,local_detours=True)
        case = heterogeneous_sweep_case(bank,diagonals=True)
        self.assertEqual(case["cfg"],standard["cfg"])
        self.assertEqual(case["legs"][:4],standard["legs"])
        self.assertEqual(case["approaches"][:4],standard["approaches"])
        self.assertEqual(case["approaches"][4:],((-24.,9.75),(24.,16.)))
        self.assertEqual(case["legs"][4:],(Leg((24.,-6.75),1),Leg((-24.,-16.),-1)))
        route = ContinuousRoute(case["legs"],approaches=case["approaches"],optional_windows=True)
        mission = EscapeMission(route,reserve_recovery_from_leg=case["reserve_recovery_from_leg"])
        route.index = 3
        self.assertFalse(mission.preserve_return_reserve)
        route.index = 4
        self.assertTrue(mission.preserve_return_reserve)
        self.assertEqual(route.target,(-24.,9.75))
        self.assertEqual(route.advance((22.5,-6.75,0.),(0.,0.,0.,0.,0)),None)
        self.assertEqual(route.advance((-24.,9.75,0.),(0.,0.,0.,0.,0)),"lane_start")
        self.assertEqual(route.target,(24.,-6.75))
        self.assertEqual(route.advance((24.,-6.75,0.),(1.,0.,0.,0.,0)),"next_leg")
        self.assertEqual(route.target,(24.,16.))
        self.assertEqual(route.advance((24.,16.,0.),(2.,0.,0.,0.,0)),"lane_start")
        self.assertEqual(route.target,(-24.,-16.))

    def test_distance_ticks_follow_traveled_length_through_dwell_and_turn(self):
        xy = np.array(((0.,0.),(4.,0.),(4.,0.),(4.,16.),(14.,16.)))
        marks, positions, normals = distance_ticks(xy,np.array((0.,4.,4.,20.,30.)))
        np.testing.assert_array_equal(marks,(10.,20.,30.))
        np.testing.assert_allclose(positions,((4.,6.),(4.,16.),(14.,16.)))
        np.testing.assert_allclose(normals,((-1.,0.),(-1.,0.),(0.,1.)))

    def test_simple_cases_keep_endpoints_and_pair_hidden_outbound_with_navigation(self):
        bank = list(cases())
        firm = out_and_back_case(bank, "firm")
        hidden = out_and_back_case(bank, "combined")
        reference = navigation_control(bank[6])
        self.assertFalse(firm["terrain"].soft.any())
        for case in (firm, hidden):
            self.assertEqual([leg.target for leg in case["legs"]],
                             [case["terrain"].goal, case["terrain"].start[:2]])
            self.assertTrue(all(not leg.gates for leg in case["legs"]))
            self.assertFalse(case["probing"])
        for key in ("cfg", "sensor_seed", "supervise"):
            self.assertEqual(hidden[key], reference[key])

    def test_budget_exhaustion_while_moving_requires_observed_settling(self):
        mission = EscapeMission(ContinuousRoute((Leg((5., 0.), 1),)), data=False, diagnostics=False)
        strategy = SimpleNamespace(navigation_failure=None, monitor=None)
        recovery = SimpleNamespace(state="failed")
        sim = SimpleNamespace(time=0., control_dt=.1, body_contacts=BodyContacts([0, 1, 2, 3]))
        for tick in range(1, 7):
            sim.time = .1*tick
            pre = (0., 0., 0.) if tick==1 else (.0457, 0., 0.)
            pose = (.0457, 0., 0.)
            outcome = mission.post_step(sim, pose, pre, prop(v=.774 if tick==1 else 0.), STOP, STOP,
                                        .0457, tick, False, (False,False,False), strategy, recovery,
                                        None, False)
            self.assertEqual(outcome, "recovery_failed" if tick==6 else None)
        self.assertAlmostEqual(mission.stable_s, .5)

    def test_historical_gate_matches_live_and_serialized_events(self):
        outcome = json.loads((REPLAY/"scout_03_outcome.json").read_text())
        outcome["combined_escape"] = {}
        self.assertEqual(result_gate(outcome, 1), "historical_reproduced")
        outcome["events"] = [tuple(event) for event in outcome["events"]]
        self.assertEqual(result_gate(outcome, 1), "historical_reproduced")
        outcome["events"][-1] = (outcome["events"][-1][0], "different_stop_reason")
        self.assertEqual(result_gate(outcome, 1), "historical_divergence")

    def test_braking_evidence_records_bound_exceedance(self):
        brake=BrakeEvidence()
        brake.add((0.,0.,0.),(1.3,0.,0.),prop(v=.4),STOP,.1,.1)
        self.assertGreater(brake.worst_excess_m,0.)
        self.assertEqual(brake.first_excess["observed_at_s"],.1)

    def test_contact_classifier_distinguishes_wheel_and_body(self):
        monitor=BodyContacts([0,1,2,3])
        def contact(link, force):
            return (0,0,0,link,-1,0,0,0,0,force)
        monitor.record([contact(1,30.),contact(-1,0.)])
        self.assertEqual(monitor.active_ticks,0)
        monitor.record([contact(1,30.),contact(-1,7.),contact(-1,3.)])
        self.assertEqual(monitor.summary(),dict(initial_contact=False,active_substeps=1,robot_link_ids=[-1]))

    def test_frozen_bank_uses_same_historical_inputs_and_review_zip_is_exclusive(self):
        bank=list(cases())
        data=manifest(bank,True,True)
        self.assertEqual(data["id"],manifest(bank,True,True)["id"])
        self.assertNotEqual(data["id"],manifest(bank,False,True)["id"])
        for key in ("world_id","physical_sha256","cfg","sensor_seed","start","goal"):
            self.assertEqual(data["specs"][0][key],data["specs"][1][key])
        compare = manifest([navigation_control(bank[6])], True, True)["specs"][0]
        for key in ("world_id","physical_sha256","sensor_seed","start","goal"):
            self.assertEqual(compare[key], data["specs"][6][key])
        self.assertEqual(len(compare["legs"]),1)
        self.assertFalse(compare["supervise"])
        self.assertEqual(len(data["specs"][6]["legs"]),8)
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); run=root/"run"; run.mkdir()
            (run/"design.json").write_text(json.dumps(data))
            (run/"summary.json").write_text("{}")
            (run/"ignore.py").write_text("")
            z=root/"review.zip"
            package(run,z)
            with ZipFile(z) as f:
                self.assertEqual(set(f.namelist()),{"design.json","summary.json"})
            with self.assertRaises(FileExistsError):
                package(run,z)


class ScriptedSimulator:
    """Test fixture for the real stepping loop. No vehicle physics is inferred."""

    control_dt = .1
    lidar_every = 2
    sub = 12
    hazard_time = violations = max_roll = 0.
    mass = 1.

    def __init__(self):
        self.time = 0.
        self.x = 0.
        self.yaw = 0.
        self.work = SimpleNamespace(positive_j=0.)
        self.work.summary = lambda *a: {"positive_work_j":self.work.positive_j}
        self.body_contacts = BodyContacts([0,1,2,3])
        self.commands = []

    def state(self):
        return self.x, 0., self.yaw

    def lidar(self):
        return np.empty((0,3)), np.zeros(3)

    def semantic_obs(self,*args):
        return tuple(np.zeros(0) for _ in range(4))

    def proprio(self):
        return prop(v=.5)

    def set_cmd(self,v,w):
        self.commands.append((v,w))

    def step(self):
        v,w = self.commands[-1]
        self.x += self.control_dt*v
        self.yaw += self.control_dt*w
        self.time += self.control_dt
        self.work.positive_j += self.control_dt*abs(v)
        return None


class ScriptedStrategy:
    def __init__(self, belief, target, cfg):
        self.belief,self.goal,self.cfg=belief,target,cfg
        self.plan=SimpleNamespace(kind="forward")
        self.tracker=SimpleNamespace(idx=0)
        self.plan_version=1
        self.navigation_failure=self.last_decision=None
        self.hold=False
        self.events=[]
        self.n_replans=self.n_reverts=self.n_alarms=0

    def reset(self, *args):
        pass

    def step(self, *args):
        return "continue"

    def command(self, pose):
        return (.5 if self.goal[0]>pose[0] else -.5), .07, 0

    def retarget(self, pose, now, target):
        self.goal=target
        self.plan_version+=1


class RunnerIntegration(unittest.TestCase):
    def setUp(self):
        # Load the actual runner from source without needing to import Bullet.
        name="omr._escape_runner_fixture"
        path=Path(__file__).resolve().parents[1]/"omr/runner.py"
        spec=importlib.util.spec_from_file_location(name,path)
        self.runner=importlib.util.module_from_spec(spec)
        fake=ModuleType("omr.sim")
        fake.OffroadSim=ScriptedSimulator
        with patch.dict(sys.modules,{"omr.sim":fake}):
            spec.loader.exec_module(self.runner)
        zeros=np.zeros((81,81),dtype=float)
        self.terrain=Terrain(name="flat",seed=0,N=81,res=.5,H=zeros,soft=zeros,
                             rock=zeros.astype(bool),hidden=zeros.astype(bool),
                             start=(0.,0.,0.),goal=(2.,0.),notes={})

    def test_shuttle_uses_traction_speed_cap_with_standard_sensors(self):
        sim = ScriptedSimulator()
        cfg = dict(feasibility_mode="checked", tracker="legacy", mobility_guard=True)
        route = EscapeMission(ContinuousRoute([Leg((4.,0.),1)]), supervise=False,
                              graded_mobility=True, probing=False, data=False, diagnostics=False)
        with (patch.object(self.runner.st,"make",lambda name,*args: ScriptedStrategy(*args)),
              patch.object(ScriptedStrategy,"command",return_value=(.8,0.,0)),
              patch.object(sim,"proprio",return_value=prop(v=.4,v_wheel=.8,slip_ema=.45))):
            result,_,_ = self.runner._run_episode_impl(sim,self.terrain,"omr",cfg,20.,None,5,False,0.,
                False,"flat",0,escape=route)
        self.assertTrue(result["combined_escape"]["success"])
        self.assertIn((.8,0.),sim.commands)
        self.assertIn((.6,0.),sim.commands)
        self.assertEqual(result["n_mobility_returns"],0)
        self.assertTrue(any(name=="mobility_caution" for _,name in result["events"]))

    def test_sweep_allows_slow_progress_but_retains_stall_and_rollover(self):
        sim_module = Path(__file__).resolve().parents[1]/"omr/sim.py"
        spec = importlib.util.spec_from_file_location("omr._escape_sim_fixture",sim_module)
        module = importlib.util.module_from_spec(spec)
        with (patch.dict(sys.modules,{name:ModuleType(name) for name in ("pybullet","pybullet_data")}),
              patch("omr.native_output.startup_output",return_value=nullcontext())):
            spec.loader.exec_module(module)
        sim = SimpleNamespace(t=self.terrain,pose=lambda:((0.,0.,0.),(0.,0.,0.),None),
                              body_velocity=lambda:(.15,0.,0.), v_cmd=.4, control_dt=.1,
                              max_roll=0., failure=None, relative_stuck_speed=True, stuck_timer=6.,
                              _truth_hazard=self.terrain.hazard,_truth_lethal=self.terrain.lethal)
        module.OffroadSim._check_failures(sim)
        self.assertEqual(sim.stuck_timer,0.)
        self.assertIsNone(sim.failure)
        sim.body_velocity=lambda:(0.,0.,0.)
        sim.stuck_timer=6.
        module.OffroadSim._check_failures(sim)
        self.assertEqual(sim.failure,"stuck")
        sim.pose=lambda:((0.,0.,0.),(math.radians(46.),0.,0.),None)
        module.OffroadSim._check_failures(sim)
        self.assertEqual(sim.failure,"rollover")

    def test_all_telemetry_modes_keep_identical_native_loop_commands(self):
        runner, terrain = self.runner, self.terrain
        result_ref=None
        cfg=dict(feasibility_mode="checked",tracker="legacy",mobility_guard=False)
        with tempfile.TemporaryDirectory() as d:
            modes = ((False,False,False),(True,False,False),(False,True,False),
                     (True,True,False),(True,True,True))
            for i,(data,diag,out_and_back) in enumerate(modes):
                out=Path(d)/str(i);out.mkdir()
                sim=ScriptedSimulator()
                route=EscapeMission(ContinuousRoute([Leg((2.,0.),1),Leg((-2.,0.),-1)]),out,
                                    supervise=False, data=data,diagnostics=diag,out_and_back=out_and_back)
                with patch.object(runner.st,"make",lambda name, *args:ScriptedStrategy(*args)):
                    result,_,_ = runner._run_episode_impl(sim,terrain,"omr",cfg,20.,None,5,False,0.,
                        False,"flat",0,escape=route)
                self.assertEqual(result["combined_escape"]["completed_legs"],2)
                self.assertTrue(result["combined_escape"]["success"])
                trace = out/("pose_work.csv" if out_and_back else "pose_work.csv.gz")
                self.assertEqual(trace.exists(),data)
                self.assertEqual((out/"diagnostics.jsonl.gz").exists(),diag)
                outcome=[result[k] for k in ("success","time","distance","energy","combined_escape")]
                signature=(outcome,sim.commands,sim.state())
                if result_ref is None:
                    result_ref=signature
                else:
                    self.assertEqual(signature,result_ref)
                if data:
                    opener = open if out_and_back else gzip.open
                    with opener(trace,"rt") as f:
                        rows=list(csv.DictReader(f))
                    self.assertEqual(float(rows[0]["time_s"]),0.)
                    self.assertEqual(rows[-1]["terminal"],"True")
                    self.assertAlmostEqual(float(rows[-1]["yaw_rad"]),sim.yaw)
                    self.assertAlmostEqual(float(rows[-1]["positive_work_j"]),result["energy"]["positive_work_j"])
                if out_and_back:
                    self.assertEqual({row["executing_leg"] for row in rows}, {"1", "2"})
                    self.assertEqual([int(row["tick"]) for row in rows], list(range(len(rows))))
                    plot_case(out, terrain)
                    self.assertTrue((out/"trajectory_work.png").is_file())
                    (out/"design.json").write_text("{}")
                    review = out.parent/"out_and_back_review.zip"
                    package(out, review)
                    with ZipFile(review) as archive:
                        self.assertIn("pose_work.csv", archive.namelist())


if __name__ == "__main__":
    unittest.main()
