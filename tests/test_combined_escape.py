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
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

from omr.combined_escape import REPLAY, cases, manifest, navigation_control, offline_checks, package, result_gate
from omr.control import FootprintValidator
from omr.escape import (BRAKE_MPS2, REACTION_S, BodyContacts, BrakeEvidence, ContinuousRoute, Departure,
                        EscapeMission, Gate, Leg, Probe, STOP, TraversedFootprint, eight_legs, observed_sweep,
                        stop_controls, stopping_distance)
from omr.mapping import BeliefMap
from omr.mobility import MobilityRecovery
from omr.terrain import Terrain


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


class EvidenceTests(unittest.TestCase):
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
    def test_all_telemetry_modes_keep_identical_native_loop_commands(self):
        # Load the actual runner from source without needing to import Bullet.
        name="omr._escape_runner_fixture"
        path=Path(__file__).resolve().parents[1]/"omr/runner.py"
        spec=importlib.util.spec_from_file_location(name,path)
        runner=importlib.util.module_from_spec(spec)
        fake=ModuleType("omr.sim")
        fake.OffroadSim=ScriptedSimulator
        with patch.dict(sys.modules,{"omr.sim":fake}):
            spec.loader.exec_module(runner)
        zeros=np.zeros((81,81),dtype=float)
        terrain=Terrain(name="flat",seed=0,N=81,res=.5,H=zeros,soft=zeros,
                        rock=zeros.astype(bool),hidden=zeros.astype(bool),
                        start=(0.,0.,0.),goal=(2.,0.),notes={})
        result_ref=None
        cfg=dict(feasibility_mode="checked",tracker="legacy",mobility_guard=False)
        with tempfile.TemporaryDirectory() as d:
            for i,(data,diag) in enumerate(((False,False),(True,False),(False,True),(True,True))):
                out=Path(d)/str(i);out.mkdir()
                sim=ScriptedSimulator()
                route=EscapeMission(ContinuousRoute([Leg((2.,0.),1),Leg((-2.,0.),-1)]),out,
                                    supervise=False, data=data,diagnostics=diag)
                with patch.object(runner.st,"make",lambda name, *args:ScriptedStrategy(*args)):
                    result,_,_ = runner._run_episode_impl(sim,terrain,"omr",cfg,20.,None,5,False,0.,
                        False,"flat",0,escape=route)
                self.assertEqual(result["combined_escape"]["completed_legs"],2)
                self.assertTrue(result["combined_escape"]["success"])
                self.assertEqual((out/"pose_work.csv.gz").exists(),data)
                self.assertEqual((out/"diagnostics.jsonl.gz").exists(),diag)
                outcome=[result[k] for k in ("success","time","distance","energy","combined_escape")]
                signature=(outcome,sim.commands,sim.state())
                if result_ref is None:
                    result_ref=signature
                else:
                    self.assertEqual(signature,result_ref)
                if data:
                    with gzip.open(out/"pose_work.csv.gz","rt") as f:
                        rows=list(csv.DictReader(f))
                    self.assertEqual(float(rows[0]["time_s"]),0.)
                    self.assertEqual(rows[-1]["terminal"],"True")
                    self.assertAlmostEqual(float(rows[-1]["yaw_rad"]),sim.yaw)
                    self.assertAlmostEqual(float(rows[-1]["positive_work_j"]),result["energy"]["positive_work_j"])


if __name__ == "__main__":
    unittest.main()
