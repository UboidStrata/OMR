"""Critical route, inference, recovery and evidence contracts (no physics claims)."""
from copy import deepcopy
import importlib.util
import copy
import os
import subprocess
import sys
import textwrap
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from omr import configuration, feasibility as f, monitor as mon, planner as pl
from omr.mapping import BeliefMap
from omr.mobility import MobilityRecovery
from omr.control import FootprintValidator
from omr.strategies import Strategy
from omr.snapshots import FailureCapture, load_query


def flat(**overrides):
    cfg=configuration.load(overrides=dict(shared_admissibility=True,route_contract='layered',
                             mobility_exclusion_inflation_cells=0,**overrides))
    b=BeliefMap(61,.5,cfg=cfg)
    b.n_obs[:]=10;b.w_sum[:]=100;b.wh_sum[:]=0;b.wh2_sum[:]=0
    b.h_mean[:]=0;b.h_std[:]=.1;b.slope[:]=0;b.geometry_slope[:]=0
    b.slope_std[:]=1;b.slope_conf[:]=1;b._dirty=False
    return b


def route(b,points):
    xy=np.asarray(points,float);n=len(xy)
    return pl.Plan([b.xy_to_ij(*p) for p in xy],xy,1.,.1,np.ones(n),np.zeros(n))


def prop(**overrides):
    return dict(dict(v=1.,v_wheel=1.,slip=.5,slip_ema=.5,slip_valid=True,
                     yaw_rate=0.,roll=0.,pitch=0.),**overrides)


class DepartureTests(unittest.TestCase):
    def setUp(self):
        self.b=flat();self.cell=self.b.xy_to_ij(0.,0.)
        self.b.mobility_exclusion[self.cell]=True

    def screen(self,points,**kw):
        return f.screen_path(self.b,np.asarray(points,float),(0.,0.),**kw)

    def test_duplicate_and_resampled_prefix_can_exit(self):
        self.assertTrue(self.screen([(0,0),(.01,0),(.1,0),(3,0)],allow_start_exit=True).ok)

    def test_reentry_is_rejected(self):
        self.assertFalse(self.screen([(3,0),(0,0),(4,0)],allow_start_exit=True).ok)

    def test_non_exiting_stub_is_rejected(self):
        self.assertEqual(self.screen([(.1,0)],allow_start_exit=True,goal_xy=(5,0)).reason,'non_exiting_stub')

    def test_goal_satisfied_stub_uses_strict_mission_tolerance(self):
        self.assertTrue(self.screen([(.1,0)],allow_start_exit=True,goal_xy=(1.49,0)).ok)
        self.assertFalse(self.screen([(.1,0)],allow_start_exit=True,goal_xy=(1.5,0)).ok)

    def test_future_anchor_has_no_occupied_exit_permission(self):
        self.assertFalse(self.screen([(3,0)],allow_start_exit=False).ok)

    def test_raw_geometry_at_start_is_never_exempt(self):
        self.b.geometry_slope[self.cell]=60
        self.assertEqual(self.screen([(3,0)],allow_start_exit=True).reason,'raw_geometry')

    def test_start_is_physical_pose_not_first_path_point(self):
        self.b.mobility_exclusion[:]=False
        self.b.mobility_exclusion[self.b.xy_to_ij(1,0)]=True
        self.assertFalse(self.screen([(1,0),(3,0)],allow_start_exit=True).ok)

    def test_border_and_nonfinite_are_rejected(self):
        for points in ([(20,0)],[(np.nan,0)],[]):
            self.assertFalse(self.screen(points,allow_start_exit=True).ok)

    def test_other_excluded_cell_never_inherits_exemption(self):
        self.b.mobility_exclusion[self.b.xy_to_ij(.5,0)]=True
        self.assertFalse(self.screen([(3,0)],allow_start_exit=True).ok)

    def test_planning_slope_boundary_and_geometry_are_distinct(self):
        values=np.zeros_like(self.b.slope);values[self.cell]=.3
        with patch.object(self.b,'p_lethal_slope',return_value=values):
            physical,planning,_=f.layers(self.b)
        self.assertFalse(physical[self.cell]);self.assertTrue(planning[self.cell])
        values[self.cell]=.5
        with patch.object(self.b,'p_lethal_slope',return_value=values):
            self.assertTrue(f.layers(self.b)[0][self.cell])
            self.assertFalse(MobilityRecovery(self.b,self.b.cfg).rotation_clear((0,0,0)))

    def test_planning_floor_does_not_become_measured_geometry(self):
        self.b.slope_floor[self.cell]=45.;self.b._dirty=True;self.b.refresh()
        self.assertLess(self.b.geometry_slope[self.cell],1.)
        self.assertGreater(self.b.slope[self.cell],40.)

    def test_high_probability_own_floor_is_never_relaxed(self):
        self.b.slope_floor[self.cell]=45.;self.b._dirty=True;self.b.refresh()
        screen=self.screen([(3,0)],allow_start_exit=True)
        self.assertFalse(screen.ok);self.assertEqual(screen.layer,'inferred_slope_limit')
        self.assertIsNone(pl._search_grid(self.b,(0,0),.7,None,4.,1.5,True))

    def test_search_grid_preserves_only_occupied_cell(self):
        self.b.mobility_exclusion[self.b.xy_to_ij(3,0)]=True
        maps,cost,start,excluded=pl._search_grid(self.b,(0,0),.7,None,4.,1.5,True)
        pl._finish_grid(self.b,cost,excluded,start,True)
        self.assertGreater(cost[start],0.)
        self.assertLess(cost[self.b.xy_to_ij(3,0)],0.)
        self.assertIsNone(pl._search_grid(self.b,(0,0),.7,None,4.,1.5,False))

    def test_search_and_screen_both_reject_raw_start(self):
        self.b.geometry_slope[self.cell]=60;self.b.slope[self.cell]=60
        self.assertIsNone(pl._search_grid(self.b,(0,0),.7,None,4.,1.5,True))
        self.assertFalse(self.screen([(3,0)],allow_start_exit=True).ok)

    def test_horizon_keeps_near_obstacles_and_allows_start_exit(self):
        path=np.column_stack((np.arange(0,4,.1),np.zeros(40)))
        _,distance=self.b.horizon_along(path,start_xy=(0,0))
        self.assertEqual(distance,float('inf'))
        obstacles=np.zeros((self.b.N,self.b.N),bool)
        obstacles[self.b.xy_to_ij(1.5,0)]=True
        with patch.object(self.b,'measured_obstacles',return_value=obstacles):
            _,distance=self.b.horizon_along(path,start_xy=(0,0))
        self.assertLess(distance,1.6)

    def test_pursuit_uses_same_occupied_prefix(self):
        tracker=pl.PurePursuit()
        v,_,_=tracker.step((0,0,0),np.array([(0,0),(1,0),(2,0),(4,0)],float),belief=self.b)
        self.assertGreater(v,0.)

    def test_footprint_does_not_veto_rear_overlap_of_exclusion(self):
        validator=FootprintValidator(self.b,self.b.cfg)
        self.assertTrue(validator.valid(np.array([[.5,0,0],[1,0,0]]))[0])
        self.b.geometry_slope[self.cell]=60;validator.refresh()
        self.assertFalse(validator.valid(np.array([[.5,0,0],[1,0,0]]))[0])

    @unittest.skipUnless(importlib.util.find_spec('skimage'),'requires scikit-image graph backend')
    def test_real_search_direct_many_and_admission_agree(self):
        one=pl.plan_path(self.b,(0,0),(4,0),allow_start_exit=True)
        many=pl.plan_many(self.b,(0,0),[(4,0)],allow_start_exit=True)[0]
        self.assertIsNotNone(one);self.assertIsNotNone(many)
        self.assertTrue(f.admissible(self.b,one,(0,0),(4,0),allow_start_exit=True).ok)
        self.assertIsNone(pl.plan_path(self.b,(0,0),(4,0),allow_start_exit=False))


class ReturnTests(unittest.TestCase):
    def test_return_commit_does_not_exempt_blocked_future_anchor(self):
        b=flat();s=Strategy(b,(5.,0.),b.cfg);s._execution_pose=(0,0,0)
        back=route(b,[(0,0),(2,0)]);back.kind='revert'
        back.return_end_index=1;back.return_anchor_xy=(2,0)
        back.return_alternative=route(b,[(2,0),(5,0)])
        b.mobility_exclusion[b.xy_to_ij(2,0)]=True
        self.assertFalse(s._commit(back,1.,'revert'))

    def test_return_commit_requires_phase_metadata(self):
        b=flat();s=Strategy(b,(5.,0.),b.cfg);s._execution_pose=(0,0,0)
        plan=route(b,[(0,0),(2,0)]);plan.kind='revert'
        self.assertFalse(s._commit(plan,1.,'revert'))
        self.assertEqual(s.last_commit_rejection,'missing_return_metadata')

    def test_alignment_target_stays_latched_after_heading_completion(self):
        b=flat();r=MobilityRecovery(b,b.cfg)
        r.path=np.array([(0,0),(.4,.7),(.8,1.4),(1.2,2.1)])
        r.anchor=r.path[-1];r.state='retreating';r.started_at=0
        with patch.object(r,'geometry_clear',return_value=True),patch.object(r,'rotation_clear',return_value=True):
            r.retreat_command(.1,(0,0,0));target=r.return_target_index
            error=r.diagnostic['return_control']['error_rad']
            r.retreat_command(.2,(.05,0,error))
            self.assertEqual(r.return_target_index,target)
            r.retreat_command(.3,(.1,0,error))
            self.assertEqual(r.return_target_index,target)

    def test_core_is_small_extent_is_finite_and_repeated_writes_use_max(self):
        b=flat(mobility_avoidance_mode='core_plus_soft');r=MobilityRecovery(b,b.cfg)
        r.last_proprio=prop();r.last_time=0
        r.avoidance((0,0,0));count=int(b.mobility_exclusion.sum());extent=b.mobility_extent.copy()
        self.assertGreater(count,0);self.assertLess(count,50)
        self.assertGreater(np.count_nonzero(extent),count)
        r.avoidance((0,0,0));np.testing.assert_array_equal(extent,b.mobility_extent)
        self.assertTrue(np.isfinite(b.cost_maps()[0]).all())

    def test_new_firm_history_retracts_existing_core_and_extent(self):
        b=flat(mobility_avoidance_mode='core_plus_soft');r=MobilityRecovery(b,b.cfg)
        r.last_proprio=prop();r.last_time=1;r.avoidance((0,0,0))
        cell=b.xy_to_ij(.5,0);self.assertTrue(b.mobility_exclusion[cell])
        r.history=[dict(t=1,xy=np.array([.5,0]),yaw=0,firm=True)]
        r.avoidance((0,0,0))
        self.assertFalse(b.mobility_exclusion[cell]);self.assertEqual(b.mobility_extent[cell],0.)

    def test_unqualified_contact_does_not_paint_core(self):
        b=flat(mobility_avoidance_mode='core_plus_soft');r=MobilityRecovery(b,b.cfg)
        r.last_proprio=prop(yaw_rate=1.)
        r.avoidance((0,0,0))
        self.assertFalse(b.mobility_exclusion.any());self.assertFalse(b.mobility_extent.any())

    def test_new_firm_contact_clears_old_memory_without_another_warning(self):
        b=flat(mobility_avoidance_mode='core_plus_soft');r=MobilityRecovery(b,b.cfg)
        r.last_proprio=prop();r.avoidance((0,0,0))
        cell=b.xy_to_ij(.5,0)
        r.remember(2.,(.5,0,0),prop(slip=.05,slip_ema=.05))
        self.assertFalse(b.mobility_exclusion[cell]);self.assertEqual(b.mobility_extent[cell],0.)


class MonitorTests(unittest.TestCase):
    def setup_monitor(self):
        b=flat(monitor_validity_gate=True);p=route(b,[(x,0) for x in np.arange(0,6,.5)])
        m=mon.AssumptionMonitor(corrected_writes=True,validity_gate=True,arming_s=0.)
        m.commit(b,p,0.)
        return b,p,m

    def test_own_write_preserves_committed_forecasts_and_all_cusums(self):
        b,p,m=self.setup_monitor();a=m.assump;original=deepcopy(a)
        m.c_map.S=3.;m.c_slip.S=4.;m.c_att.S=5.
        before=mon.snapshot(b,p,1.);b.a_soft[:]+=4;after=mon.snapshot(b,p,1.)
        m.record_own_write(before,after)
        self.assertIs(m.assump,a)
        for field in ('cell_std','cell_psoft','cell_slip','cell_slope'):
            np.testing.assert_array_equal(getattr(a,field),getattr(original,field))
        self.assertEqual([m.c_map.S,m.c_slip.S,m.c_att.S],[3.,4.,5.])
        self.assertEqual(a.t_commit,0.)

    def test_own_nonlinear_delta_is_removed_but_external_increment_survives(self):
        for objective in ('legacy','integrated'):
            for local in (False,True):
                b,p,m=self.setup_monitor()
                if local:b.cfg['evidence_mode']='log_odds'  # functional choice below only
                a=deepcopy(m.assump);a.local_traction=local
                a.path_xy=p.path_xy.copy()
                if objective=='integrated':a.risk_config={'failure_cost_s':90.}
                m.assump=a
                pre=deepcopy(a);post=deepcopy(a)
                post.cell_psoft[:6]=.8;post.cell_pstuck[:6]=.4;post.cell_cost[:6]+=2.
                post.p_level_high=.8
                m.record_own_write(pre,post)
                current=deepcopy(post);current.cell_cost[3:8]+=1.5
                expected=mon.window_cost(current,0,len(p.path_xy))-mon.window_cost(post,0,len(p.path_xy))
                with patch.object(mon,'snapshot',return_value=current):
                    m.update(b,p,0,prop(),True,2.)
                st=a.cell_step
                if a.risk_config is not None:
                    from omr.risk import vertex_weights
                    st=vertex_weights(p.path_xy,.5)
                sig=np.sqrt(((a.cell_std*st)**2).sum()*6+1)
                self.assertAlmostEqual(m.last['z_map']*sig,expected)

    def test_ledger_compaction_preserves_every_applied_increment(self):
        b,p,m=self.setup_monitor();base=m.assump
        for _ in range(40):
            pre=deepcopy(base);post=deepcopy(base);post.cell_cost+=.1
            m.record_own_write(pre,post)
        self.assertEqual(len(m.own_writes),16)
        current=deepcopy(base);current.cell_cost+=4.
        with patch.object(mon,'snapshot',return_value=current):m.update(b,p,0,prop(),True,2.)
        self.assertAlmostEqual(m.last['z_map'],0.,places=10)
        m.commit(b,p,3.);self.assertFalse(m.own_writes);self.assertIsNone(m.own_window_delta)

    def test_invalid_turn_does_not_pollute_qualified_slip_filter(self):
        b,p,m=self.setup_monitor()
        m.update(b,p,0,prop(slip=.1),False,2.)
        m.update(b,p,0,prop(slip=1.,yaw_rate=1.),False,3.)
        self.assertAlmostEqual(m.qualified_slip_ema,.1)
        m.update(b,p,0,prop(slip=.1),False,4.)
        self.assertAlmostEqual(m.qualified_slip_ema,.1)


class EvidenceTests(unittest.TestCase):
    def test_passive_capture_does_not_refresh_or_mutate_belief(self):
        b=flat();s=Strategy(b,(5.,0.),b.cfg);r=MobilityRecovery(b,b.cfg)
        b._dirty=True;before=b.w_sum.copy()
        with tempfile.TemporaryDirectory() as tmp:
            cap=FailureCapture(Path(tmp)/'run');cap.capture('terminal',b,s,r,pre_pose=[0,0,0])
            self.assertTrue(b._dirty);np.testing.assert_array_equal(before,b.w_sum)
            self.assertEqual(cap.finish(dict(safe_success=True)),[])
            self.assertEqual(list(Path(tmp).iterdir()),[])
            files=cap.finish(dict(safe_success=False));self.assertEqual(len(files),1)
            restored,meta,_=load_query(files[0])
            self.assertTrue(restored._dirty);np.testing.assert_array_equal(restored.w_sum,b.w_sum)
            self.assertEqual(meta['goal_xy'],[5.,0.])

    def test_capture_has_only_two_slots(self):
        b=flat();s=Strategy(b,(5.,0.),b.cfg);r=MobilityRecovery(b,b.cfg);cap=FailureCapture('unused')
        for i in range(5):
            cap.capture('first_critical',b,s,r,pre_t=i)
            cap.capture('terminal',b,s,r,pre_t=i)
        self.assertEqual(len(cap.slots),2)
        self.assertEqual(cap.slots['first_critical'][1]['tick']['pre_t'],0)
        self.assertEqual(cap.slots['terminal'][1]['tick']['pre_t'],4)

    def test_review_package_keeps_E_events_and_drops_bulk_spans(self):
        from scripts.package_project import review_reason
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'job.actionlog.jsonl'
            path.write_text(json.dumps({'lvl':'E','ev':'failure'})+'\n')
            self.assertIsNone(review_reason(Path('results/job.actionlog.jsonl'),source=path))
            path.write_text(json.dumps({'lvl':'T','ev':'step'})+'\n')
            self.assertEqual(review_reason(Path('results/job.actionlog.jsonl'),source=path),'action_log')
            self.assertEqual(review_reason(Path('results/job_spans.json')),'span_profile')
            self.assertIsNone(review_reason(Path('results/job_spans.json'),['job']))

    def test_commit_event_paths_require_tick_logging(self):
        from omr import telemetry
        class Log:
            def __init__(self,ticks):self.ticks=ticks;self.kwargs={}
            def wants(self,level):return self.ticks
            def event(self,*args,**kwargs):self.kwargs=kwargs
        b=flat();p=route(b,[(0,0),(4,0)])
        for ticks in (False,True):
            log=Log(ticks)
            with patch.object(telemetry.al,'get_logger',return_value=log):telemetry.commit(p,'initial',1)
            self.assertEqual('path_xy' in log.kwargs,ticks)
            self.assertEqual(log.kwargs['n_points'],2)

    def test_audit_differences_identify_the_changed_sample(self):
        from scripts.audit_preservation import first_difference
        self.assertEqual(first_difference({'x':[0.,1.]},{'x':[0.,2.]})['path'],'$.x[1]')

    def test_reference_default_and_candidate_are_explicit(self):
        from omr.stack_experiments import profile
        self.assertEqual(configuration.load()['route_contract'],'reference')
        for name in ('stage1_contract','stage1_avoidance','stage1_monitor','stage1_candidate'):profile(name)
        with self.assertRaises(ValueError):configuration.load(overrides={'route_contract':'layered'})


@unittest.skipUnless(importlib.util.find_spec('skimage') and importlib.util.find_spec('pybullet'),
                     'requires prepared PyBullet and scikit-image environment')
class NativePassivityTests(unittest.TestCase):
    def test_failure_capture_preserves_complete_nonwall_trajectory(self):
        from omr.runner import run_episode
        from omr.snapshots import capturing
        from scripts.audit_preservation import comparison_fingerprint
        cfg=configuration.load()
        with tempfile.TemporaryDirectory() as tmp:
            result,log,_=run_episode(kind='feshfesh',seed=101,cfg=cfg,max_time=.4)
            with capturing(Path(tmp)/'capture') as capture:
                actual,actual_log,_=run_episode(kind='feshfesh',seed=101,cfg=cfg,max_time=.4)
            self.assertEqual(comparison_fingerprint(result,log),comparison_fingerprint(actual,actual_log))
            self.assertEqual(actual['violations'],actual['critical_causes']['union'])
            self.assertTrue(capture.finish(actual))


class ReferenceKernelParityTests(unittest.TestCase):
    def test_reference_map_reads_match_supplied_parent_on_fixed_sensor_statistics(self):
        """Kernel check only: both modules share unchanged utility imports."""
        import zipfile
        with tempfile.TemporaryDirectory() as tmp:
            source=Path(tmp)/'parent_mapping.py'
            archived = Path(__file__).resolve().parents[1] / 'evidence/references/stage1_parent_20261124.zip'
            if not archived.is_file():
                self.skipTest("Install the optional research evidence for historical kernel parity")
            with zipfile.ZipFile(archived) as z:
                source.write_bytes(z.read('omr_parent/omr/mapping.py'))
            spec=importlib.util.spec_from_file_location('omr._parent_mapping_test',source)
            module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        cfg=configuration.load();rng=np.random.default_rng(741)
        for sparse in (False,True):
            current=BeliefMap(41,.5,cfg=cfg);parent=module.BeliefMap(41,.5,cfg=cfg)
            obs=rng.random((41,41))>(.6 if sparse else 0.)
            height=rng.normal(0,.12,(41,41))
            for bmap in (current,parent):
                bmap.n_obs[:]=obs*10;bmap.w_sum[:]=obs*100
                bmap.wh_sum[:]=height*bmap.w_sum
                bmap.wh2_sum[:]=(height**2+.02)*bmap.w_sum
                bmap.slope_floor[20,20]=33.
                bmap.mobility_exclusion[10:13,12:16]=True
                bmap._dirty=True
            for key in ('p_lethal_slope','expected_slip','measured_obstacles','cost_maps'):
                left=getattr(current,key)();right=getattr(parent,key)()
                left=left if isinstance(left,tuple) else (left,)
                right=right if isinstance(right,tuple) else (right,)
                for a,bval in zip(left,right):np.testing.assert_array_equal(a,bval,err_msg=key)





# Retained qualification and real spawn-boundary contracts.
from omr import checkpoint as ck, calibration as c, benchmarking as b, missions as ms
from scripts.checkpoint import export, run as run_plan
ROOT=Path(__file__).resolve().parents[1]


def plan():
    return ck.make_plan(ROOT/'configs/repaired_default.json',['none'])


def fixtures(p):
    reference={x['case']:ms._behavior(x['yours']) for x in p['preservation_reference']['paired_outcomes']}
    rows=[]
    for job in ck.jobs(p):
        name=ms.case_name(job['case'])
        result=dict(index=job['index'],case=name,condition=b.condition(job['case']),goal=True,safe=True,
                    violations=0,time=40.,hazard_time=0.,failure=None,positive_work_j=10.)
        if job['split']=='preservation':
            result.update(reference[name]);result['failure']=None if result['goal'] else 'timeout'
        rows.append(dict(**job,plan_id=p['id'],cfg_sha256=p['cfg_sha256'],
                         execution_source_sha256='one-actual-execution-source',execution_environment={'fixture':'not native execution'},
                         status='complete',physical_sha256=job['expected_physical'] or c.digest(job['case']['layout']),result=result,
                         work_model='wheel_shaft_work_v2'))
    return rows


class CheckpointTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.template=plan();cls.rows=fixtures(cls.template)
    def setUp(self):self.p=copy.deepcopy(self.template);self.r=copy.deepcopy(self.rows)

    def test_complete_preserved_and_validated_fixture_qualifies(self):
        report=ck.qualify(self.p,self.r)
        self.assertTrue(report['qualified']);self.assertTrue(report['preservation_pass']);self.assertTrue(report['operational_validation_pass'])
        self.assertEqual(report['validation_world_blocks'],20)
        self.assertIn('No universal',report['interpretation'])

    def test_incomplete_or_software_error_never_qualifies(self):
        self.assertFalse(ck.qualify(self.p,self.r[:-1])['qualified'])
        self.r[-1].update(status='error',error='fixture')
        self.assertFalse(ck.qualify(self.p,self.r)['qualified'])

    def test_lost_safe_case_rejects_even_when_validation_perfect(self):
        row=next(x for x in self.r if x['split']=='preservation' and x['result']['safe'])
        row['result'].update(goal=False,safe=False,failure='timeout')
        report=ck.qualify(self.p,self.r)
        self.assertFalse(report['preservation_pass']);self.assertTrue(report['operational_validation_pass']);self.assertFalse(report['qualified'])

    def test_added_violation_or_hazard_rejects_preservation(self):
        row=next(x for x in self.r if x['split']=='preservation' and x['result']['safe'])
        row['result']['hazard_time']=1.
        self.assertIn('preservation_no_regression',ck.qualify(self.p,self.r)['failed_gates'])
        row['result'].update(hazard_time=0.,violations=1,safe=False)
        self.assertFalse(ck.qualify(self.p,self.r)['preservation_pass'])

    def test_aggregate_threshold_is_not_enough_when_one_condition_is_poor(self):
        rows=[x for x in self.r if x['split']=='validation' and x['result']['condition']=='large_patch:hidden']
        for row in rows[:5]:row['result'].update(goal=False,safe=False,failure='timeout')
        report=ck.qualify(self.p,self.r)
        self.assertEqual(report['validation_metrics']['safe_rate'],.95)
        self.assertIn('validation_condition_safe_rate',report['failed_gates'])

    def test_ninety_percent_safe_passes_if_condition_floors_hold(self):
        for name in {x['result']['condition'] for x in self.r if x['split']=='validation'}:
            rows=[x for x in self.r if x['split']=='validation' and x['result']['condition']==name]
            for row in rows[:2]:row['result'].update(goal=False,safe=False,failure='timeout')
        self.assertTrue(ck.qualify(self.p,self.r)['qualified'])

    def test_forbidden_hard_failure_rejects_even_at_ninety_nine_percent(self):
        row=next(x for x in self.r if x['split']=='validation');row['result'].update(goal=False,safe=False,failure='rollover')
        self.assertIn('validation_hard_failures',ck.qualify(self.p,self.r)['failed_gates'])

    def test_more_than_one_percent_validation_violation_episodes_rejects(self):
        for row in [x for x in self.r if x['split']=='validation'][:2]:row['result'].update(safe=False,violations=1)
        self.assertIn('validation_violation_rate',ck.qualify(self.p,self.r)['failed_gates'])

    def test_duplicates_mismatched_cases_config_or_physics_raise(self):
        with self.assertRaisesRegex(ValueError,'Duplicate'):ck.qualify(self.p,self.r+[self.r[-1]])
        for field,value in [('cfg_sha256','different'),('physical_sha256','different')]:
            rows=copy.deepcopy(self.r);rows[0][field]=value
            with self.subTest(field=field),self.assertRaises(ValueError):ck.qualify(self.p,rows)
        rows=copy.deepcopy(self.r);rows[0]['case']['appearance']='hidden'
        with self.assertRaises(ValueError):ck.qualify(self.p,rows)

    def test_inconsistent_success_with_failure_or_failure_without_reason_rejected(self):
        self.r[-1]['result']['failure']='rollover'
        with self.assertRaisesRegex(ValueError,'Goal/failure'):ck.qualify(self.p,self.r)
        self.r[-1]['result'].update(goal=False,safe=False,failure=None)
        with self.assertRaisesRegex(ValueError,'Goal/failure'):ck.qualify(self.p,self.r)

    def test_mixed_execution_source_or_environment_withholds_qualification(self):
        self.r[-1]['execution_source_sha256']='different'
        report=ck.qualify(self.p,self.r);self.assertFalse(report['evidence_integrity_pass'])
        self.r[-1]['execution_source_sha256']=self.r[0]['execution_source_sha256'];self.r[-1]['execution_environment']={'fixture':'other'}
        self.assertFalse(ck.qualify(self.p,self.r)['qualified'])

    def test_source_edits_are_not_a_live_authorization_gate(self):
        self.p['source_at_design']['sha256']='old descriptive identity'
        self.p['id']=c.digest({k:v for k,v in self.p.items() if k!='id'})[:20]
        self.r=fixtures(self.p)
        self.assertTrue(ck.qualify(self.p,self.r)['qualified'])

    def test_saved_plan_verification_does_not_read_a_later_development_bank(self):
        # A frozen prospective cohort remains verifiable after future bank edits.
        with patch('omr.checkpoint.c.read_json',side_effect=AssertionError('live data must not gate old plans')):
            ck.validate_plan(self.p)
            self.assertTrue(ck.qualify(self.p,self.r)['qualified'])
        self.assertIn('built_in_development_seeds',self.p)
        self.assertEqual(self.p['validation_seed_origin'],1700000)

    def test_declared_training_families_are_excluded(self):
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/'history.json';c.write_json(path,dict(cases=b.canonical_cases(1700000,2)))
            p=ck.make_plan(ROOT/'configs/repaired_default.json',[str(path)])
        self.assertTrue({1700000,1700001}<=set(p['excluded_world_seeds']))
        self.assertFalse({1700000,1700001}&{ck.family(case) for case in p['validation_cases']})

    def test_removed_development_exclusions_or_leaked_validation_raise(self):
        self.p['excluded_world_seeds']=[];self.p['id']=c.digest({k:v for k,v in self.p.items() if k!='id'})[:20]
        with self.assertRaisesRegex(ValueError,'exclusions'):ck.validate_plan(self.p)
        self.p=copy.deepcopy(self.template);self.p['excluded_world_seeds'].append(ck.family(self.p['validation_cases'][0]));self.p['id']=c.digest({k:v for k,v in self.p.items() if k!='id'})[:20]
        with self.assertRaisesRegex(ValueError,'leaked'):ck.validate_plan(self.p)

    def test_missing_history_and_privileged_information_or_small_plan_rejected(self):
        for history in [[],['none','path.json']]:
            with self.assertRaises(ValueError):ck.make_plan(ROOT/'configs/repaired_default.json',history)
        with self.assertRaises(ValueError):ck.make_plan(ROOT/'configs/repaired_default.json',['none'],validation_worlds=2)
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/'cfg.json';c.write_json(path,dict(information_mode='readonly_terrain'))
            with self.assertRaises(ValueError):ck.make_plan(path,['none'])

    def test_atomic_export_qualified_only_and_stale_profile_is_archived(self):
        with tempfile.TemporaryDirectory() as td:
            directory=Path(td);report=ck.qualify(self.p,self.r);export(directory,self.p,report)
            self.assertEqual(c.read_json(directory/'checkpoint/configuration.json'),self.p['cfg'])
            report=ck.qualify(self.p,self.r[:-1]);export(directory,self.p,report)
            self.assertFalse((directory/'checkpoint').exists());self.assertTrue((directory/'previous_checkpoint/configuration.json').exists())

    def test_saved_reference_snapshot_is_diagnostic_only_and_rejected(self):
        records=[row['result'] for row in self.r if row['split']=='preservation']
        for row in [x for x in records if x['safe']][:4]:row.update(goal=False,safe=False,failure='timeout')
        with tempfile.TemporaryDirectory() as td:
            path=Path(td);ck.write_atomic(path/'run.json',dict(suite_cases=self.p['preservation_entries'],strategy='omr',horizon_s=160.,indices=list(range(100)),resolved_config=self.p['cfg']))
            (path/'episodes.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in records))
            report=ck.audit_saved(path)
        self.assertEqual(report['metrics']['safe_goals'],88)
        self.assertFalse(report['preservation_eligible']);self.assertFalse(report['qualified'])

    def test_hard_failure_in_already_failed_preservation_case_is_rejected(self):
        row=next(x for x in self.r if x['split']=='preservation' and not x['result']['goal'])
        row['result']['failure']='rollover'
        report=ck.qualify(self.p,self.r)
        self.assertFalse(report['preservation_pass']);self.assertIn('preservation_hard_failures',report['failed_gates'])

    def test_phase_history_and_previous_checkpoint_validation_are_excluded(self):
        with tempfile.TemporaryDirectory() as td:
            first=Path(td)/'study.json';second=Path(td)/'oldplan.json'
            ck.write_atomic(first,dict(cases={'tuning':b.canonical_cases(1700000,1),'validation':b.canonical_cases(1700001,1)}))
            ck.write_atomic(second,self.p)
            p=ck.make_plan(ROOT/'configs/repaired_default.json',[str(first),str(second)])
        self.assertFalse({ck.family(case) for case in p['validation_cases']}&{ck.family(case) for case in self.p['validation_cases']})

    def test_failed_preservation_stops_before_native_validation(self):
        rows=[x for x in self.r if x['split']=='preservation']
        next(x for x in rows if x['result']['safe'])['result'].update(goal=False,safe=False,failure='timeout')
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/'plan.json';ck.write_atomic(path,self.p)
            (path.parent/'episodes.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in rows))
            with patch('scripts.checkpoint.c.doctor') as doctor:
                result=run_plan(self.p,path,4)
                doctor.assert_not_called()
            self.assertEqual(result,1)
            self.assertFalse((path.parent/'checkpoint').exists())

    def test_retry_archives_error_attempt_without_rerunning_completed_jobs(self):
        rows=copy.deepcopy(self.r);failed=rows[0];key=failed['job_key'];failed['status']='error';failed.pop('result')
        replacements={x['job_key']:x for x in self.r};calls=[]
        class Pool:
            def __enter__(self):return self
            def __exit__(self,*exc):pass
            def imap_unordered(self,fn,args):
                for p,job in args:
                    calls.append(job['job_key']);yield replacements[job['job_key']]
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/'plan.json';ck.write_atomic(path,self.p)
            stream=path.parent/'episodes.jsonl';stream.write_text(''.join(json.dumps(row)+'\n' for row in rows))
            with patch('scripts.checkpoint.c.doctor',return_value={'ready_for_physics':True}), patch('scripts.checkpoint.mp.get_context',return_value=SimpleNamespace(Pool=lambda n:Pool())), patch('omr.native_output.banner'):
                self.assertEqual(run_plan(self.p,path,4,retry_errors=True,force_override="synthetic test evidence"),0)
            self.assertEqual(calls,[key]);self.assertEqual(len(ck.read_rows(stream)),200)
            self.assertEqual(ck.read_rows(path.parent/'software_error_attempts.jsonl')[0]['status'],'error')

    def test_cli_plan_dryrun_and_incomplete_qualification_need_no_physics(self):
        with tempfile.TemporaryDirectory() as td:
            out=Path(td)/'campaign';cmd=[sys.executable,str(ROOT/'scripts/checkpoint.py')]
            done=subprocess.run(cmd+['plan','--cfg-file',str(ROOT/'configs/repaired_default.json'),'--development','none','--force-override','synthetic CLI test','--out',str(out)],capture_output=True,text=True)
            self.assertEqual(done.returncode,0,done.stderr)
            done=subprocess.run(cmd+['run','--plan',str(out/'plan.json'),'--workers','4','--dry-run'],capture_output=True,text=True)
            self.assertEqual(done.returncode,0,done.stderr);self.assertIn('pending=200',done.stdout)
            done=subprocess.run(cmd+['qualify','--plan',str(out/'plan.json')],capture_output=True,text=True)
            self.assertEqual(done.returncode,1,done.stderr);self.assertFalse((out/'checkpoint/configuration.json').exists())


class PublicCommandTests(unittest.TestCase):
    def invoke(self, *args):
        return subprocess.run([sys.executable, "-m", "omr", *args], cwd=ROOT,
                              capture_output=True, text=True, timeout=20)

    def test_native_child_parser_receives_options_and_errors(self):
        help_result = self.invoke("compare", "run", "--help")
        self.assertEqual(help_result.returncode, 0, help_result.stderr)
        self.assertIn("--design", help_result.stdout)
        bad = self.invoke("compare", "run", "--not-an-option")
        self.assertEqual(bad.returncode, 2)
        self.assertIn("--design", bad.stderr)

    def test_unknown_command_is_an_error(self):
        result = self.invoke("not-a-command")
        self.assertEqual(result.returncode, 2)
        self.assertIn("--help", result.stderr)

    def test_saved_mission_listing_needs_no_native_simulator(self):
        result = self.invoke("mission", "--list")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(len(result.stdout.splitlines()), 100)

    def invoke_spawn_fixture(self, command, *args):
        """Run the real dispatcher against a disposable, physics-free tool.

        Module-local workers reproduce the production import/pickle contract.
        Neither the CLI launcher nor the spawn executors are mocked.
        """
        from omr.__main__ import COMMANDS
        module = COMMANDS[command][0]
        with tempfile.TemporaryDirectory() as tmp:
            scripts = Path(tmp) / "scripts"
            scripts.mkdir()
            (scripts / "__init__.py").write_text("")
            (scripts / (module + ".py")).write_text(textwrap.dedent('''\
                import argparse
                from concurrent.futures import ProcessPoolExecutor
                import json
                import multiprocessing as mp
                import os
                import sys

                def one(value):
                    return dict(value=value, module=__name__, pid=os.getpid())

                def main(argv=None):
                    parser = argparse.ArgumentParser()
                    parser.add_argument('--executor', choices=('futures', 'pool'), default='futures')
                    parser.add_argument('--status', type=int, default=0)
                    parser.add_argument('--fail', action='store_true')
                    parser.add_argument('--payload', required=True)
                    args = parser.parse_args(argv)
                    if args.fail:
                        raise ValueError('fixture input error')
                    context = mp.get_context('spawn')
                    if args.executor == 'futures':
                        with ProcessPoolExecutor(max_workers=1, mp_context=context,
                                                 max_tasks_per_child=1) as pool:
                            rows = list(pool.map(one, (0, 1)))
                    else:
                        with context.Pool(1, maxtasksperchild=1) as pool:
                            rows = pool.map(one, (0, 1), chunksize=1)
                    print(json.dumps(dict(rows=rows, parent=os.getpid(),
                                          payload=args.payload, argv=sys.argv[1:])))
                    return args.status

                if __name__ == '__main__':
                    raise SystemExit(main())
                '''))
            env = dict(os.environ)
            env['PYTHONPATH'] = os.pathsep.join(filter(None, (tmp, str(ROOT), env.get('PYTHONPATH'))))
            return subprocess.run([sys.executable, '-m', 'omr', command,
                                   '--payload', 'spaces and punctuation: 1,2', *args],
                                  cwd=tmp, env=env, capture_output=True, text=True, timeout=30)

    def test_dispatched_tools_can_spawn_disposable_workers(self):
        for command, executor in [('audit-runtime', 'futures'), ('compare', 'futures'),
                                  ('benchmark', 'futures'), ('checkpoint', 'pool')]:
            with self.subTest(command=command, executor=executor):
                result = self.invoke_spawn_fixture(command, '--executor', executor)
                self.assertEqual(result.returncode, 0, result.stderr)
                data = json.loads(result.stdout)
                self.assertEqual([row['value'] for row in data['rows']], [0, 1])
                from omr.__main__ import COMMANDS
                self.assertEqual({row['module'] for row in data['rows']},
                                 {'scripts.' + COMMANDS[command][0]})
                self.assertEqual(len({row['pid'] for row in data['rows']}), 2)
                self.assertNotIn(data['parent'], [row['pid'] for row in data['rows']])
                self.assertEqual(data['payload'], 'spaces and punctuation: 1,2')
                self.assertEqual(data['argv'], ['--payload', data['payload'], '--executor', executor])

    def test_dispatch_preserves_nonzero_tool_status(self):
        result = self.invoke_spawn_fixture('audit-runtime', '--status', '1')
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertEqual(len(json.loads(result.stdout)['rows']), 2)

    def test_dispatch_reports_expected_tool_errors_as_software_errors(self):
        result = self.invoke_spawn_fixture('audit-runtime', '--fail')
        self.assertEqual(result.returncode, 2)
        self.assertIn('ERROR: fixture input error', result.stderr)





class ReportingTests(unittest.TestCase):
    """Reporting cannot manufacture safety, comparability or qualification."""
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.case=dict(id='one',layout=dict(seed=7,base_kind='feshfesh',variant='nominal'),appearance='visible',sensor_seed=11)

    def save(self,name,value):
        p=self.root/name;p.parent.mkdir(parents=True,exist_ok=True)
        p.write_text(json.dumps(value));return p

    def ledger(self,rows,name='episodes.jsonl'):
        p=self.root/name;p.write_text(''.join(json.dumps(x)+'\n' for x in rows));return p

    def row(self,profile='reference',**overrides):
        row=dict(job_key=profile,design_id='design',case=self.case,strategy='omr',profile=profile,
                 status='complete',actual_source_sha256='source',physical_sha256='physics',
                 environment={'python':'same','versions':{}},
                 result=dict(success=True,safe_success=True,violations=0,time=10.,horizon_s=160.))
        row.update(overrides);return row

    def design(self):
        return self.save('design.json',dict(protocol='omr_stack_comparison_v1',id='design',cases=[self.case],
             profiles={'reference':{},'candidate':{}},strategies=['omr'],horizon_s=160.,evaluation_phase='development'))

    def test_ledger_overrides_episode_mirrors_and_latest_attempt_wins(self):
        from omr.reporting import build
        self.design();row=self.row();self.ledger([dict(row,status='error',result={}),row])
        self.save('episodes/reference_run.json',row);self.save('episodes/reference_summary.json',row['result'])
        report=build([self.root]);self.assertEqual(report['totals']['executions'],1)
        self.assertEqual(report['campaigns'][0]['duplicates'],1)
        self.assertEqual(report['campaigns'][0]['groups'][1]['safe_goals'],1)

    def test_standalone_summary_mirror_is_not_double_counted(self):
        from omr.reporting import build
        row=dict(status='complete',kind='feshfesh',seed=7,strategy='omr',result=dict(success=True,violations=0,time=10.))
        self.save('episode_run.json',row);self.save('episode_summary.json',dict(row['result'],strategy='omr',kind='feshfesh',seed=7))
        self.assertEqual(build([self.root])['totals']['executions'],1)

    def test_partial_campaign_retains_expected_denominator_and_software_errors(self):
        from omr.reporting import build
        self.design();self.ledger([self.row('candidate',status='error',result={})])
        campaign=build([self.root])['campaigns'][0]
        self.assertEqual(campaign['expected'],2)
        self.assertEqual(sum(g['errors'] for g in campaign['groups']),1)
        self.assertEqual(sum(g['completed'] for g in campaign['groups']),0)

    def test_foreign_design_and_foreign_case_are_rejected(self):
        from omr.reporting import build
        self.design();self.ledger([self.row(design_id='other'),self.row(case=dict(self.case,id='other'))])
        c=build([self.root])['campaigns'][0]
        self.assertFalse(c['rows']);self.assertEqual(len(c['warnings']),2)

    def test_unknown_safety_remains_unknown(self):
        from omr.reporting import build
        self.design();self.ledger([self.row(result=dict(success=True,time=10.))])
        c=build([self.root])['campaigns'][0];row=c['rows'][0]
        self.assertIsNone(row['safe']);self.assertEqual(sum(g['unknown_safe'] for g in c['groups']),1)
        self.assertEqual(sum(g['unsafe_goals'] for g in c['groups']),0)

    def test_inconsistent_safe_claim_is_not_accepted(self):
        from omr.reporting import build
        self.design();self.ledger([self.row(result=dict(success=True,safe_success=True,violations=1,time=10.))])
        c=build([self.root])['campaigns'][0];self.assertFalse(c['rows']);self.assertTrue(c['warnings'])

    def test_unequal_physics_cannot_be_a_comparable_safe_gain(self):
        from omr.reporting import build
        self.design();self.ledger([self.row(result=dict(success=False,violations=0,time=10.)),self.row('candidate',physical_sha256='other')])
        p=build([self.root])['campaigns'][0]['pairs'][0]
        self.assertEqual(p['delta'],1);self.assertFalse(p['comparable']);self.assertIn('physical:different',p['caveats'])

    def test_validation_not_run_is_not_counted_as_failed_missions(self):
        from omr.reporting import build
        self.save('plan.json',dict(protocol='operating_checkpoint_v1',id='p',cfg_sha256='cfg',strategy='omr',cfg={},
             preservation_entries=[{'case':self.case}],validation_cases=[self.case],horizon_s=160.))
        self.save('qualification.json',dict(qualified=False,validation_metrics=None))
        self.ledger([self.row(plan_id='p',cfg_sha256='cfg',split='preservation',index=0)])
        c=build([self.root])['campaigns'][0]
        validation=next(g for g in c['groups'] if g['phase']=='validation')
        self.assertEqual(c['expected'],2);self.assertEqual(validation['completed'],0)
        self.assertEqual(validation['expected'],1);self.assertEqual(validation['failures'],{})

    def test_calibration_phase_and_candidate_denominator_are_preserved(self):
        from omr.reporting import build
        self.save('study.json',dict(id='s',cases={'tuning':[self.case]},candidates=[dict(id='x',strategy='omr',cfg={})],horizon_s=160.))
        row=self.row(candidate_id='x',phase='tuning');row.pop('profile')
        self.ledger([row],'tuning.jsonl')
        c=build([self.root])['campaigns'][0]
        self.assertEqual(c['kind'],'parameter_study_phase');self.assertEqual(c['expected'],1)
        self.assertEqual(c['rows'][0]['arm'],'x/omr')

    def test_learning_evaluation_summary_is_not_a_second_ledger(self):
        from omr.reporting import build
        self.save('metadata.json',dict(task_version='task',cases=[self.case],cfg={}))
        row=self.row();self.ledger([row],'evaluation_episodes.jsonl');self.save('evaluation.json',dict(results=[row]))
        self.assertEqual(build([self.root])['totals']['executions'],1)

    def test_dataset_metrics_are_not_mission_successes(self):
        from omr.reporting import build
        self.save('dataset.json',dict(metrics={'mIoU':.7,'accuracy':.8}))
        r=build([self.root]);self.assertEqual(r['totals']['executions'],0)
        self.assertEqual(r['auxiliary'][0]['type'],'dataset_metrics')

    def test_overlapping_input_roots_do_not_double_count(self):
        from omr.reporting import build
        self.design();self.ledger([self.row()])
        self.assertEqual(build([self.root,self.root/'episodes.jsonl'])['totals']['executions'],1)

    def test_embedded_metadata_cannot_close_the_json_script(self):
        from omr.reporting import build,write_report
        self.design();self.ledger([self.row()]);r=build([self.root],notes={'summary':'</script><script>alert(1)</script>'})
        file=write_report(r,self.root/'out');html=file.read_text()
        self.assertNotIn('</script><script>alert(1)</script>',html)
        self.assertIn('\\u003c/script>',html)

    def test_legacy_recipe_ids_do_not_collapse_different_cases(self):
        from omr.reporting import canonical_case
        a=canonical_case(dict(id='a',legacy_kind='mixed',seed=1))
        b=canonical_case(dict(id='b',legacy_kind='mixed',seed=2))
        self.assertNotEqual(a[0],b[0]);self.assertEqual(a[1],'mixed/1')

    def test_ledger_cannot_read_artifacts_outside_its_campaign(self):
        from omr.reporting import build
        self.design();self.ledger([self.row(action_log='../private.actionlog.jsonl')])
        campaign=build([self.root])['campaigns'][0]
        self.assertTrue(any('outside campaign' in x for x in campaign['warnings']))
        self.assertFalse(campaign['rows'][0]['evidence'])

    def test_probe_cache_identity_changes_when_belief_bytes_change(self):
        from omr.reporting import probe_signature
        self.save('state.json',dict(pose=[0,0,0]))
        p=self.root/'state.npz';p.write_bytes(b'belief one')
        first=probe_signature(self.root,'state.json')
        p.write_bytes(b'belief two')
        self.assertNotEqual(first,probe_signature(self.root,'state.json'))

    def test_reused_report_output_does_not_keep_stale_generated_figures(self):
        from omr.reporting import build,write_report
        self.design();self.ledger([self.row()])
        figures=self.root/'out/figures';figures.mkdir(parents=True)
        stale=figures/'controller_footprint.png';stale.write_bytes(b'stale')
        personal=figures/'personal.png';personal.write_bytes(b'keep')
        write_report(build([self.root]),self.root/'out')
        self.assertFalse(stale.exists());self.assertTrue(personal.exists())

    def test_zip_parent_traversal_is_rejected(self):
        import zipfile
        from omr.reporting import unpack
        path=self.root/'bad.zip'
        with zipfile.ZipFile(path,'w') as z:z.writestr('../outside.txt','bad')
        with self.assertRaises(ValueError):unpack(path,self.root/'extract')



class Stage2AContracts(unittest.TestCase):
    def test_orthogonal_switches_preserve_inheritance_and_allow_isolation(self):
        from omr.configuration import enabled
        for route_name in ('reference','layered'):
            cfg=dict(route_contract=route_name)
            for key in ('checked_turns','near_field_obs','monitor_corrected_writes'):
                self.assertEqual(enabled(cfg,key),route_name=='layered')
                self.assertTrue(enabled(dict(cfg,**{key:'on'}),key))
                self.assertFalse(enabled(dict(cfg,**{key:'off'}),key))
        with self.assertRaises(ValueError):configuration.load(overrides={'checked_turns':True})

    def test_archived_configs_accept_only_additive_defaults(self):
        cfg=configuration.load()
        for key in configuration.STAGE2A_KEYS:cfg.pop(key)
        self.assertTrue(configuration.compatible_resolved(cfg))
        cfg.pop('v_max')
        self.assertFalse(configuration.compatible_resolved(cfg))

    def test_layer_cache_reuses_and_invalidates_on_evidence_and_dirty_refresh(self):
        b=flat(derived_layer_cache=True);a=f.layers(b);self.assertIs(a,f.layers(b))
        before=b.version;b.mobility_exclusion[b.xy_to_ij(3,0)]=True;b.invalidate_reads()
        self.assertGreater(b.version,before)
        changed=f.layers(b);self.assertIsNot(changed,a);self.assertTrue(changed[2][b.xy_to_ij(3,0)])
        b._dirty=True
        self.assertIsNot(changed,f.layers(b))

    def test_raw_capture_matches_existing_sensor_weights_and_cell_statistics(self):
        b=flat();cell=b.xy_to_ij(0,0);points=np.array([[0,0,1.],[.1,0,1.2],[3,0,9.]])
        cap=FailureCapture('unused',[cell]);cap.observe_lidar(points,np.zeros(3),.2,b)
        raw=np.asarray(cap.raw_lidar[cell]);self.assertEqual(raw.shape,(2,3))
        np.testing.assert_array_equal(raw[:,1],points[:2,2])
        np.testing.assert_allclose(raw[:,2],1/(.03+.006*np.linalg.norm(points[:2],axis=1))**2)
        self.assertEqual(cap.finish({'safe_success':True}),[])

    def test_checkpoint_worker_retains_diagnostics_and_failure_artifact_paths(self):
        import types
        result=dict(success=False,violations=1,failure='controller_blocked',time=1.,distance=0.,hazard_time=0.,wall=.1,
            critical_causes=dict(rock=1,soft=0,slope=0,union=1),controller_stop_reason='rotation_unverified_or_blocked',
            n_mobility_returns=1,retreat_contacts=[dict(time_s=.3,xy=[1.,2.])])
        fake=types.ModuleType('omr.runner');fake.run_episode=lambda **kw:(result,{},None)
        plan=ck.make_plan(ROOT/'configs/repaired_default.json',['none']);job=ck.jobs(plan)[0]
        job['capture_prefix']='unused'
        cap=SimpleNamespace(finish=lambda value:['failure_terminal.npz'])
        from contextlib import nullcontext
        with patch.dict(sys.modules,{'omr.runner':fake}), patch.object(c,'make_world',return_value=(None,job['expected_physical'])), \
             patch('omr.snapshots.capturing',return_value=nullcontext(cap)):
            row=ck.execute_job((plan,job))
        self.assertEqual(row['status'],'complete',row.get('traceback'))
        self.assertEqual(row['failure_snapshots'],['failure_terminal.npz'])
        self.assertEqual(row['result']['crit_rock'],1)
        self.assertEqual(row['result']['controller_reason'],'rotation_unverified_or_blocked')
        self.assertNotIn('capture_prefix',row)

    def test_raw_capture_is_bounded_and_overflow_is_explicit(self):
        b=flat();cell=b.xy_to_ij(0,0);cap=FailureCapture('unused',[cell])
        cap.observe_lidar(np.zeros((65538,3)),np.zeros(3),0,b)
        self.assertEqual(len(cap.raw_lidar[cell]),65536);self.assertEqual(cap.raw_drops[cell],2)
        with self.assertRaises(ValueError):FailureCapture('unused',[(i,i) for i in range(9)])

    def test_mission_projection_preserves_reasons_causes_and_contacts(self):
        entry=ms.load_suite()[0]
        result=dict(success=False,violations=3,failure='controller_blocked',time=1.,distance=0.,hazard_time=0.,wall=.1,
            critical_causes=dict(rock=2,soft=1,slope=0,union=3),controller_stop_reason='rotation_unverified_or_blocked',
            n_mobility_returns=1,retreat_contacts=[dict(time_s=.3,xy=[1.,2.])])
        row=ms.record(0,entry,result)
        self.assertEqual(row['crit_rock'],2);self.assertEqual(row['retreat_contacts_xy'],[[1.,2.]])
        self.assertEqual(row['controller_reason'],'rotation_unverified_or_blocked')
        result.pop('critical_causes');self.assertIsNone(ms.record(0,entry,result)['crit_rock'])

    def test_worker_thread_scope_restores_parent_even_after_error(self):
        from omr.runtime import numerical_threads
        with patch.dict(os.environ,{'OMP_NUM_THREADS':'7'}):
            with self.assertRaises(RuntimeError):
                with numerical_threads():
                    self.assertEqual(os.environ['OMP_NUM_THREADS'],'1');raise RuntimeError('test')
            self.assertEqual(os.environ['OMP_NUM_THREADS'],'7')

    def test_return_bound_preserves_best_score_action_path_and_ties(self):
        belief=SimpleNamespace(cfg={},xy_to_ij=lambda *p:(0,0))
        forward=pl.Plan([],np.array([[0.,0.],[10.,0.]]),1,0,[],[])
        points=[SimpleNamespace(index=-1,xy=(-1.,0.)),SimpleNamespace(index=-1,xy=(-2.,0.))]
        def run(enabled):
            belief.cfg['dp_bound_pruning']=enabled
            scores=iter([100.,90.,10.,20.,50.,1.])
            with patch.object(pl,'evaluate_path',side_effect=lambda *a,**k:(next(scores),0.,0.,False)), \
                 patch.object(pl,'plan_path',return_value=forward) as query, \
                 patch.object(pl,'corridor_mask',return_value=None), \
                 patch.object(mon,'_starts_with_uturn',return_value=False), \
                 patch.object(mon,'_traversed_segment_back',return_value=np.array([[0.,0.],[-1.,0.]])):
                decision=mon.meta_decide(belief,forward,0,(0.,0.,0.),[],points,(10.,0.),0,feasibility_mode='checked')
                return decision,query.call_count
        old,n_old=run(False);new,n_new=run(True)
        self.assertEqual((old.action,old.J_cont,old.J_revise,old.J_revert),(new.action,new.J_cont,new.J_revise,new.J_revert))
        np.testing.assert_array_equal(old.plan.path_xy,new.plan.path_xy)
        self.assertEqual((n_old,n_new),(3,2))

    def test_urdf_geometry_audit_does_not_confuse_envelope_with_body_union(self):
        from omr.stage2a import geometry_audit
        audit=geometry_audit(configuration.load())
        self.assertEqual(len(audit['urdf_collision_shapes']),6)
        self.assertAlmostEqual(audit['urdf_envelope_half_extents'][0],.5037)
        self.assertGreater(audit['edt_anywhere_in_cell_threshold_m'],audit['padded_tracker_circumradius_m'])

    def test_checkpoint_without_readiness_blocks_before_native_import(self):
        plan=ck.make_plan(ROOT/'configs/repaired_default.json',['none'])
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/'plan.json';ck.write_atomic(path,plan)
            with patch('scripts.checkpoint.c.doctor') as doctor:
                with self.assertRaisesRegex(ValueError,'Preservation BLOCKED'):run_plan(plan,path,1)
                doctor.assert_not_called()


class DevelopmentGateContracts(unittest.TestCase):
    def setUp(self):
        from omr import stage2a as st2,stack_experiments as stacks
        self.st2=st2;self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
        self.plan=stacks.design(stacks.saved_cases(ms.DEFAULT_SUITE,','.join(map(str,st2.DEV_INDICES))),
            ('reference','stage1_candidate'),strategies=('omr','reactive','periodic'))
        self.rows=[]
        for job in stacks.jobs(self.plan):
            self.rows.append(dict(**job,design_id=self.plan['id'],status='complete',actual_source_sha256='fixture-only',
                environment={'fixture':True},physical_sha256=job['case']['physical_sha256'],
                result=dict(success=True,violations=0,safe_success=True,time=10.,hazard_time=0.,failure=None,energy={'positive_work_j':100.})))
        self.save()

    def tearDown(self):self.temp.cleanup()
    def save(self):
        c.write_json(self.root/'design.json',self.plan)
        (self.root/'episodes.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in self.rows))
    def gate(self):
        self.save();return self.st2.development_gate(self.root,self.root,'stage1_candidate')

    def test_complete_fixed_panel_passes_and_manifest_binds_configuration(self):
        gate=self.gate();self.assertTrue(gate['passed']);self.assertEqual(gate['periodic_both_safe'],24)
        file=self.root/'gate.json';c.write_json(file,gate)
        self.st2.verify_gate(file,self.plan['profiles']['stage1_candidate'])
        with self.assertRaises(ValueError):self.st2.verify_gate(file,self.plan['profiles']['reference'])
        gate['passed']=False;c.write_json(file,gate)
        with self.assertRaises(ValueError):self.st2.verify_gate(file,self.plan['profiles']['stage1_candidate'])

    def test_passing_gate_creates_prospective_plan_with_selection_history(self):
        from scripts.checkpoint import main
        gate=self.gate();file=self.root/'gate.json';c.write_json(file,gate)
        cfg=self.root/'candidate.json';c.write_json(cfg,self.plan['profiles']['stage1_candidate'])
        out=self.root/'checkpoint_plan'
        self.assertEqual(main(['plan','--cfg-file',str(cfg),'--development','none',
                               '--development-gate',str(file),'--out',str(out)]),0)
        plan=c.read_json(out/'plan.json');ck.validate_plan(plan)
        self.assertTrue(plan['development_readiness']['passed'])
        self.assertEqual(plan['development_readiness']['id'],gate['id'])
        self.assertIn('Development gate selection',[x['role'] for x in plan['development_history']])

    def test_safe_goal_threshold_does_not_hide_one_retention_loss(self):
        row=next(r for r in self.rows if r['case']['family']=='saved_001' and r['profile']=='stage1_candidate' and r['strategy']=='omr')
        row['result'].update(success=False,safe_success=False,failure='timeout')
        gate=self.gate();self.assertFalse(gate['passed']);self.assertTrue(gate['criteria']['omr_safe_22_of_24'])
        self.assertEqual(gate['retention_losses'],[dict(index=1,policy='omr')])

    def test_periodic_efficiency_gate_excludes_unpaired_failures(self):
        for row in self.rows:
            if row['profile']=='stage1_candidate' and row['strategy']=='periodic':row['result']['time']=11.
        self.assertIn('periodic_paired_safe_time',self.gate()['failed_gates'])

    def test_missing_work_is_unknown_and_blocks_efficiency_gate(self):
        row=next(r for r in self.rows if r['profile']=='stage1_candidate' and r['strategy']=='periodic')
        row['result']['energy']={}
        self.assertIsNone(self.gate()['periodic_work_ratio']);self.assertFalse(self.gate()['passed'])

    def test_missing_job_and_environment_mismatch_are_rejected(self):
        saved=self.rows.pop()
        with self.assertRaisesRegex(ValueError,'72 completed'):self.gate()
        self.rows.append(saved);saved['environment']={'different':True}
        with self.assertRaisesRegex(ValueError,'matched recorded environments'):self.gate()

    def test_foreign_case_identity_is_rejected(self):
        self.rows[0]['case']=dict(self.rows[0]['case'],id='foreign')
        with self.assertRaises(ValueError):self.gate()


class ConsolidatedRepairTests(unittest.TestCase):
    """Regression contracts for the release; no simulator success assertions."""
    def test_lattice_derivation_and_configuration_guard(self):
        hard,d=f.lattice_geometry({},.5)
        self.assertEqual(int(hard.sum()),9)
        k=len(d)//2
        self.assertAlmostEqual(d[k,k+2],.75)
        self.assertAlmostEqual(d[k+1,k+2],np.hypot(.75,.25))
        with self.assertRaisesRegex(ValueError,'heading-dependent'):
            f.lattice_geometry({'footprint_length_m':2.},.5)
        with self.assertRaises(ValueError):configuration.load(overrides={'geometry_contract':True})

    def test_polygon_square_clearance_padding_and_rotated_body(self):
        b=flat(geometry_contract=True);rock=np.zeros((b.N,b.N),bool)
        rock[b.xy_to_ij(1.,0.)]=True
        with patch.object(b,'measured_obstacles',return_value=rock):
            bare=FootprintValidator(b,dict(b.cfg,footprint_margin_m=0.))
            pad=FootprintValidator(b,b.cfg)
            self.assertTrue(bare.valid([[.1,0,0]])[0]);self.assertFalse(pad.valid([[.1,0,0]])[0])
            self.assertAlmostEqual(bare.clearance((.1,0,0)),.05)
            self.assertFalse(bare.valid([[.4,0,np.pi/4]])[0])
            self.assertFalse(bare.valid([[np.nan,0,0]])[0])

    def test_clear_fractional_pose_connects_without_reopening_rounded_node(self):
        b=flat(geometry_contract=True);rock=np.zeros((b.N,b.N),bool)
        rock[b.xy_to_ij(0,0)]=True
        # Rounded (.5,.5) overlaps the rock; (.74,.74) is actually body-clear.
        xy=(.74,.74);yaw=np.pi/4;b.execution_pose=(*xy,yaw)
        with patch.object(b,'measured_obstacles',return_value=rock):
            self.assertTrue(FootprintValidator(b,dict(b.cfg,footprint_margin_m=0.)).valid([[*xy,yaw]])[0])
            cost=np.where(b.lethal_mask(),-1.,1.)
            self.assertLess(cost[b.xy_to_ij(*xy)],0.)
            options=f.connector_options(b,xy,cost,incoming_yaw=yaw,allow_start_exit=True)
            self.assertTrue(options)
            self.assertTrue(all(cost[cell]>=0 for _,cell,_ in options))
            self.assertFalse(f.connector_options(b,(0,0),cost,incoming_yaw=0.,allow_start_exit=True))

    def test_motion_sampling_includes_rotation_and_fine_translation(self):
        states=f.motion_samples((0,0),(1,0),np.pi)
        self.assertLessEqual(np.linalg.norm(np.diff(states[:,:2],axis=0),axis=1).max(),.0500001)
        self.assertLessEqual(np.abs(np.diff(states[:,2])).max(),np.deg2rad(5)+1e-8)
        np.testing.assert_allclose(states[-1,:2],(1,0))

    def test_raw_slope_and_future_anchor_stay_hard_in_geometry_mode(self):
        b=flat(geometry_contract=True);cell=b.xy_to_ij(0,0)
        values=np.zeros((b.N,b.N));values[cell]=.5
        with patch.object(b,'p_lethal_slope',return_value=values):
            self.assertFalse(f.screen_path(b,[(0,0),(3,0)],(0,0),allow_start_exit=True).ok)
        b.failed_exclusion[cell]=True;b.cfg['failed_attempt_memory']=True;b.touch_mobility()
        self.assertFalse(f.screen_path(b,[(0,0),(3,0)],(0,0),allow_start_exit=False).ok)
        self.assertTrue(f.screen_path(b,[(0,0),(3,0)],(0,0),allow_start_exit=True).ok)
        self.assertFalse(f.screen_path(b,[(3,0),(0,0)],(0,0),allow_start_exit=True).ok)

    def test_unqualified_started_retreat_writes_separate_memory(self):
        b=flat(failed_attempt_memory=True,mobility_avoidance_mode='core_plus_soft')
        r=MobilityRecovery(b,b.cfg);r.last_proprio=prop(yaw_rate=1.);r.last_time=1.
        with patch.object(r,'choose_backtrack',return_value=np.array([[0.,0.],[-3.,0.]])),patch.object(r,'geometry_clear',return_value=True),patch.object(r,'retreat_command',return_value=(-.6,0.)):
            r.start(1.,(0,0,0))
        self.assertEqual(r.retreats_started,1);self.assertTrue(b.failed_exclusion.any())
        self.assertFalse(b.mobility_exclusion.any());self.assertFalse(b.failed_departures[-1]['qualified'])

    def test_memory_needs_subsequent_sustained_actual_cell_firm_passage(self):
        b=flat(failed_attempt_memory=True);b.remember_failed_departure((0,0,0),2.,False)
        cell=b.xy_to_ij(.5,0);other=b.xy_to_ij(1,0)
        b.revise_failed_passage((.5,0),1.);b.revise_failed_passage((.5,0),1.3)
        self.assertTrue(b.failed_exclusion[cell])
        for t in (3.,3.1,3.2):b.revise_failed_passage((.5,0),t)
        self.assertFalse(b.failed_exclusion[cell]);self.assertTrue(b.failed_exclusion[other])
        self.assertEqual(b.failed_cost[cell],0.)
        old=int(b.failed_exclusion.sum());b.remember_failed_departure((0,0,0),4.,False)
        self.assertGreater(b.failed_exclusion.sum(),old)

    def test_nonfirm_interrupts_memory_revision_and_reverse_never_firm(self):
        from omr.contracts import traction_evidence
        b=flat(failed_attempt_memory=True,firm_history_consistent=True);r=MobilityRecovery(b,b.cfg)
        b.remember_failed_departure((0,0,0),1.,False);cell=b.xy_to_ij(.5,0)
        r.remember(2.,(.5,0,0),prop(slip_ema=.05));r.remember(2.1,(.5,0,0),prop(slip_ema=.5))
        r.remember(2.2,(.5,0,0),prop(slip_ema=.05))
        self.assertTrue(b.failed_exclusion[cell])
        self.assertFalse(traction_evidence(prop(v=-.5,slip_ema=.01),b.cfg).firm)
        ev=traction_evidence(prop(v=1.,yaw_rate=1.,slip_ema=.1),b.cfg,command=1.)
        self.assertTrue(ev.progress);self.assertFalse(ev.firm)

    def test_local_cost_is_spatial_qualified_timestamped_and_leaves_prior(self):
        b=flat(omr_local_revision_cost=True);prior=b.L_post.copy();before=b.cost_maps()
        self.assertFalse(b.local_traction_observation((0,0,0),prop(yaw_rate=1.),2.))
        self.assertTrue(b.local_traction_observation((0,0,0),prop(slip_ema=.6),2.))
        value=b.local_revision_slip.copy()
        b.local_traction_observation((0,0,0),prop(slip_ema=.1),1.)
        np.testing.assert_array_equal(value,b.local_revision_slip)
        after=b.cost_maps();np.testing.assert_array_equal(prior,b.L_post)
        far=b.xy_to_ij(5,0);near=b.xy_to_ij(0,0)
        self.assertEqual(before[0][far],after[0][far]);self.assertNotEqual(before[0][near],after[0][near])

    def test_guard_new_conflict_has_bounded_observation_without_motion(self):
        from omr.executive import ExecutionGuard
        b=flat(geometry_contract=True,bounded_execution=True);g=ExecutionGuard(b,b.cfg)
        strategy=SimpleNamespace(replan=lambda *x:False);recovery=SimpleNamespace(state='driving')
        self.assertEqual(g.filter(0,(0,0,0),(.5,0),strategy,recovery),(.5,0.))
        b.geometry_slope[b.xy_to_ij(0,0)]=60
        self.assertEqual(g.filter(.1,(0,0,0),(.5,0),strategy,recovery),(0.,0.))
        self.assertIsNone(g.failure)
        g.filter(2.1,(0,0,0),(.5,0),strategy,recovery)
        self.assertEqual(g.failure,'halted_belief_body_conflict')
        self.assertNotIn('raw_body_invariant_breaches',b.mechanism_counts)

    def test_guard_known_geometry_violation_stops_and_transient_observation_clears(self):
        from omr.executive import ExecutionGuard
        b=flat(geometry_contract=True);g=ExecutionGuard(b,b.cfg)
        strategy=SimpleNamespace(replan=lambda *x:False);recovery=SimpleNamespace(state='driving')
        b.geometry_slope[b.xy_to_ij(3,0)]=60
        g.filter(0,(0,0,0),(0,0),strategy,recovery)
        g.filter(.1,(3,0,0),(.5,0),strategy,recovery)
        self.assertEqual(g.failure,'execution_body_invariant')
        g=ExecutionGuard(b,b.cfg);g.filter(0,(0,0,0),(.5,0),strategy,recovery)
        b.geometry_slope[b.xy_to_ij(0,0)]=60;g.filter(.1,(0,0,0),(.5,0),strategy,recovery)
        b.geometry_slope[b.xy_to_ij(0,0)]=0
        self.assertEqual(g.filter(.2,(0,0,0),(.5,0),strategy,recovery),(.5,0.))
        self.assertEqual(b.mechanism_counts['body_conflicts_cleared_by_observation'],1)

    def test_guard_bounds_zero_hold_and_stuck_turn_but_allows_normal_turn(self):
        from omr.executive import ExecutionGuard
        for command in ((0,0),(0,.4)):
            b=flat(geometry_contract=True);g=ExecutionGuard(b,b.cfg)
            strategy=SimpleNamespace(replan=lambda *x:False);recovery=SimpleNamespace(state='driving')
            for t in np.arange(0,15.1,.1):g.filter(float(t),(0,0,0),command,strategy,recovery)
            self.assertEqual(g.failure,'halted_no_validated_progress')
        g=ExecutionGuard(b,b.cfg);self.assertEqual(g.filter(0,(0,0,0),(0,.4),strategy,recovery),(0.,.4))
        self.assertEqual(g.filter(4,(0,0,.8),(0,.4),strategy,recovery),(0.,.4))

    def test_guard_escape_is_latched_revalidated_and_improves_clearance(self):
        from omr.executive import ExecutionGuard
        b=flat(geometry_contract=True);g=ExecutionGuard(b,b.cfg)
        rock=np.zeros((b.N,b.N),bool);rock[b.xy_to_ij(1,0)]=True
        strategy=SimpleNamespace(replan=lambda *x:False);recovery=SimpleNamespace(state='driving')
        with patch.object(b,'measured_obstacles',return_value=rock):
            for t in (0.,1.):g.filter(t,(.1,0,0),(0,0),strategy,recovery)
            cmd=g.filter(2.,(.1,0,0),(0,0),strategy,recovery)
            self.assertNotEqual(cmd,(0.,0.));self.assertEqual(g.escapes,1)
            self.assertEqual(g.filter(2.1,(.08,0,0),(0,0),strategy,recovery),cmd)
            self.assertEqual(g.escapes,1)
            b.geometry_slope[b.xy_to_ij(.08,0)]=60
            self.assertEqual(g.filter(2.2,(.08,0,0),cmd,strategy,recovery),(0.,0.))

    def test_caches_include_geometry_and_memory_configuration(self):
        b=flat(geometry_contract=True,derived_layer_cache=True)
        a=f.layers(b);b.invalidate_reads();self.assertTrue(all(x is y for x,y in zip(a,f.layers(b))))
        b.cfg['failed_attempt_memory']=True;b.failed_exclusion[b.xy_to_ij(2,0)]=True;b.touch_mobility()
        self.assertTrue(f.layers(b)[2][b.xy_to_ij(2,0)])
        b.cfg['footprint_length_m']=2.
        with self.assertRaises(ValueError):f.layers(b)

    def test_profile_changes_are_exactly_declared_and_comparators_are_shared(self):
        from omr.stack_experiments import profile
        manifest=json.loads((ROOT/'configs/consolidated_profiles.json').read_text())
        base=profile(manifest['base']);candidate=profile(manifest['candidate'])
        for name,declared in manifest['profiles'].items():
            cfg=profile(name)
            self.assertEqual({k:v for k,v in cfg.items() if base[k]!=v},declared['changed_from_base'])
            self.assertEqual({k:v for k,v in cfg.items() if candidate[k]!=v},declared['changed_from_candidate'])
            self.assertFalse(cfg['derived_layer_cache']);self.assertFalse(cfg['dp_bound_pruning'])
        self.assertEqual(candidate['mobility_slip_threshold'],.3)
        self.assertEqual(candidate['patch_radius_m'],14.)

    def test_v1_provenance_stays_available_and_v2_includes_nested_files(self):
        from omr.calibration import source_identity
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);(root/'configs/experiments').mkdir(parents=True);(root/'omr').mkdir()
            q=root/'configs/experiments/p.json';q.write_text('{}')
            (root/'omr/report_template.html').write_text('first')
            a=source_identity(root);a2=source_identity(root,version=2)
            q.write_text('{"changed":true}')
            self.assertEqual(a,source_identity(root));self.assertNotEqual(a2,source_identity(root,version=2))
            self.assertNotIn('version',a);self.assertEqual(a2['version'],2)

    def test_campaign_stops_software_invariant_but_counts_bounded_halt(self):
        from scripts.compare_stack import stop_reason
        self.assertEqual(stop_reason({'status':'error'}),'software_error')
        self.assertEqual(stop_reason({'status':'complete','result':{'failure':'execution_body_invariant'}}),'raw_body_invariant_breach')
        self.assertIsNone(stop_reason({'status':'complete','result':{'failure':'halted_belief_body_conflict'}}))



class VerificationOracleTests(unittest.TestCase):
    def test_sparse_graph_reconstructs_exact_diagonal_and_forbids_negative_cells(self):
        from omr.verification import sparse_search
        cost=np.ones((3,3));solver,d=sparse_search(cost,(0,0),[(2,2)])
        self.assertAlmostEqual(d[2,2],2*np.sqrt(2));self.assertEqual(solver.traceback((2,2)),[(0,0),(1,1),(2,2)])
        cost[1,:]=-1.;solver,d=sparse_search(cost,(0,0),[(2,2)])
        self.assertFalse(np.isfinite(d[2,2]))
        with self.assertRaises(ValueError):solver.traceback((2,2))

    def test_resume_reverse_sample_is_not_firm_and_handoff_precedes_reset(self):
        from omr.strategies import OMR
        b=flat(firm_history_consistent=True,omr_contradiction_handoff=True,omr_local_revision_cost=True)
        recovery=MobilityRecovery(b,b.cfg);recovery.state='replan';recovery.anchor=np.array([0.,0.])
        recovery.last_proprio=prop(v=-.5,v_wheel=-.5,slip_ema=.05)
        self.assertTrue(recovery.resume(2.,(0,0,0),SimpleNamespace(replan=lambda *args:True)))
        self.assertFalse(recovery.history[-1]['firm'])
        s=OMR(b,(5,0),b.cfg);s.plan=route(b,[(0,0),(1,0),(5,0)])
        s.mobility_recovery=SimpleNamespace(history=[dict(xy=np.array([0,0]))])
        s.monitor.c_slip.S=4.
        event=dict(pose=[2,0,0],proprio=prop(slip_ema=.6),time_s=1.,qualified=True)
        def decide(*args):
            self.assertEqual(s.monitor.c_slip.S,4.)
            self.assertTrue(np.isfinite(b.local_revision_slip[b.xy_to_ij(2,0)]))
        with patch.object(s,'decide',side_effect=decide) as hook:
            self.assertTrue(s.after_contradiction(event,2.,(0,0,0)))
            self.assertEqual(hook.call_args.args[-1],'mobility_contact')

    def test_local_risk_reaches_selector_cost_without_rewriting_global_belief(self):
        b=flat(omr_local_revision_cost=True);path=np.array([(x,0.) for x in np.arange(0,2,.5)])
        before=pl.evaluate_path(b,path);prior=b.L_post.copy()
        b.local_traction_observation((0,0,0),prop(slip_ema=.8),2.)
        after=pl.evaluate_path(b,path)
        self.assertNotEqual(before[2],after[2]);np.testing.assert_array_equal(prior,b.L_post)
        a=mon.snapshot(b,route(b,path),2.)
        self.assertTrue(a.local_traction)


class TerrainProfileContracts(unittest.TestCase):
    """Real map/statistics contracts; fixture outcomes are never mission evidence."""
    def setUp(self):
        from omr import profiling as pr
        self.pr=pr
        self.cfg=configuration.load(ROOT/'configs/experiments/profiling_reference.json')

    def belief(self):
        return BeliefMap(9,.5,cfg=self.cfg)

    def sample(self,b=None,t=0.,x=0.,y=0.,**overrides):
        p=prop(**overrides)
        r=self.pr.precontact_sample(b or self.belief(),(x,y,0.),p,t,True)
        r['native_contact_applied']=1
        return r

    def context(self,traverse='scout0',phase='scout',arm='cleared'):
        return dict(world_id='world',stack_id='fixture-not-native',config_hash=self.pr.digest(self.cfg),
            evaluator_id=self.pr.EVALUATOR,traverse_id=traverse,phase=phase,
            memory_condition=arm,sensor_seed=10,travel_direction='east')

    def contact(self,**overrides):
        return dict(dict(traverse_id='scout0',iy=4,ix=4,x_m=0.,y_m=0.,slip_mean=.6,
                         eligible_count=10,qualified=True),**overrides)

    def memory(self,contacts=None):
        return self.pr.ContactMemory('world',self.pr.digest(self.cfg),9,.5,
                                     [self.contact()] if contacts is None else contacts)

    def test_unknown_reverse_turn_nan_and_bad_range_never_qualify(self):
        self.assertEqual(self.pr.eligibility({'slip_ema':.5},self.cfg),(False,'unknown_missing_measurement'))
        for p in [prop(v_wheel=-1.),prop(yaw_rate=1.),prop(slip_valid=False),
                  prop(roll=float('nan')),prop(slip_ema=1.2)]:
            self.assertFalse(self.pr.eligibility(p,self.cfg)[0])
        self.assertTrue(self.pr.eligibility(prop(),self.cfg)[0])

    def test_precontact_sample_is_aligned_and_does_not_refresh_or_update(self):
        b=self.belief();before=(b.a_soft.copy(),b.a_firm.copy(),b.version,b._dirty)
        with patch.object(b,'refresh',side_effect=AssertionError('passive observer refreshed map')):
            row=self.sample(b=b,t=.2,x=.5)
        self.assertEqual((row['t_s'],row['x_m'],row['iy'],row['ix']),(.2,.5,4,5))
        np.testing.assert_array_equal(before[0],b.a_soft);np.testing.assert_array_equal(before[1],b.a_firm)
        self.assertEqual(before[2:],(b.version,b._dirty))

    def test_out_of_map_is_rejected_instead_of_clipped_to_boundary(self):
        with self.assertRaises(ValueError):self.pr.grid_cell(20.,0.,9,.5)
        with self.assertRaises(ValueError):self.pr.grid_cell(float('nan'),0.,9,.5)

    def test_one_contact_vote_per_cell_per_traverse_and_mean_is_correct(self):
        with tempfile.TemporaryDirectory() as tmp:
            r=self.pr.ObservationRecorder(Path(tmp)/'samples.csv',context=self.context(),start=(-1,0,0),goal=(1,0))
            try:
                r(self.sample(t=0.,slip_ema=.2));r(self.sample(t=.1,slip_ema=.8))
                rows=r.contacts()
                self.assertEqual(len(rows),1);self.assertEqual(rows[0]['eligible_count'],2)
                self.assertAlmostEqual(rows[0]['slip_mean'],.5)
                self.assertEqual(r.profiles()[0]['distinct_traverse_count'],1)
                with self.assertRaises(ValueError):r(self.sample(t=.1))
            finally:r.close()

    def test_qualified_but_not_applied_sample_is_not_persisted(self):
        with tempfile.TemporaryDirectory() as tmp:
            r=self.pr.ObservationRecorder(Path(tmp)/'samples.csv',context=self.context(),start=(-1,0,0),goal=(1,0))
            row=self.sample();row['native_contact_applied']=0
            try:r(row);self.assertEqual(r.contacts(),[])
            finally:r.close()

    def test_memory_reuses_native_update_and_does_not_copy_other_state(self):
        actual=self.belief();expected=self.belief()
        before={k:getattr(actual,k).copy() for k in ('w_sum','n_obs','slope_floor','mobility_exclusion','failed_cost')}
        self.memory().apply(actual,'world');expected.update_proprio(0.,0.,.6)
        for k in ('a_soft','a_firm','L_post'):np.testing.assert_array_equal(getattr(actual,k),getattr(expected,k))
        for k,v in before.items():np.testing.assert_array_equal(v,getattr(actual,k))

    def test_memory_validates_entire_batch_before_first_write(self):
        b=self.belief();original=b.a_soft.copy()
        for memory,world in [(self.memory(),'other'),
            (self.memory([self.contact(),self.contact(traverse_id='scout1',slip_mean=float('nan'))]),'world'),
            (self.memory([self.contact(),self.contact()]),'world'),
            (self.memory([self.contact(qualified=False)]),'world'),
            (self.memory([self.contact(ix=3)]),'world')]:
            with self.assertRaises(ValueError):memory.apply(b,world)
            np.testing.assert_array_equal(original,b.a_soft)
        b.cfg=dict(b.cfg,contact_weight=7.)
        with self.assertRaises(ValueError):self.memory().apply(b,'world')

    def test_memory_roundtrip_has_no_geometry_or_truth_payload(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'memory.json';self.memory().save(p)
            loaded=self.pr.ContactMemory.load(p)
            self.assertEqual(loaded.contacts,self.memory().contacts)
            self.assertEqual(set(json.loads(p.read_text())),{'schema','world_id','config_hash','n','res','contacts','scope'})

    def test_world_key_allows_endpoint_changes_but_rejects_changed_physics_or_appearance(self):
        from omr.terrain import Terrain
        from dataclasses import replace
        t=Terrain('test',1,3,1.,np.zeros((3,3)),np.zeros((3,3)),np.zeros((3,3),bool),
            np.zeros((3,3),bool),(-1,0,0),(1,0))
        key=self.pr.world_identity(t)
        self.assertEqual(key,self.pr.world_identity(replace(t,start=(1,0,3.14),goal=(-1,0))))
        changed=replace(t,hidden=np.ones((3,3),bool))
        self.assertNotEqual(key,self.pr.world_identity(changed))

    def test_repeatability_weights_passes_equally_and_preserves_directions(self):
        rows=[]
        for tid,slip,count,direction in [('a',.2,100,'east'),('b',.8,1,'east'),('c',.9,1,'west')]:
            rows.append(dict(world_id='w',iy=1,ix=2,heading_bin=0,speed_bin='fast',
                phase='scout',travel_direction=direction,traverse_id=tid,slip_mean=slip,eligible_count=count))
        result=self.pr.repeatability(rows)
        east=next(r for r in result if r['travel_direction']=='east')
        self.assertAlmostEqual(east['mean_of_traverse_means'],.5)
        west=next(r for r in result if r['travel_direction']=='west')
        self.assertIsNone(west['between_traverse_sd'])
        with self.assertRaises(ValueError):self.pr.repeatability(rows+[rows[0]])

    def test_pairing_rejects_mismatched_conditions_and_incomplete_is_explicit(self):
        a=dict(world_id='w',delivery_id='q',phase='deliver',memory_condition='retained',sensor_seed=1,
            config_hash='c',evaluator_id='v1',scouting_id='s',start=[0,0,0],goal=[3,0],horizon_s=160,
            safe_success=True,penalized_time_s=10.)
        b=dict(a,memory_condition='cleared',safe_success=False,penalized_time_s=160.)
        self.assertEqual(self.pr.paired_outcomes([a])[0]['pair_status'],'incomplete')
        self.assertEqual(self.pr.paired_outcomes([a,b])[0]['safe_goal_delta'],1)
        with self.assertRaises(ValueError):self.pr.paired_outcomes([a,dict(b,sensor_seed=2)])
        with self.assertRaises(ValueError):self.pr.paired_outcomes([a,a])

    def test_frozen_query_uses_same_contacts_for_both_maps_without_query_updates(self):
        rows=[dict(eligible=1,world_id='world',phase='deliver',memory_condition='cleared',
                   x_m=0.,y_m=0.,slip_ema=.8,traverse_id='query',t_s=.1)]
        result=self.pr.fixed_query_scores(self.memory(),self.belief,rows,self.cfg)
        self.assertEqual(len(result),2);self.assertEqual(result[0]['slip_label'],result[1]['slip_label'])
        self.assertGreater(result[0]['p_soft'],result[1]['p_soft'])
        with self.assertRaises(ValueError):
            self.pr.fixed_query_scores(self.memory(),self.belief,[dict(rows[0],phase='scout')],self.cfg)

    def test_csv_records_with_optional_metrics_keep_union_of_columns(self):
        import csv
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'rows.csv';self.pr.write_csv(p,[{'phase':'scout'},{'phase':'deliver','total_time_s':3.}])
            with p.open() as f:rows=list(csv.DictReader(f))
            self.assertEqual(rows[0]['total_time_s'],'');self.assertEqual(rows[1]['total_time_s'],'3.0')

    def test_profile_plot_renders_identical_repeat_dispersion(self):
        from omr.profile_study import plot_profiles
        rows=[dict(world_id='fixture',phase='scout',traverse_id=f'world_scout_{j}',
            travel_direction='bearing_0.0_deg',iy=1,ix=i,heading_bin=0,speed_bin='0.3_to_1.0',
            eligible_count=1,x_m=float(i-1),y_m=0.,slip_mean=.1+j*.01,station_m=float(i))
            for j in range(2) for i in range(3)]
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)
            with patch('matplotlib.pyplot.close') as close:
                plot_profiles(out,rows,self.pr.repeatability(rows),{'fixture':(np.zeros((3,3)),1.)})
            fig=close.call_args.args[0]
            self.assertEqual(tuple(fig.axes[0].get_ylim()),(-1.,1.))
            import matplotlib.pyplot as plt
            plt.close(fig)
            for ext in ('png','svg'):
                self.assertGreater((out/f'terrain_profile_fixture.{ext}').stat().st_size,1000)

    def test_finite_plan_uses_disjoint_scout_query_seeds_and_correct_mission_cost(self):
        from omr.profile_study import create_plan,load_plan
        with tempfile.TemporaryDirectory() as tmp:
            directory=Path(tmp)/'plan'
            d=create_plan(directory,seeds=[1300008],variant='short_strip',appearance='hidden',
                cfg=self.cfg,passes=4,repeats=2,horizon=10.)
            self.assertEqual(d['scheduled_episodes'],8)
            seeds=d['worlds'][0]['sensor_seeds'];self.assertEqual(len(seeds),6)
            self.assertEqual(load_plan(directory/'design.json')['id'],d['id'])
            a=d['worlds'][0]['scout'][1]
            self.assertAlmostEqual(a['start'][2],np.arctan2(a['goal'][1]-a['start'][1],a['goal'][0]-a['start'][0]))
            with self.assertRaises(ValueError):create_plan(Path(tmp)/'bad',seeds=[1,1],variant='nominal',appearance='visible',cfg=self.cfg,passes=2,repeats=1,horizon=10.)

    def test_workflow_with_fixture_runner_charges_failed_scouting_and_resumes(self):
        from omr import profile_study as study
        import types
        fake=types.ModuleType('omr.runner');calls=[]
        def run(**kw):
            calls.append(kw)
            terrain=kw['terrain_override'];cfg=kw['cfg']
            b=BeliefMap(terrain.N,terrain.res,cfg=cfg)
            memory=kw['initial_contacts']
            if memory is not None:memory.apply(b,self.pr.world_identity(terrain))
            row=self.pr.precontact_sample(b,terrain.start,prop(slip_ema=.6),0.,True)
            b.update_proprio(terrain.start[0],terrain.start[1],.6)
            row['native_contact_applied']=1;kw['sample_cb'](row)
            return dict(success=np.bool_(False),safe_success=np.bool_(False),failure='timeout',violations=np.int64(0),
                time=np.float64(1.),capped_mission_time_s=10.,energy={'positive_work_j':np.float64(2.)},
                diagnostics={'nested':{'count':np.int64(3),'score':float('-inf')}}),{},terrain
        fake.run_episode=run
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/'fixture-only'
            study.create_plan(root,seeds=[1300008],variant='short_strip',appearance='hidden',
                cfg=self.cfg,passes=2,repeats=1,horizon=10.)
            with patch.dict(sys.modules,{'omr.runner':fake}),patch.object(study,'native_ready'),patch.object(study,'plot_profiles'):
                with patch('builtins.print'):
                    result=study.execute(root/'design.json')
                    self.assertTrue(result['complete']);self.assertEqual(len(calls),4)
                    self.assertEqual(calls[0]['kind'],'feshfesh')
                    self.assertEqual(calls[0]['seed'],calls[0]['terrain_override'].seed)
                    study.execute(root/'design.json');self.assertEqual(len(calls),4)
                    self.assertEqual(json.loads((root/'execution_002.json').read_text())['workers_used'],0)
            saved=json.loads((root/'world_000/complete.json').read_text())
            query=[r for r in saved['records'] if r['phase']=='deliver']
            self.assertEqual(len(query),2)
            for r in query:
                self.assertEqual(r['scouting_time_s'],2.)
                self.assertEqual(r['scouting_penalized_time_s'],20.)
                self.assertEqual(r['total_penalized_time_s'],30.)
                self.assertFalse(r['whole_protocol_safe_success'])
            self.assertEqual(query[0]['scouting_id'],query[1]['scouting_id'])
            self.assertEqual(query[0]['sensor_seed'],query[1]['sensor_seed'])
            design=study.load_plan(root/'design.json');world=design['worlds'][0]
            for malformed in [dict(saved,records=saved['records'][:-1]),
                dict(saved,records=saved['records']+[saved['records'][0]]),
                dict(saved,records=[dict(saved['records'][0],sensor_seed=-1)]+saved['records'][1:]),
                dict(saved,query_files=[])]:
                with self.assertRaises(ValueError):study.validate_world_output(malformed,world,design)


@unittest.skipUnless(importlib.util.find_spec('skimage') and importlib.util.find_spec('pybullet'),
                     'native profile passivity not verified: PyBullet/scikit-image unavailable')
class NativeProfilePassivityTests(unittest.TestCase):
    def test_observer_preserves_nonwall_trajectory_and_collects_prestep_measurements(self):
        from omr.runner import run_episode
        from scripts.audit_preservation import comparison_fingerprint
        rows=[];cfg=configuration.load(ROOT/'configs/experiments/profiling_reference.json')
        before,log,_=run_episode(kind='feshfesh',seed=101,cfg=cfg,max_time=.4)
        after,actual,_=run_episode(kind='feshfesh',seed=101,cfg=cfg,max_time=.4,sample_cb=rows.append)
        self.assertEqual(comparison_fingerprint(before,log),comparison_fingerprint(after,actual))
        self.assertTrue(rows)
        self.assertAlmostEqual(rows[0]['t_s'],0.)
        self.assertLess(rows[-1]['t_s'],after['time'])


if __name__=='__main__':unittest.main()

