#!/usr/bin/env python3
from importlib.util import find_spec
import unittest,tempfile,copy,os,sys,json
from pathlib import Path
from unittest.mock import patch
import numpy as np
import roaming_memory as rm
import roaming_study as study
import terrain_bank as tb

def firm_map():
    m=rm.empty();m['sem_n'][:]=8;m['sem_soft'][:]=.3;m['sem_trials'][:]=3;m['lidar_n'][:]=4;return m

def sample(x=0.,v=.9,slip=.25,cmd=1.2):
    return dict(pre_pose=[x,0.,0.],final_command=[cmd,0.],proprio=dict(v=v,v_wheel=1.3,slip=slip,slip_ema=slip,slip_valid=True,slip_age_s=.1,yaw_rate=0.,roll=0.,pitch=0.))

class MapTests(unittest.TestCase):
    def test_empty_no_oracle_route(self):
        m=rm.empty();self.assertEqual(rm.coverage(m)['observed_or_local_inference'],0);self.assertIsNone(rm.route(m,[-27,0,0],[27,0])[0]);self.assertFalse(rm.fields(m)['allowed'].any())
    @unittest.skipUnless(find_spec("skimage"), "requires the scikit-image route solver")
    def test_firm_route_and_freeze(self):
        m=firm_map();sha=rm.digest(m);r,e=rm.route(m,[-27,0,0],[27,0]);self.assertIsNone(e);self.assertEqual(r['path'][0],[-27,0]);self.assertEqual(r['path'][-1],[27,0]);self.assertAlmostEqual(r['length_m'],54.);self.assertEqual(rm.digest(m),sha)
    @unittest.skipUnless(find_spec("skimage"), "requires the scikit-image route solver")
    def test_barrier_detour(self):
        m=firm_map();m['bad_trials'][52:109,76:85]=1;r,e=rm.route(m,[-27,0,0],[27,0]);self.assertIsNone(e);p=np.array(r['path']);self.assertTrue(rm.fields(m)['allowed'][rm.ij(p)].all());self.assertGreater(r['length_m'],54.);self.assertGreater(np.max(abs(p[:,1])),15.)
    @unittest.skipUnless(find_spec("skimage"), "requires the scikit-image route solver")
    def test_no_route_and_no_retry(self):
        m=firm_map();m['bad_trials'][:,79:82]=1;self.assertEqual(rm.route(m,[-27,0,0],[27,0])[1],'no_supported_corridor')
    def test_merge_and_bad_sticky(self):
        m=rm.empty();o=rm.empty(rm.OBS);o['sem_n'][80,80]=100;o['sem_soft'][80,80]=90;o['bad_n'][80,80]=3;m2=rm.merge(m,o);self.assertEqual(m['sem_n'][80,80],0);self.assertEqual(m2['sem_n'][80,80],10);self.assertEqual(m2['sem_soft'][80,80],9);self.assertTrue(rm.fields(m2)['bad'][80,80]);self.assertTrue(rm.fields(rm.merge(m2,rm.empty(rm.OBS)))['bad'][80,80])
    def test_observation_validity_and_failure_evidence(self):
        o=rm.empty(rm.OBS);rm.observe_trace(o,[sample(v=.12,slip=.82) for i in range(18)]);self.assertGreater(o['bad_n'].sum(),0);self.assertEqual(o['good_n'].sum(),0);o2=rm.empty(rm.OBS);rm.observe_trace(o2,[sample(v=.12,slip=.82,cmd=-.6) for i in range(18)]);self.assertEqual(o2['bad_n'].sum(),0)
    def test_good_requires_repeat(self):
        m=firm_map();m['sem_soft'][70:91,70:91]=7.5;o=rm.empty(rm.OBS);o['contact_n'][70:91,70:91]=10;o['good_n'][70:91,70:91]=5;o['slip_sum'][70:91,70:91]=3.;o['ratio_sum'][70:91,70:91]=7.;m1=rm.merge(m,o);m2=rm.merge(m1,o);self.assertFalse(rm.fields(m1)['good'][80,80]);self.assertTrue(rm.fields(m2)['good'][80,80]);self.assertTrue(rm.fields(m2)['supported'][80,80])
    def test_npz_and_hash(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'m.npz';m=firm_map();rm.save(p,m);self.assertEqual(rm.digest(m),rm.digest(rm.load(p)))
    def test_frozen_maps_and_heldout(self):
        maps=[m for m in tb.manifest()['maps'] if m['level']<=4];self.assertEqual(len(maps),48)
        for m in maps:
            a=tb.load_map(m);f=study.final_cases(m,a,2026121001,2);e=study.explore_case(m,a,2026121001,0,rm.empty(),[]);self.assertEqual(len({c['id'] for c in f+[e]}),3);self.assertTrue(all(c['map_sha']==m['sha256'] and c['straight_m']>=50 and c['start'][0]<=-23 and c['goal'][0]>=23 for c in f))
    def test_exploration_only_prior_no_truth(self):
        # Evaluator truth fields must not alter observation evidence.
        a=[sample() for _ in range(12)];b=copy.deepcopy(a)
        for q in a:q['soft_gt']=0.;q['hazard']=False
        for q in b:q['soft_gt']=.99;q['hazard']=True
        x=rm.empty(rm.OBS);y=rm.empty(rm.OBS);rm.observe_trace(x,a);rm.observe_trace(y,b);self.assertEqual(rm.digest(x),rm.digest(y))

class NativeTests(unittest.TestCase):
    @unittest.skipUnless(find_spec("skimage"), "requires the scikit-image route solver")
    def test_native_interface(self):
        root=os.environ.get('OMR_NATIVE_ROOT',str(Path(__file__).resolve().parent/'runtime/decision'))
        if not Path(root).exists():self.skipTest('native source root not available')
        sys.path.insert(0,root);sys.path.insert(0,str(study.ROOT/'engine'/'reference_runner'))
        from omr import mapping,strategies,mobility,planner,configuration
        from mechanisms import install_profile
        from hybrid_pursuit import install as install_tracker
        # Isolated process; install actual Combined Escape + final wrapper.
        p=study.P;cfg=configuration.load(overrides=p['overrides']);audit=dict(gate_transitions=[],gate_ticks=[],propagation_suppressed=[],margin_events=[]);install_profile(p,audit,cfg)
        with tempfile.TemporaryDirectory() as d:
            m=firm_map();mp=Path(d)/'m.npz';rm.save(mp,m);r,e=rm.route(m,[-27,0,0],[27,0]);rp=Path(d)/'route.json';rp.write_text(json.dumps(dict(route=r,reason=e,memory_sha=rm.digest(m))))
            with patch.dict(os.environ,{'ROAM_MODE':'final','ROAM_MEMORY':str(mp),'ROAM_ROUTE':str(rp)}):rm.install(p,audit,cfg)
            install_tracker();b=mapping.BeliefMap(161,.5,cfg=cfg);s=strategies.OMR(b,(27.,0.),cfg);s.mobility_recovery=mobility.MobilityRecovery(b,cfg);self.assertTrue(s.reset((-27.,0.,0.),0.));self.assertEqual(s.plan_version,1);self.assertEqual(audit['roaming']['tracker'],'native_checked_pursuit_no_arc_rescue');self.assertFalse(audit['plan_requests']);self.assertGreaterEqual(s.command((-27.,0.,0.))[0],0.);self.assertFalse(s.replan((-27.,0.,0.),1.));self.assertTrue(s.navigation_failure.startswith('frozen_route:'));self.assertEqual(s.command((-27.,0.,0.))[0],0.);self.assertEqual(s.mobility_recovery.start(1.,(-27.,0.,0.)),(0.,0.));self.assertEqual(s.mobility_recovery.state,'failed')
if __name__=='__main__':unittest.main(verbosity=2)
