#!/usr/bin/env python3
"""Native-interface tests, separate process per profile; no simulated dynamics."""
from importlib.util import find_spec
import os,sys,subprocess,unittest
from pathlib import Path
import numpy as np
from prevention_study import profiles,replay
from severe_mechanisms import MotionContract,speed_limit
from run_study import read
HERE=Path(__file__).resolve().parent
sys.path.insert(0,os.environ.get('OMR_NATIVE_ROOT',str(HERE.parent/'runtime/decision')))
from omr import mapping,planner,monitor,mobility,strategies
from test_escape import prop

def grid(cfg=None):
    b=mapping.BeliefMap(81,.5,cfg=cfg);b.a_firm[:]=10.;b.n_obs[:]=5;b.w_sum[:]=1e4;return b

def check_arm(name):
    from mechanisms import install_profile
    p=profiles()[name];a=dict(gate_transitions=[],gate_ticks=[],propagation_suppressed=[],margin_events=[]);cfg={**p['overrides'],'mobility_guard':True,'feasibility_mode':'checked','mobility_return_scope':'independent'}
    install_profile(p,a,cfg);b=grid(cfg);s=strategies.OMR(b,(10.,0.),cfg);r=mobility.MobilityRecovery(b,cfg)
    assert s.reset((-10.,0.,0.),0.)
    if p.get('prevention',{}).get('local'):
        prior=b.L_post.copy();b.update_proprio(0.,0.,.85);assert np.array_equal(prior,b.L_post)
        for i in range(4):r.update(1+i*.1,(0.,0.,0.),prop(.2,.85),(1.,0.))
        assert b.cost_maps()[3][40,40]>.7 and b.cost_maps()[3][40,60]<.1
        snap=monitor.snapshot(b,s.plan,0.);assert snap.p_level_high==1.;planner.evaluate_path(b,s.plan.path_xy)
    # Command interface with real plan and native tracker.
    cmd=s.command((-10.,0.,0.));assert len(cmd)==3 and all(np.isfinite(cmd));assert abs(cmd[1])<=1.3+1e-9
    if p.get('prevention',{}).get('speed')=='fixed':assert cmd[0]<=1.+1e-9
    if p.get('prevention',{}).get('contract'):
        # Use a separate recovery object with real checked map and historical anchor.
        r=mobility.MobilityRecovery(b,cfg);r.history.append(dict(t=1.,xy=np.array([-4.,0.]),yaw=0.,firm=True));r.history.append(dict(t=1.1,xy=np.array([-3.,0.]),yaw=0.,firm=True))
        for i in range(6):
            # Below native forward-settle time. Contract should act after its
            # own measured window, with no unvalidated reverse path.
            out=r.update(2+i*.1,(i*.02,0.,0.),prop(.2,.5),(1.,0.))
            if r.state!='driving':break
        assert r.state=='retreating',r.snapshot();assert any(e['event']=='contract_recovery_request' for e in a['prevention_events'])
    print(name,'native-interface OK')

class Tests(unittest.TestCase):
    def test_profiles(self):
        self.assertEqual(len(profiles()),8);self.assertEqual(len(replay()),14);self.assertEqual(profiles()['omr_b'],read(HERE/'protocols/omr_b.json'))
    def test_motion_contract(self):
        w=MotionContract();res=None
        for i in range(6):res=w.update(i*.1,prop(.2,.5),(1.,0.))
        self.assertTrue(res['poor']);self.assertGreater(res['lost_wheel_m'],.18)
    def test_mild_not_rejected(self):
        w=MotionContract()
        for i in range(6):res=w.update(i*.1,prop(.8,.4),(1.5,0.))
        self.assertFalse(res['poor'])
    def test_stale_reset(self):
        w=MotionContract()
        for i in range(4):w.update(i*.1,prop(.2,.5),(1.,0.))
        p=prop(.2,.5);p['slip_age_s']=.5;self.assertIsNone(w.update(.4,p,(1.,0.)));self.assertFalse(w.samples)
    def test_native_map_speed(self):
        b=grid();path=np.array([[0.,0.],[1.,0.],[2.,0.],[3.,0.]])
        self.assertEqual(speed_limit(b,(0.,0.,0.),path,0,None,(0.,0.),'adaptive')[0],2.)
        b.a_soft[40,42]=20.;b.invalidate_reads();cap,_=speed_limit(b,(0.,0.,0.),path,0,None,(0.,0.),'adaptive');self.assertLess(cap,1.5)
        self.assertEqual(speed_limit(b,(0.,0.,0.),path,0,None,(0.,0.),'fixed')[0],1.)
    def test_fresh_contact_speed(self):
        b=grid();cap,_=speed_limit(b,(0.,0.,0.),np.array([[0.,0.],[2.,0.]]),0,prop(.4,.7),(2.,0.),'adaptive');self.assertGreaterEqual(cap,.65);self.assertLess(cap,1.)
    @unittest.skipUnless(find_spec("skimage"), "requires the scikit-image route solver")
    def test_native_interfaces(self):
        for name in profiles():subprocess.run([sys.executable,__file__,'--arm',name],check=True,cwd=HERE)
if __name__=='__main__':
    if len(sys.argv)>2 and sys.argv[1]=='--arm':check_arm(sys.argv[2])
    else:unittest.main()
