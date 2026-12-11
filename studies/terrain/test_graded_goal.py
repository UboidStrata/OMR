import unittest,os,sys,math
from pathlib import Path
from unittest.mock import patch
from importlib.util import find_spec
import numpy as np
from improve_study import bank,BASE,NAMES
from graded_goal import GradedGuard,confidence,route_geometry,install


def p(v=1.,slip=.35,valid=True):return dict(v=v,v_wheel=1.6,slip=slip,slip_ema=slip,slip_valid=valid,slip_age_s=0.,yaw_rate=0.,roll=0.,pitch=0.)
def feed(g,v=1.,slip=.35):
    for i in range(9):r=g.observe(i*.1,(i*.1*v,0,0),p(v,slip),(1.6,0),True)
    return r
class GuardTests(unittest.TestCase):
    def test_confidence_monotone(self):self.assertGreater(confidence(.3,.3,.7),confidence(.5,.5,.7));self.assertGreater(confidence(.5,.5,.7),confidence(.8,.8,.7))
    def test_stable(self):self.assertTrue(feed(GradedGuard())['eligible'])
    def test_high_slip(self):self.assertFalse(feed(GradedGuard(),.7,.7)['eligible'])
    def test_low_speed(self):self.assertFalse(feed(GradedGuard(),.25,.35)['eligible'])
    def test_invalid(self):
        g=GradedGuard();feed(g);self.assertFalse(g.observe(.9,(.9,0,0),p(valid=False),(1.6,0),True)['eligible'])
    def test_drop(self):
        g=GradedGuard();feed(g);q=g.observe(.9,(.84,0,0),p(.2,.55),(1.6,0),True);self.assertFalse(q['eligible'])
    def test_budget(self):
        g=GradedGuard();feed(g)
        for i in range(9,500):q=g.observe(i*.1,(i*.1,0,0),p(),(1.6,0),True)
        self.assertFalse(q['eligible']);self.assertEqual(q['reason'],'confidence_budget')
    def test_geometry(self):
        direct=route_geometry([[0,0],[5,0],[10,0]],(0,0),(10,0));detour=route_geometry([[0,0],[-5,0],[10,0]],(0,0),(10,0));self.assertEqual(direct,(10.,0.,0.));self.assertEqual(detour,(20.,5.,10.))
    def test_ablation(self):
        b=bank();self.assertEqual(set(b),{BASE,*NAMES});self.assertNotIn('graded_goal',b[BASE]);self.assertEqual(b[NAMES[2]]['overrides'],b[BASE]['overrides'])
    @unittest.skipUnless(find_spec("skimage"), "requires the scikit-image route solver")
    def test_native_integration(self):
        root=os.environ.get('OMR_NATIVE_ROOT',str(Path(__file__).resolve().parent/'runtime/decision'));sys.path.insert(0,root)
        from omr import mobility,strategies,planner,mapping
        from escape_mechanisms import install as esc
        # Install real native method wrappers together, invoke guard and real planner.
        orig={cl:{k:getattr(cl,k) for k in keys} for cl,keys in [(mobility.MobilityRecovery,('choose_backtrack','start','update','retreat_command')),(strategies.Strategy,('__init__',)),(strategies.OMR,('step',)),(planner,('plan_path','_cost_grid'))]}
        try:
            prof=bank()[NAMES[2]];audit={'gate_ticks':[]};esc(prof,audit);install(prof,audit)
            cfg={**prof['overrides'],'mobility_guard':True,'feasibility_mode':'checked'};b=mapping.BeliefMap(81,.5,cfg=cfg);b.a_firm[:]=10;b.n_obs[:]=5;b.w_sum[:]=1e4;b.wh_sum[:]=0;b.wh2_sum[:]=0
            s=strategies.OMR(b,(10.,0.),cfg);route=planner.plan_path(b,(0.,0.),(10.,0.),lam=.7,t_now=0.);self.assertIsNotNone(route);s.plan=route
            r=mobility.MobilityRecovery(b,cfg)
            for i in range(9):out=r.escape_reserve_check(i*.1,(i*.1,0,0),p(),(1.6,0),dict(deferred=False,native_due=True,warning=True,reason='unstable_progress'))
            self.assertTrue(out['deferred']);self.assertTrue(audit['graded_guard_ticks'][-1]['admitted'])
            out=r.escape_reserve_check(.9,(.9,0,0),p(.25,.8),(1.6,0),dict(deferred=False,native_due=True,warning=True,reason='hard_slip_or_speed_limit'));self.assertFalse(out['deferred'])
            # Make the candidate route geometry blocked, do not bypass it.
            for i in range(10,19):
                with patch.object(planner,'path_blocked',return_value=True):out=r.escape_reserve_check(i*.1,(i*.1,0,0),p(),(1.6,0),dict(deferred=False,native_due=True,warning=True,reason='unstable_progress'))
            self.assertFalse(out['deferred']);self.assertFalse(audit['graded_guard_ticks'][-1]['admitted'])
        finally:
            for cl,methods in orig.items():
                for k,v in methods.items():setattr(cl,k,v)
            if 'escape_reserve_check' in mobility.MobilityRecovery.__dict__:del mobility.MobilityRecovery.escape_reserve_check
if __name__=='__main__':unittest.main()
