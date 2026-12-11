import unittest,copy,sys,os
from pathlib import Path
from unittest.mock import patch
from importlib.util import find_spec
import numpy as np
from escape_mechanisms import anchors,ranked,ForwardEvidence,install
from next_study import profiles,counts,replay_cases,compare_gate
from run_study import read
HERE=Path(__file__).resolve().parent
sys.path.insert(0,os.environ.get('OMR_NATIVE_ROOT',str(HERE.parent/'runtime/decision')))
from omr import mobility,strategies,planner

class Grid:
    N=81;res=.5;v_max=2.
    def __init__(self):
        self.a_soft=np.ones((81,81))*.3;self.a_firm=np.ones((81,81))*5;self.n_obs=np.ones((81,81));self.mobility_exclusion=np.zeros((81,81),bool);self._read_cache=None
    @property
    def p_soft(self):return self.a_soft/(self.a_soft+self.a_firm)
    def xy_to_ij(self,x,y):return int(round(y/.5))+40,int(round(x/.5))+40
    def ij_to_xy(self,i,j):return (j-40)*.5,(i-40)*.5
    def measured_obstacles(self):return np.zeros((81,81),bool)
    def p_lethal_slope(self):return np.zeros((81,81))
    def invalidate_reads(self):pass
class Tracker:
    idx=0;goal_tol=1.5;last_stop_reason=None
    def reset(self):self.idx=0
    def step(self,*a,**kw):return 1.,0.,0
class Plan:
    def __init__(self,a,b):self.path_xy=np.linspace(a,b,max(2,int(np.linalg.norm(np.array(b)-a)/.25)+1))
def prop(v=.8,slip=.4):return dict(v=v,v_wheel=np.sign(v)*1.3,slip=slip,slip_ema=slip,slip_valid=True,slip_age_s=0.,yaw_rate=0.,roll=0.,pitch=0.)
class Tests(unittest.TestCase):
    def setUp(self):
        self.base=profiles()['omr_b'];self.cfg={**self.base['overrides'],'mobility_guard':True,'mobility_backoff_m':3.,'mobility_reverse_speed':.6,'mobility_return_timeout_s':20.,'mobility_return_controller':'checked_alignment'}
        self.original={k:getattr(mobility.MobilityRecovery,k) for k in ('choose_backtrack','start','update','retreat_command')};self.orig_init=strategies.Strategy.__init__
        self.g=Grid()
    def tearDown(self):
        for k,v in self.original.items():setattr(mobility.MobilityRecovery,k,v)
        if 'escape_reserve_check' in mobility.MobilityRecovery.__dict__:del mobility.MobilityRecovery.escape_reserve_check
        strategies.Strategy.__init__=self.orig_init
    def install_arm(self,name):
        a={'gate_ticks':[]};install(profiles()[name],a);s=strategies.Strategy(self.g,(-10.,5.),self.cfg);s.tracker=Tracker();r=mobility.MobilityRecovery(self.g,self.cfg);return r,s,a
    def test_budget(self):self.assertEqual(counts(3,6),dict(pilot=72,screen=306,confirm=408,total=786));self.assertEqual(len(replay_cases()),12)
    def test_frozen(self):self.assertEqual(self.base,read(HERE/'protocols/omr_b.json'));self.assertNotIn('escape_study',self.base)
    def test_no_change_base(self):
        install(self.base,{});self.assertIs(mobility.MobilityRecovery.update,self.original['update']);self.assertIs(strategies.Strategy.__init__,self.orig_init)
    def test_anchors_time(self):
        r=mobility.MobilityRecovery(self.g,self.cfg);r.last_time=15.;r.history=[dict(t=1.,xy=np.array([-10.,0.]),yaw=0.,firm=True),dict(t=9.,xy=np.array([-3.,0.]),yaw=0.,firm=True),dict(t=12.,xy=np.array([-1.,0.]),yaw=0.,firm=False)]
        rows=anchors(r,(0.,0.,0.),15.);self.assertEqual(len(rows),2);self.assertLess(rows[-1]['slack'],0.);self.assertAlmostEqual(ranked(rows)['distance'],3.)
    def test_anchor_excluded(self):
        r=mobility.MobilityRecovery(self.g,self.cfg);r.last_time=10.;r.history=[dict(t=5.,xy=np.array([-3.,0.]),yaw=0.,firm=True)];self.g.mobility_exclusion[self.g.xy_to_ij(-3,0)]=True;self.assertIsNone(ranked(anchors(r,(0.,0.,0.),10.)))
    def test_anchor_fallback(self):
        self.assertEqual(ranked([dict(geometry=True,preferred=True,eta=19.,slack=1.),dict(geometry=True,preferred=False,eta=8.,slack=12.)])['eta'],8.)
    def test_evidence_and_invalid(self):
        e=ForwardEvidence()
        for i in range(7):e.add(i/10,prop(),(1.5,0.))
        self.assertTrue(e.stable());e.add(.7,prop(slip=.9),(1.5,0.));self.assertFalse(e.stable());e.add(.8,prop(),(0.,0.));self.assertFalse(e.stable())
    def enter_forward(self,r):
        for i in range(20):
            t=1+i*.1;out=r.update(t,(i*.08,0.,0.),prop(),(1.5,0.))
            if r.state=='forward_escape':return t,i*.08,out
        self.fail('no forward trial')
    def test_forward_verified_contact(self):
        r,s,a=self.install_arm('forward_exit')
        with patch.object(planner,'plan_many',side_effect=lambda b,start,goals,**kw:[Plan(np.array(start),g) for g in goals]),patch.object(planner,'evaluate_path',return_value=(1.,0.,.1,False)),patch.object(planner,'path_blocked',return_value=False):
            t,x,cmd=self.enter_forward(r);self.assertEqual(cmd,(1.,0.));self.assertFalse(r.belief.mobility_exclusion.any())
            for i in range(1,12):
                cmd=r.update(t+i*.1,(x+i*.13,0.,0.),prop(slip=.1),(1.,0.))
                if r.state=='replan':break
            self.assertEqual(r.state,'replan');self.assertIn('forward_confirmed_firm',[q['event'] for q in a['escape_events']]);self.assertEqual(r.retreats_completed,0)
    def test_forward_deterioration_fallback(self):
        r,s,a=self.install_arm('forward_exit')
        with patch.object(planner,'plan_many',side_effect=lambda b,start,goals,**kw:[Plan(np.array(start),g) for g in goals]),patch.object(planner,'evaluate_path',return_value=(1.,0.,.1,False)),patch.object(planner,'path_blocked',return_value=False):
            t,x,cmd=self.enter_forward(r);cmd=r.update(t+.1,(x+.02,0.,0.),prop(v=.1,slip=.9),(1.,0.));self.assertEqual(r.state,'failed');self.assertEqual(cmd,(0.,0.));self.assertIn('forward_abort',[q['event'] for q in a['escape_events']])
    def test_reverse_checkpoint(self):
        r,s,a=self.install_arm('reverse_checkpoint');r.state='retreating';r.started_at=0.;r.path=np.c_[np.linspace(0,-8,41),np.zeros(41)];r.anchor=r.path[-1].copy();r.contact=[0.,0.,0.];r.index=15;r.retreats_started=1
        with patch.object(planner,'plan_path',side_effect=lambda b,start,goal,**kw:Plan(np.array(start),(-10.,5.))),patch.object(planner,'evaluate_path',return_value=(20.,1.,.1,False)):
            for i in range(10):
                out=r.update(6+i*.1,(-3-i*.06,0.,0.),prop(-.5,.1),(-.6,0.))
                if r.state=='replan':break
            self.assertEqual(r.state,'replan');self.assertEqual(r.retreats_completed,1);self.assertIn('reverse_checkpoint',[q['event'] for q in a['escape_events']]);self.assertGreater(r.anchor[0],-8.)
    def test_reverse_native_timeout_authoritative(self):
        r,s,a=self.install_arm('reverse_checkpoint');r.state='retreating';r.started_at=0.;r.anchor=np.array([-8.,0.]);r.path=np.array([[0.,0.],[-8.,0.]]);r.contact=[0.,0.,0.]
        self.assertEqual(r.update(21.,(-4.,0.,0.),prop(-.5,.1),(-.6,0.)),(0.,0.));self.assertEqual(r.reason,'return_timeout');self.assertEqual(r.state,'failed')
    def test_reserve_hook_copy(self):
        r,s,a=self.install_arm('reserve_aware');r.history=[dict(t=1.,xy=np.array([-6.8,0.]),yaw=0.,firm=True)]
        # Feed valid progress while native request stays below settle interval.
        for i in range(7):r.update(1+i*.1,(0.,0.,0.),prop(),(1.5,0.))
        old=self.g.mobility_exclusion.copy();out=r.escape_reserve_check(1.7,(0.,0.,0.),prop(),(1.5,0.),dict(deferred=True,mode='stable',reason='stable'))
        self.assertFalse(out['deferred']);self.assertTrue(np.array_equal(old,self.g.mobility_exclusion))
    @unittest.skipUnless(find_spec("skimage"), "requires the scikit-image route solver")
    def test_native_belief_planning_and_tracking(self):
        from omr.mapping import BeliefMap
        b=BeliefMap(81,.5,cfg=self.cfg)
        b.a_firm[:]=10.;b.n_obs[:]=5;b.w_sum[:]=1e4
        b.wh_sum[:]=0.;b.wh2_sum[:]=0.
        self.g=b
        r,s,a=self.install_arm('forward_exit')
        s.tracker=planner.PurePursuit()
        t,x,cmd=self.enter_forward(r)
        self.assertIsInstance(b.p_soft,np.ndarray)
        self.assertGreaterEqual(cmd[0],.4)
        self.assertLessEqual(abs(cmd[1]),.75)
        self.assertIn('forward_start',[q['event'] for q in a['escape_events']])
        self.assertFalse(b.mobility_exclusion.any())
if __name__=='__main__':unittest.main()
