import math, unittest
import numpy as np
from selective import ProgressGate, PROFILES, install, native_due
from crossings import crossing_metrics

def p(s=.4,v=.8,raw=None,**kw):
    a=dict(v=v,v_wheel=1.2,slip_ema=s,slip=s if raw is None else raw,roll=0.,pitch=0.,yaw_rate=.02,slip_valid=True,slip_age_s=0.)
    a.update(kw);return a

def feed(g,s=.4,v=.8,command=(1.2,.62),move=True,n=20):
    for i in range(n):out=g.observe(i*.1,(i*.1*v if move else 0.,0.,0.),p(s,v),command,True,i>=2)
    return out

class GateTests(unittest.TestCase):
    def new(self):return ProgressGate(PROFILES['guard_balanced']['guard'])
    def test_stable_mild_slip_and_steering(self):self.assertEqual(feed(self.new())['mode'],'stable')
    def test_stationary_pose(self):self.assertFalse(feed(self.new(),move=False)['deferred'])
    def test_severe_slip(self):self.assertFalse(feed(self.new(),s=.72)['deferred'])
    def test_insufficient_speed(self):self.assertFalse(feed(self.new(),v=.12)['deferred'])
    def test_raw_severe_slip(self):
        g=self.new();feed(g);self.assertFalse(g.observe(2.,(1.6,0.,0.),p(raw=.9),(1.2,.6),True,True)['deferred'])
    def test_stale_or_rapid_turn(self):
        for kw in [dict(slip_age_s=.6),dict(yaw_rate=.7),dict(pitch=math.radians(15)),dict(slip_valid=False)]:
            g=self.new();feed(g);self.assertFalse(g.observe(2.,(1.6,0.,0.),p(**kw),(1.2,.6),True,True)['deferred'])
    def test_rapid_deterioration(self):
        g=self.new();feed(g)
        self.assertFalse(g.observe(2.,(1.57,0.,0.),p(v=.15),(1.2,0),True,True)['deferred'])
    def test_no_warning_no_deferral(self):
        g=self.new();feed(g);self.assertFalse(g.observe(2.,(1.6,0.,0.),p(),(1.2,0),True,False)['deferred'])
    def test_budget(self):
        g=self.new();self.assertFalse(feed(g,n=240)['deferred'])
    def test_only_guard_differs(self):
        for q in PROFILES.values():self.assertEqual(q['overrides'],PROFILES['compact']['overrides'])

class NativeTests(unittest.TestCase):
    def test_native_warning_timer_preserved_and_immediate_release(self):
        from omr.mobility import MobilityRecovery
        native=MobilityRecovery.update
        trace=dict(gate_ticks=[],gate_transitions=[])
        try:
            install(PROFILES['guard_balanced'],trace)
            m=MobilityRecovery(None,dict(mobility_guard=True));m.start=lambda now,pose: ('native-retreat',now)
            for i in range(25):
                ret=m.update(i*.1,(i*.08,0,0),p(),(1.2,.6))
                self.assertIsNone(ret)
            self.assertGreater(m.warning_elapsed,.3);self.assertTrue(trace['gate_ticks'][-1]['deferred']);self.assertNotIn('mobility_warning_s',m.cfg)
            ret=m.update(2.5,(2.02,0,0),p(.7,.12),(1.2,0))
            self.assertEqual(ret,('native-retreat',2.5))
        finally:MobilityRecovery.update=native
    def test_reference_exact_native_output(self):
        from omr.mobility import MobilityRecovery
        native=MobilityRecovery.update
        trace=dict(gate_ticks=[],gate_transitions=[])
        try:
            a=MobilityRecovery(None,dict(mobility_guard=True));b=MobilityRecovery(None,dict(mobility_guard=True))
            a.start=b.start=lambda now,pose: ('native-retreat',now)
            install(PROFILES['compact'],trace)
            for i in range(30):
                args=(i*.1,(i*.08,0,0),p(),(1.2,.6))
                self.assertEqual(native(a,*args),b.update(*args));self.assertEqual(a.warning_elapsed,b.warning_elapsed);self.assertEqual(a.forward_elapsed,b.forward_elapsed)
            self.assertFalse(any(q['deferred'] for q in trace['gate_ticks']))
        finally:MobilityRecovery.update=native

class CrossingTests(unittest.TestCase):
    def trace(self,points,reverse_at=None):
        n=21;soft=np.zeros((n,n));soft[8:13,8:13]=.4
        ds=[]
        for i,(a,b) in enumerate(zip(points,points[1:])):
            rev=i==reverse_at
            ds.append(dict(pre_t=i*.1,post_t=(i+1)*.1,pre_pose=[*a,0],post_xy=b,proprio={'v':-.2 if rev else .8},final_command=[-.6 if rev else 1.,0],mobility={'state':'driving'},events=[],decision=None))
        return dict(log={'diagnostics':ds},terrain=dict(soft=soft,hazard=np.zeros_like(soft),res=.5,start=[-4,0],goal=[4,0]))
    def test_complete_crossing(self):
        t=self.trace([(x,0) for x in np.linspace(-3,3,61)])
        self.assertTrue(crossing_metrics(t,'ladder:mild_narrow',True)['mild_safe_crossing_no_mission_return'])
    def test_detour_not_crossing(self):
        t=self.trace([(x,2) for x in np.linspace(-3,3,61)])
        self.assertFalse(crossing_metrics(t,'ladder:mild_narrow',True)['mild_complete_crossing'])
    def test_partial_incursion_not_crossing(self):
        t=self.trace([(x,0) for x in np.r_[np.linspace(-3,0,31),np.linspace(0,-3,31)]])
        self.assertFalse(crossing_metrics(t,'ladder:mild_narrow',True)['mild_complete_crossing'])
    def test_reverse_during_crossing(self):
        t=self.trace([(x,0) for x in np.linspace(-3,3,61)],30)
        r=crossing_metrics(t,'ladder:mild_narrow',True);self.assertTrue(r['mild_complete_crossing']);self.assertFalse(r['mild_safe_crossing_no_mission_return'])
    def test_reverse_outside_crossing(self):
        t=self.trace([(x,0) for x in np.linspace(-3,3,61)],2)
        r=crossing_metrics(t,'ladder:mild_narrow',True);self.assertTrue(r['mild_safe_crossing_no_reverse']);self.assertFalse(r['mild_safe_crossing_no_mission_return'])
    def test_failed_mission_not_safe_crossing(self):
        t=self.trace([(x,0) for x in np.linspace(-3,3,61)])
        self.assertFalse(crossing_metrics(t,'ladder:mild_narrow',False)['mild_safe_crossing_no_mission_return'])
if __name__=='__main__':unittest.main(verbosity=2)
