import os,sys,unittest,subprocess,tempfile,csv
from pathlib import Path
from importlib.util import find_spec
import numpy as np
from predictive_navigation_study import frozen,profiles,B,C,O,CURRENT,PRED,SPEED,CAP,PROBE,INT
from transition_navigation import Window,risk,stable,declining
from transition_study import features
from run_study import read
from transition_nav_metrics import analyze,score
HERE=Path(__file__).resolve().parent
M,_,_=frozen()
def prop(v=.7):return dict(v=v,v_wheel=1.2,slip=1-v/1.2,slip_ema=1-v/1.2,slip_valid=True,slip_age_s=0.,yaw_rate=0.,roll=0.,pitch=0.)
def arm(name):
    sys.path.insert(0,os.environ.get('OMR_NATIVE_ROOT',str(HERE.parent/'runtime/decision')))
    from omr import mapping,strategies,mobility,monitor
    from mechanisms import install_profile
    p=profiles(M)[name];audit=dict(gate_transitions=[],gate_ticks=[],propagation_suppressed=[],margin_events=[]);cfg={**p['overrides'],'mobility_guard':True,'feasibility_mode':'checked','mobility_return_scope':'independent'}
    install_profile(p,audit,cfg);b=mapping.BeliefMap(81,.5,cfg=cfg);b.a_firm[:]=10.;b.n_obs[:]=5;b.w_sum[:]=1e4;s=strategies.OMR(b,(10.,0.),cfg);r=mobility.MobilityRecovery(b,cfg);assert s.reset((-10.,0.,0.),0.)
    v=.2 if name in (CURRENT,PRED,INT) else .7
    for i in range(7):r.update(i*.1,(-10+i*.04,0.,0.),prop(v),(1.2,0.))
    if name in (CURRENT,PRED,INT):
        d=monitor.meta_decide(b,s.plan,s.tracker.idx,(-9.76,0.,0.),np.array([[-10.,0.],[-9.76,0.]]),[],s.goal,.6,feasibility_mode='checked');assert d.detail['transition_context'],d.detail;assert d.action in ('continue','revise','revert','hold')
    if name in (CAP,PROBE):r.history.insert(0,dict(t=-.5,xy=np.array([-14.,0.]),yaw=0.,firm=True))
    cmd=s.command((-9.76,0.,0.));assert len(cmd)==3 and np.isfinite(cmd).all()
    if name in (CAP,PROBE,SPEED):
        assert any(e['event']==('efficient_speed_start' if name==SPEED else 'probe_start') for e in audit['transition_events']),audit['transition_events'];assert cmd[0]<=.8+1e-9,cmd
    if name==O:assert len(audit['transition_forecasts'])==3 and not audit['transition_events']
    if name in (B,C):assert not audit['transition_forecasts'] and not audit['transition_events']
    print(name,'native-interface OK',flush=True)
class Tests(unittest.TestCase):
    def test_frozen(self):
        from prevention_study import profiles as previous
        p=profiles(M);self.assertEqual(p[B],previous()[B]);self.assertEqual(p[C],previous()[C]);self.assertEqual(len(p),9)
        for n in p:
            if n not in (B,C):self.assertEqual(p[n]['escape_study'],p[C]['escape_study']);self.assertEqual(p[n]['transition_navigation']['bundle'],M)
    def test_causal(self):
        w=Window();rr=[]
        for i in range(5):
            q=dict(t=i*.1,p=prop(),previous=[1.2,0.]);rr.append(q);x=w.add(q['t'],q['p'],q['previous'])
        np.testing.assert_allclose(x,features(rr));self.assertTrue(stable(x));self.assertLess(risk(M,x,M['selected']),M['thresholds'][M['selected']]);self.assertFalse(declining(x))
    def test_decline(self):
        w=Window()
        for i,v in enumerate([.85,.65,.5,.3,.2]):x=w.add(i*.1,prop(v),(1.2,0.))
        self.assertTrue(declining(x));self.assertGreater(risk(M,x,M['selected']),M['thresholds'][M['selected']])
    def test_changed_command(self):
        w=Window()
        for i in range(4):w.add(i*.1,prop(),(1.2,0.))
        self.assertIsNone(w.add(.4,prop(),(.8,0.)))
    def test_stale(self):
        w=Window()
        for i in range(4):w.add(i*.1,prop(),(1.2,0.))
        p=prop();p['slip_age_s']=.3;self.assertIsNone(w.add(.4,p,(1.2,0.)))
    def test_metrics(self):
        w=Window();ticks=[];fc=[];name=M['selected'];th=M['thresholds'][name]
        for i in range(18):
            t=i*.1;p=prop(.7 if i<11 else .2);prev=(1.2,0.) if i else (0.,0.);x=w.add(t,p,prev);ticks.append(dict(pre_t=t,proprio=p,final_command=[1.2,0.]))
            if x is not None:
                pr=risk(M,x,name);fc.append(dict(t=t,x=x.tolist(),predictor=name,probability=pr,alarm=pr>=th,contextual=declining(x),stable_context=stable(x)))
        tr=dict(audit=dict(transition_events=[],transition_forecasts=fc),log=dict(diagnostics=ticks));row=dict(first_soft_sample_s=.7,first_critical_s=1.3)
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);analyze(tr,row,p,profiles(M)[O]);self.assertGreater(row['transition_labeled'],0);self.assertEqual(row['transition_censored'],6)
            with (p/'transition_forecast.csv').open() as h:values=list(csv.DictReader(h));m=score(values,M);self.assertEqual(len(m),5);self.assertEqual(m[0]['n'],row['transition_labeled'])
    @unittest.skipUnless(find_spec("skimage"), "requires the scikit-image route solver")
    def test_native(self):
        for n in profiles(M):subprocess.run([sys.executable,__file__,'--arm',n],check=True,cwd=HERE)
if __name__=='__main__':
    if len(sys.argv)>2 and sys.argv[1]=='--arm':arm(sys.argv[2])
    else:unittest.main()
