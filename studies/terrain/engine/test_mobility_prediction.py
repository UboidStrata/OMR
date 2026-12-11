import os,sys,unittest,subprocess
from pathlib import Path
from importlib.util import find_spec
import numpy as np
from traction_model import Window,fit,predict,metrics,examples,FEATURES
from mobility_prediction import aligned
from mobility_study import profiles,C,CANDIDATES
from run_study import read
HERE=Path(__file__).resolve().parent
MODEL=dict(features=FEATURES,mean=[0.]*len(FEATURES),scale=[1.]*len(FEATURES),coef=[0.]*len(FEATURES),intercept=2.,threshold=.65,uncertain_low=.40,uncertain_high=.65,penalty_s=12.,probe_speed=.8,horizon_s=.6)
def prop(v=.7,slip=.4):return dict(v=v,v_wheel=1.2,slip=slip,slip_ema=slip,slip_valid=True,slip_age_s=0.,yaw_rate=0.,roll=0.,pitch=0.)
def check_arm(name):
    sys.path.insert(0,os.environ.get('OMR_NATIVE_ROOT',str(HERE.parent/'runtime/decision')))
    from omr import mapping,strategies,mobility,monitor
    from mechanisms import install_profile
    model=dict(MODEL);
    if name in ('matched_cap','active_probe'):model['intercept']=0.
    p=profiles(model)[name];audit=dict(gate_transitions=[],gate_ticks=[],propagation_suppressed=[],margin_events=[]);cfg={**p['overrides'],'mobility_guard':True,'feasibility_mode':'checked','mobility_return_scope':'independent'}
    install_profile(p,audit,cfg);b=mapping.BeliefMap(81,.5,cfg=cfg);b.a_firm[:]=10.;b.n_obs[:]=5;b.w_sum[:]=1e4;s=strategies.OMR(b,(10.,0.),cfg);r=mobility.MobilityRecovery(b,cfg);assert s.reset((-10.,0.,0.),0.)
    for i in range(5):r.update(1+i*.1,(-10+i*.04,0.,0.),prop(),(1.2,0.))
    # Exercise compiled native score function rather than only checking imports.
    if p.get('mobility_prediction',{}).get('deliberation'):
        d=monitor.meta_decide(b,s.plan,s.tracker.idx,(-9.84,0.,0.),np.array([[-10.,0.],[-9.84,0.]]),[],s.goal,1.4,feasibility_mode='checked');assert d.detail['mobility_risk']>.65;assert d.action in ('continue','revise','revert','hold')
    if name in ('matched_cap','active_probe'):
        r.history.insert(0,dict(t=.5,xy=np.array([-14.,0.]),yaw=0.,firm=True))
    cmd=s.command((-9.84,0.,0.));
    if name in ('matched_cap','active_probe'):
        assert any(e['event']=='probe_start' for e in audit['prediction_events']),audit['prediction_events']
        assert cmd[0]<=.8+1e-9,cmd
    assert len(cmd)==3 and all(np.isfinite(cmd));assert abs(cmd[1])<=1.3+1e-9
    print(name,'native-interface OK',flush=True)
class Tests(unittest.TestCase):
    def test_stale(self):
        w=Window();x=None
        for i in range(5):x=w.add(i*.1,prop(),(1.2,0.))
        self.assertIsNotNone(x);p=prop();p['slip_age_s']=.3;self.assertIsNone(w.add(.5,p,(1.2,0.)));self.assertFalse(w.rows)
    def test_command_change(self):
        w=Window()
        for i in range(4):w.add(i*.1,prop(),(1.2,0.))
        self.assertIsNone(w.add(.4,prop(),(.8,0.)));self.assertEqual(len(w.rows),1)
    def test_future(self):
        rows=[dict(t=i*.1,p=prop(.3 if i>=5 else .9),previous=[1.2,0.],soft_truth=.4) for i in range(15)];a=examples(rows);self.assertEqual(a[0]['y'],1);self.assertEqual(a[0]['t'],.4)
        rows[6]['previous']=[.8,0.];self.assertFalse(any(z['t']==.4 for z in examples(rows)))
    def test_fit(self):
        X=np.zeros((100,len(FEATURES)));X[:,1]=np.linspace(0,1,100);y=(X[:,1]<.5).astype(int);m=fit(X,y);self.assertGreater(predict(m,X[0]),predict(m,X[-1]));self.assertLess(metrics(y,[predict(m,x) for x in X],.5)['brier'],.25)
    def test_heading(self):
        self.assertTrue(aligned([[0,0],[2,0]],(0,0,0)));self.assertFalse(aligned([[0,0],[-2,0]],(0,0,0)))
    def test_frozen(self):
        from prevention_study import profiles as prev
        p=profiles(MODEL);self.assertEqual(p[C],prev()[C]);self.assertEqual(p['omr_b'],prev()['omr_b']);self.assertTrue(all(p[n]['escape_study']==p[C]['escape_study'] for n in CANDIDATES))
    @unittest.skipUnless(find_spec("skimage"), "requires the scikit-image route solver")
    def test_native(self):
        for n in ('omr_b',C,*CANDIDATES):subprocess.run([sys.executable,__file__,'--arm',n],check=True,cwd=HERE)
if __name__=='__main__':
    if len(sys.argv)>2 and sys.argv[1]=='--arm':check_arm(sys.argv[2])
    else:unittest.main()
