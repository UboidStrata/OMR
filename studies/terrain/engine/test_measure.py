#!/usr/bin/env python3
import copy,sys,types,unittest,subprocess,os,argparse
from pathlib import Path
import numpy as np
from recovery_measure import TriggerStudy,anchor_probe
from measure_study import bank,prehistory_equal,paired_event,future_label,low_progress_onsets,summarize_trace
HERE=Path(__file__).resolve().parent
class Tests(unittest.TestCase):
    def prop(self,v=1.,s=.4):return dict(v=v,v_wheel=1.5,slip=s,slip_ema=s,roll=0.,pitch=0.,yaw_rate=0.,slip_age_s=0.,slip_valid=True)
    def test_stable_vs_deteriorating(self):
        q=TriggerStudy('shadow')
        for i in range(9):f=q.observe(i*.1,(i*.1,0,0),self.prop(),(1.5,0))
        self.assertTrue(f['stable']);self.assertFalse(f['early'])
        for i in range(9,16):f=q.observe(i*.1,(i*.1,0,0),self.prop(.3,.5),(1.5,0))
        self.assertTrue(f['early']);self.assertFalse(f['stable'])
    def test_stale(self):
        q=TriggerStudy('early');p=self.prop();p['slip_age_s']=.5;self.assertFalse(q.observe(1.,(0,0,0),p,(1.5,0))['valid'])
    def test_delay_single_and_bound(self):
        q=TriggerStudy('delay');f=dict(stable=True,early=False);o=dict(native_due=True,deferred=False,reason='continuation_budget_limit')
        self.assertEqual(q.decide(2,(0,0,0),f,o,None)[0],'delay_start');self.assertEqual(q.decide(2.5,(.5,0,0),f,o,None)[0],'delay_active');self.assertEqual(q.decide(3,(1,0,0),f,o,None)[0],'delay_release');self.assertFalse(q.decide(3.1,(1,0,0),f,o,None)[2]);q.reset_motion();self.assertFalse(q.decide(4,(1,0,0),f,o,None)[2])
    def test_early_requires_anchor(self):
        q=TriggerStudy('early');f=dict(stable=False,early=True);o=dict(native_due=False,deferred=False,reason='warning_not_due')
        self.assertFalse(q.decide(2,(0,0,0),f,o,{'admissible':False})[1]);self.assertTrue(q.decide(2.1,(0,0,0),f,o,{'admissible':True})[1]);self.assertFalse(q.decide(2.2,(0,0,0),f,o,{'admissible':True})[1])
    def test_shadow_does_not_change(self):
        q=TriggerStudy('shadow');self.assertEqual(q.decide(2,(0,0,0),dict(stable=True,early=True),dict(native_due=True,deferred=False,reason='continuation_budget_limit'),{'admissible':True}),('none',False,False))
    def test_censor(self):
        r=[dict(t=i*.1,actual_request=i==10) for i in range(31)];self.assertEqual(future_label(0,r,[],[])[0],'censored');self.assertEqual(future_label(0,r,[.8],[]),('observed_deterioration',.8));self.assertEqual(future_label(0,r,[1.2],[])[0],'censored')
    def test_prefix(self):
        a=[dict(t=0.,command=[1,0],post_xy=[.1,0])];b=copy.deepcopy(a);self.assertTrue(prehistory_equal(a,b,.1));b[0]['command'][0]=.9;self.assertFalse(prehistory_equal(a,b,.1))
    def test_probe_copy(self):
        from omr import mapping,mobility,configuration
        cfg=configuration.load(overrides={'mobility_max_backtrack_m':12.});b=mapping.BeliefMap(61,.5,cfg=cfg);b.slope[:]=0.;b.slope_std[:]=0.;b.n_obs[:]=4;b._dirty=False;b.a_soft[:]=.5;b.a_firm[:]=10.
        r=mobility.MobilityRecovery(b,cfg);r.history=[dict(t=i*.1,xy=np.array([i*.25-4,0.]),yaw=0.,firm=True) for i in range(16)];r.last_time=5.;before=b.mobility_exclusion.copy();h=len(r.history);p=self.prop();p['slip_ema']=.1
        x=anchor_probe(r,5.,(0.,0.,0.),p);self.assertTrue(x['admissible']);self.assertEqual(len(r.history),h);np.testing.assert_array_equal(b.mobility_exclusion,before);self.assertEqual(r.diagnostic,{})
    def test_native_trigger_wiring(self):
        from omr import mapping,mobility,configuration
        from selective import install
        original=mobility.MobilityRecovery.update;start=mobility.MobilityRecovery.start
        try:
            for mode in ('delay','early'):
                mobility.MobilityRecovery.update=original
                p=copy.deepcopy(bank()[0]['measured_'+mode]);p['guard']['max_defer_m']=.3 if mode=='delay' else 12.
                cfg=configuration.load(overrides=p['overrides']);b=mapping.BeliefMap(61,.5,cfg=cfg);b.slope[:]=0.;b.slope_std[:]=0.;b.n_obs[:]=4;b._dirty=False;b.a_soft[:]=.5;b.a_firm[:]=10.
                audit=dict(gate_ticks=[],gate_transitions=[]);install(p,audit);m=mobility.MobilityRecovery(b,cfg)
                def fake_start(self,t,pose):self.state='failed';self.reason='test_start';return (0.,0.)
                mobility.MobilityRecovery.start=fake_start
                pos=-5.
                for i in range(60):
                    t=1.+.1*i
                    if mode=='delay':v,slip=.8,.4
                    elif i<24:v,slip=1.2,.1
                    else:v,slip=.4,.25
                    pos+=v*.1;m.update(t,(pos,0.,0.),self.prop(v,slip),(1.5,0.))
                    if m.state=='failed':break
                r=audit['trigger_measurements'];self.assertEqual(m.state,'failed')
                if mode=='delay':
                    first=next(x for x in r if x['experiment']=='delay_start');self.assertTrue(first['original_request']);self.assertFalse(first['actual_request']);self.assertTrue(r[-1]['actual_request'])
                else:
                    first=next(x for x in r if x['experiment']=='early_start');self.assertFalse(first['original_request']);self.assertTrue(first['actual_request']);self.assertTrue(first['anchor']['admissible'])
                self.assertAlmostEqual(m.value('mobility_warning_s',.3),cfg.get('mobility_warning_s',.3))
        finally:mobility.MobilityRecovery.update=original;mobility.MobilityRecovery.start=start
    def test_actual_return_trace(self):
        def d(t,state,started,completed,resumed,cmd,v):return dict(pre_t=t,post_t=t+.1,post_xy=[0.,0.],proprio={'v':v},final_command=[cmd,0.],mobility=dict(state=state,reason=None,retreats_started=started,retreats_completed=completed,forward_resumptions=resumed))
        a=dict(t=0.,pose=[0.,0.,0.],command=[1.,0.],speed=.4,slip=.4,native_due=True,original_request=True,original_reason='hard_slip_or_speed_limit',actual_request=True,experiment='none',features=dict(early=False,valid=True),anchor=dict(admissible=True,distance_m=3.))
        tr=dict(audit=dict(trigger_measurements=[a]),terrain=dict(rock=[[False]],res=1.,goal=[1.,0.]),log=dict(diagnostics=[d(0.,'retreating',1,0,0,-.6,.4),d(.1,'retreating',1,0,0,-.6,-.3),d(.2,'replan',1,1,0,0.,-.2),d(.3,'driving',1,1,1,1.,0.)],soft_gt=[0.,0.,0.,0.],slope_gt=[0.,0.,0.,0.]))
        q=summarize_trace(tr)['returns'][0];self.assertTrue(q['started'] and q['completed'] and q['resumed']);self.assertAlmostEqual(q['median_measured_reverse_m_s'],.25)
    def test_bank(self):
        b,p=bank();self.assertEqual(len(b),8);self.assertEqual(len(p),3);self.assertEqual(8*28+5*51,479);a=copy.deepcopy(b['measured_both']);a['strategy']='reactive';self.assertEqual(a,b['reactive_measured_both'])

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--profile');ap.add_argument('--jobs',type=int,default=2);a=ap.parse_args()
    if a.profile:
        import test_campaign
        test_campaign.BANK.update(bank()[0]);test_campaign.test_profile(a.profile);return
    try:import pybullet,pybullet_data
    except ModuleNotFoundError:sys.modules['pybullet']=types.ModuleType('pybullet');sys.modules['pybullet_data']=types.ModuleType('pybullet_data')
    assert unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests)).wasSuccessful()
    from concurrent.futures import ThreadPoolExecutor
    def run(n):return n,subprocess.run([sys.executable,str(HERE/'test_measure.py'),'--profile',n],capture_output=True,text=True)
    with ThreadPoolExecutor(max_workers=a.jobs) as ex:r=list(ex.map(run,bank()[0]))
    for n,p in r:print(n,'PASS' if p.returncode==0 else 'FAIL');print(p.stdout,p.stderr) if p.returncode else None
    assert all(p.returncode==0 for n,p in r);print('8/8 profile integration checks passed (no actual physics).')
if __name__=='__main__':main()
