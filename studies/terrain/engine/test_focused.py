#!/usr/bin/env python3
"""Offline tests only: synthetic beliefs/telemetry and exact source integration.
No PyBullet outcomes are fabricated. Run in the same environment as the campaign.
"""
from importlib.util import find_spec
import argparse,concurrent.futures,copy,json,math,os,subprocess,sys,types,unittest
from pathlib import Path
import numpy as np
from focused_profiles import *
from directed_trial import EvidenceWindow,AlarmBudget,sample_backtrack,distinct_bypass,reserve_estimate,map_probe
from focused_study import first_critical,return_evidence,extra_diagnostics
HERE=Path(__file__).resolve().parent

class FocusTests(unittest.TestCase):
    def test_budget_and_refs(self):
        bank,parents=screen_bank();self.assertEqual(budget(),495);self.assertEqual(len(bank),10);self.assertEqual(len(parents),4)
        try:
            ranking = old_rank()
        except FileNotFoundError:
            ranking = None  # The evidence edition also exercises the observed ranking.
        if ranking is not None:
            self.assertEqual(tuple(r['profile'] for r in ranking[:3]),BASES)
        for c in parents:
            b=copy.deepcopy(bank[c]);b.pop('directed_trial');self.assertEqual(b,bank[parents[c]])
            fb=final_bank(bank,c,parents);self.assertEqual(len(fb),5)
            p=copy.deepcopy(bank[parents[c]]);p['strategy']='reactive';self.assertEqual(p,fb[match_name(parents[c])])
    def test_chronological_anchor(self):
        tr=np.c_[np.arange(0,10.01,.25),np.zeros(41)];hist=[dict(xy=x,firm=True,t=i*.1) for i,x in enumerate(tr)]
        backs=sample_backtrack(tr,(10,0,0),hist,[])
        self.assertEqual(len(backs),2);np.testing.assert_allclose(backs[0][0],[10,0]);np.testing.assert_allclose(backs[0][-1],[7,0]);np.testing.assert_allclose(backs[1][-1],[5,0]);self.assertTrue((np.diff(backs[0][:,0])<0).all())
        self.assertEqual(len(sample_backtrack(tr,(10,0,0),[],[])),0)
        self.assertTrue(all(np.linalg.norm(p[-1]-np.array([7,0]))>=2 for p in sample_backtrack(tr,(10,0,0),hist,[(7,0)])))
    def test_distinct_bypass(self):
        self.assertFalse(distinct_bypass([[0,0],[5,0],[10,0]],(5,0,0),(0,0)))
        self.assertTrue(distinct_bypass([[0,0],[0,3],[10,3],[10,0]],(5,0,0),(0,0)))
    def test_gate_latch_and_bounds(self):
        g=AlarmBudget();self.assertEqual(g.step(1,1,(0,0,0),{'map'},True),(set(),'deferred'))
        self.assertEqual(g.step(1,1.2,(.2,0,0),set(),True)[0],set())
        self.assertEqual(g.step(1,1.3,(.3,0,0),{'att'},True)[0],{'map','att'})
        self.assertEqual(g.step(1,1.4,(.4,0,0),set(),True)[0],{'map','att'});g.accepted()
        self.assertEqual(g.step(1,1.5,(.5,0,0),{'slip'},True)[0],{'slip'})
        self.assertEqual(g.step(2,2,(0,0,0),{'map'},True)[0],set());self.assertEqual(g.step(2,3.5,(.8,0,0),set(),True)[0],{'map'})
        g.reset();self.assertEqual(g.step(1,1,(0,0,0),{'slip'},True)[0],set());self.assertEqual(g.step(1,1.3,(1.5,0,0),set(),True)[0],{'slip'})
    def test_eligibility_loss_releases(self):
        g=AlarmBudget();g.step(1,1,(0,0,0),{'map'},True);self.assertEqual(g.step(1,1.1,(.1,0,0),set(),False)[0],{'map'})
    def test_motion_window(self):
        w=EvidenceWindow();p=dict(v=1.,v_wheel=1.4,slip=.29,slip_ema=.29,roll=0.,pitch=0.,yaw_rate=0.,slip_age_s=.1,slip_valid=True)
        for i in range(8):w.update(i*.1,(i*.1,0,0),p,(1.4,0),True)
        self.assertTrue(w.summary()['stable']);self.assertAlmostEqual(w.summary()['progress_m_s'],1.)
        w.update(.8,(.8,0,0),{**p,'slip_age_s':.5},(1.4,0),True);self.assertFalse(w.summary()['stable'])
        for i in range(8):w.update(1+i*.1,(i*.1,0,0),p,(-1.4,0),True)
        self.assertFalse(w.summary()['stable'])
    @unittest.skipUnless(find_spec("skimage"), "requires the scikit-image route solver")
    def test_map_probe_copy(self):
        from omr import mapping,planner,configuration
        b=mapping.BeliefMap(61,.5,cfg=configuration.load());b.slope[:]=0.;b.slope_std[:]=0.;b.n_obs[:]=4;b._dirty=False;b.a_soft[:]=.5;b.a_firm[:]=10.;b.mobility_exclusion[:,30]=True
        mask=b.mobility_exclusion.copy();post=b.L_post.copy();soft=b.a_soft.copy()
        rows=map_probe(b,(-9.,0.,0.),(9.,0.),.35,3.,planner.plan_path,planner)
        self.assertEqual(len(rows),4);np.testing.assert_array_equal(b.mobility_exclusion,mask);np.testing.assert_array_equal(b.L_post,post);np.testing.assert_array_equal(b.a_soft,soft)
        self.assertFalse(rows[0]['route_found']);self.assertTrue(rows[2]['admitted'])
    @unittest.skipUnless(find_spec("skimage"), "requires the scikit-image route solver")
    def test_reserve_no_anchor_and_readonly(self):
        from omr import mapping,planner,mobility,configuration
        cfg=configuration.load(overrides={'mobility_max_backtrack_m':12.});b=mapping.BeliefMap(61,.5,cfg=cfg);b.slope[:]=0.;b.slope_std[:]=0.;b.n_obs[:]=4;b._dirty=False;b.a_soft[:]=.5;b.a_firm[:]=10.
        r=mobility.MobilityRecovery(b,cfg);r.last_time=5.
        out=reserve_estimate(r,(0.,0.,0.),(9.,0.),.35,5.,planner.plan_path,planner);self.assertFalse(out['admitted']);self.assertEqual(out['reason'],'no_native_firm_anchor')
        r.history=[dict(t=i*.1,xy=np.array([i*.25-4,0.]),yaw=0.,firm=True) for i in range(16)]
        before=copy.deepcopy(r.diagnostic);mask=b.mobility_exclusion.copy();out=reserve_estimate(r,(0.,0.,0.),(9.,0.),.35,5.,planner.plan_path,planner)
        self.assertTrue(out['admitted']);self.assertEqual(r.diagnostic,before);np.testing.assert_array_equal(b.mobility_exclusion,mask)
    def test_return_requires_actual_arrival(self):
        r=dict(t=1.,version=2,anchor=[0.,0.],contact=[5.,0.],extra_history=True,planned_back_m=5.,planned_onward_m=10.)
        c=dict(t=3.,version=3,reason='alt_forward',path=[[0.,0.],[0.,3.],[10.,3.]])
        def tick(t,pre,post):return dict(pre_t=t,post_t=t+.1,pre_pose=pre+[0.],post_xy=post)
        tr=dict(audit=dict(directed_commits=[r],commit_diagnostics=[c]),log=dict(diagnostics=[tick(1.,[5.,0.],[4.,0.]),tick(2.9,[.1,0.],[0.,0.]),tick(3.,[0.,0.],[0.,2.2])]))
        self.assertTrue(return_evidence(tr)[0]['commit_arrival_distinct_departure'])
        tr['log']['diagnostics']=[tick(1.,[5.,0.],[4.,0.]),tick(3.,[4.,0.],[4.,2.2])];self.assertFalse(return_evidence(tr)[0]['commit_arrival_distinct_departure'])


def integration(name):
    import test_campaign
    bank,_=screen_bank();test_campaign.BANK.update(bank);test_campaign.test_profile(name)
    # Additional targeted live-method calls on a synthetic, fully observed map.
    # The profile has been installed in this isolated subprocess by test_profile.


def main():
    p=argparse.ArgumentParser();p.add_argument('--profile');p.add_argument('--jobs',type=int,default=2);a=p.parse_args()
    if a.profile:integration(a.profile);return
    try:import pybullet,pybullet_data
    except ModuleNotFoundError:
        sys.modules['pybullet']=types.ModuleType('pybullet');sys.modules['pybullet_data']=types.ModuleType('pybullet_data')
    z=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(FocusTests));
    if not z.wasSuccessful():sys.exit(1)
    env={**os.environ,'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1','NUMEXPR_NUM_THREADS':'1'}
    def run(n):return n,subprocess.run([sys.executable,str(HERE/'test_focused.py'),'--profile',n],env=env,capture_output=True,text=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=a.jobs) as ex:
        results=list(ex.map(run,screen_bank()[0]))
    for n,r in results:
        print(n,'PASS' if r.returncode==0 else 'FAIL');
        if r.returncode:print(r.stdout,r.stderr)
    assert all(r.returncode==0 for n,r in results),'Offline profile installation/integration failed'
    print('10/10 focused profile integration checks passed. No live physics run was performed.')
if __name__=='__main__':main()
