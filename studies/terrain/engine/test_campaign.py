#!/usr/bin/env python3
"""Offline integration tests: use original native source, never fabricate physics outcomes.
Each profile is installed in a separate interpreter because it patches methods in memory.
"""
import argparse, concurrent.futures as cf, json, os, subprocess, sys, types, unittest, tempfile, copy
from pathlib import Path
from profiles import BANK,CORE,FACTORIAL,REACTIVE_FACTORIAL,change,shared_contact
from report_campaign import factorial_name,ranking,stats,pair_metrics,first_divergence,factorial
from run_campaign import calibration_bank,validation_bank,unique_add,make_design,digest
import numpy as np
HERE=Path(__file__).resolve().parent

def test_profile(name):
    # Import stubs are allowed ONLY in the offline test interpreter when PyBullet is missing.
    try:import pybullet,pybullet_data
    except ModuleNotFoundError:
        sys.modules['pybullet']=types.ModuleType('pybullet');sys.modules['pybullet_data']=types.ModuleType('pybullet_data')
    from omr import mapping,planner,monitor,configuration,strategies,mobility
    from mechanisms import install_profile
    p=copy.deepcopy(BANK[name]);cfg=configuration.load(overrides=p['overrides'])
    assert cfg['feasibility_mode']=='checked' and cfg['mobility_guard'] and cfg['mobility_return_scope']=='independent'
    audit=dict(gate_ticks=[],gate_transitions=[],propagation_suppressed=[],margin_events=[])
    def model():
        b=mapping.BeliefMap(61,.5,cfg=cfg);b.slope[:]=0.;b.slope_std[:]=0.;b.n_obs[:]=4;b._dirty=False;b.a_soft[:]=.5;b.a_firm[:]=10.;return b
    # Native baseline comparison for passive wrappers on the same synthetic belief.
    before=None
    if name in ('compact','reactive_compact'):
        b=model();s=strategies.make(p['strategy'],b,(9.,0.),cfg);s.reset((-9.,0.,0.),0.);before=np.array(s.plan.path_xy)
    install_profile(p,audit,cfg)
    if p['controller']=='hybrid_pp':
        sys.path.insert(0,str(HERE/'reference_runner'));from hybrid_pursuit import install;install()
    b=model();s=strategies.make(p['strategy'],b,(9.,0.),cfg);s.reset((-9.,0.,0.),0.)
    assert s.plan is not None and audit['commit_diagnostics'] and audit['plan_requests']
    assert len(audit['commit_diagnostics'][0]['path'])>2
    if before is not None:np.testing.assert_array_equal(before,s.plan.path_xy)
    assert audit['resolved_config']==cfg and audit['policy']==p['strategy']
    mob=mobility.MobilityRecovery(b,cfg);s.mobility_recovery=mob
    prop=dict(v=1.1,v_wheel=1.2,slip=.12,slip_ema=.12,slip_valid=True,slip_age_s=0.,roll=0.,pitch=0.,yaw_rate=.01)
    # Exercise actual guard/mapper/strategy functions on valid synthetic observations.
    for k in range(15):
        t=1.1+.1*k;pose=(-9+.1*k,0.,0.);ret=mob.update(t,pose,prop,(1.2,0.));assert ret is None
        if p.get('belief')=='local':b.observe_local_mobility(*pose[:2],prop,t)
        s.step(t,pose,prop,True,np.array([[-9.,0.],pose[:2]]))
    assert audit['gate_ticks'] and len(s.command(pose))==3
    if p['local_contact'] or p['legacy'] or p.get('belief')=='local':assert hasattr(b,'_local_n') and float(b._local_n.sum())>0
    mask=b.lethal_mask().copy();b.mobility_exclusion[30,30]=True;b.invalidate_reads();assert b.lethal_mask()[30,30]
    print('PROFILE_PASS',name,flush=True)


def fixture(safe=True,work=1000.,time=40.,haz=0.,viol=0,case=0,profile='compact',seed=1):
    return dict(case=case,case_id=str(case),seed=seed,condition='nominal:visible',profile=profile,safe=safe,success=safe,violations=viol,rollover_or_offmap=False,time_s=time,distance_m=40.,work_j=work,hazard_s=haz,noncritical_hazard_s=haz,noncritical_soft_s=haz,critical_exposure_s=viol*.1,retreats=0,retreats_completed=0,replans=0,strategic_reverts=0,continue_without_finite_alternative=0,continue_at_low_speed=0,guard_deferred_ticks=0,distinct_mild_patch_present=False,distinct_mild_safe_crossing_no_reverse=False,approach_plan_mild_core_contact=False,initial_plan_mild_core_contact=False,first_mild_crossing_lateral_max_m=None,initial_plan_mild_core_length_m=0.,approach_plan_mild_core_length_m=0.)

class StudyTests(unittest.TestCase):
    def test_bank_and_factorial(self):
        import itertools
        self.assertEqual(len(BANK),55);self.assertEqual(len(FACTORIAL),16);self.assertEqual(len(REACTIVE_FACTORIAL),8)
        self.assertEqual(set(FACTORIAL),{factorial_name(b) for b in itertools.product((0,1),repeat=4)})
        for n in REACTIVE_FACTORIAL:
            self.assertEqual(change(BANK[n],strategy='omr'),BANK[n.removeprefix('reactive_')])
    def test_noncritical_exposure_not_gate(self):
        a=stats([fixture(haz=20.)],160,1);self.assertTrue(a['qualified_90'])
        b=stats([fixture(haz=0.,viol=1)],160,1);self.assertFalse(b['qualified_90'])
    def test_failure_penalized_efficiency(self):
        q=stats([fixture(),fixture(safe=False,work=500.,time=10.,case=1)],160,2)
        self.assertEqual(q['mean_capped_time_s'],100.);self.assertEqual(q['work_per_safe_goal_j'],1500.)
    def test_zero_goals(self):self.assertIsNone(stats([fixture(safe=False)],160,1)['work_per_safe_goal_j'])
    def test_pairing(self):
        a=[fixture(case=0,seed=1),fixture(case=1,seed=2,safe=False)]
        b=[fixture(case=0,seed=1,safe=False),fixture(case=1,seed=2)]
        q=pair_metrics(a,b,160);self.assertEqual((q['wins'],q['losses'],q['delta_safe_pp']),(1,1,0.))
    def test_factorial_known_effect(self):
        rr=[fixture(safe=bool(n.startswith('guard_balanced')),profile=n) for n in FACTORIAL]
        a,b,c=factorial(rr,160);self.assertEqual(len(a),4);self.assertEqual(len(b),32);self.assertEqual(len(c),6);self.assertEqual(a[0]['safe_delta'],1.);self.assertEqual(a[1]['safe_delta'],0.)
    def test_equal_contact(self):
        a=shared_contact(BANK['guard_balanced_direct_localmap'],'omr');b=shared_contact(BANK['guard_balanced_direct_localmap'],'reactive')
        self.assertEqual(change(a,strategy='reactive'),b);self.assertTrue(a['share_map']);self.assertEqual(a['overrides']['patch_update'],'none');self.assertFalse(a['overrides']['alarm_propagation'])
    def test_calibration_and_freeze(self):
        m={'profiles':BANK};scores=[dict(profile='guard_balanced_direct_localmap',policy='omr'),dict(profile='reactive_compact',policy='reactive')]
        bank,alias,meta=calibration_bank(m,scores)
        self.assertLessEqual(len(bank),24)
        for n,p in bank.items():self.assertIn(change(p,strategy='reactive' if p['strategy']=='omr' else 'omr'),bank.values())
        s={'selected':{'omr':'guard_balanced','reactive':'reactive_compact'},'exploratory_best':{}}
        vb,va,meta=validation_bank(m,s,False);self.assertEqual(vb[va['selected_omr']],BANK['guard_balanced']);self.assertEqual(vb[va['selected_reactive']],BANK['reactive_compact']);self.assertFalse(meta['exploratory'])
    def test_no_qualification_no_silent_selection(self):
        with self.assertRaises(RuntimeError):validation_bank({'profiles':BANK},{'selected':{'omr':None,'reactive':None},'exploratory_best':{}},False)
    def test_manifest_reference_digest(self):
        r=json.loads((HERE/'reference_design.json').read_text());self.assertEqual(digest({k:v for k,v in r.items() if k!='id'})[:20],r['id']);self.assertEqual(len(r['cases']),34)
    def test_first_divergence(self):
        q=dict(t=0.,command=[1.,0.],post_xy=[0.,0.],events=[],decision=None,version=1);b={**q,'command':[0.,0.]};self.assertEqual(first_divergence([q],[b])['first_command_difference']['t_s'],0.)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--profile');p.add_argument('--all',action='store_true');p.add_argument('--jobs',type=int,default=4);a=p.parse_args()
    if a.profile:test_profile(a.profile)
    else:
        result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(StudyTests))
        if not result.wasSuccessful():sys.exit(1)
        names=list(BANK) if a.all else CORE+['compact_no_revert','compact_contact_only','guard_balanced_direct_local_selective','compact_mixture_local','compact_original_pp']
        env={**os.environ,'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1','NUMEXPR_NUM_THREADS':'1'}
        def run(n):
            r=subprocess.run([sys.executable,str(HERE/'test_campaign.py'),'--profile',n],env=env,capture_output=True,text=True);return n,r
        with cf.ThreadPoolExecutor(max_workers=a.jobs) as ex:
            failed=[]
            for n,r in ex.map(run,names):
                if r.returncode:failed.append(n);print('FAIL',n,r.stdout,r.stderr,flush=True)
                else:print('PASS',n,flush=True)
        print(f'{len(names)-len(failed)}/{len(names)} profile integration checks passed (synthetic native map/guard/strategy; no physics).')
        if failed:sys.exit(1)
