import copy, tempfile, unittest
from importlib.util import find_spec
if find_spec("skimage") is None:
    raise unittest.SkipTest("requires the scikit-image route solver")
from pathlib import Path
import numpy as np
from comprehensive import *

class Tests(unittest.TestCase):
    def setUp(self):
        self.cases=read(E/'seen_cases.json')['development']
    def test_default_budget(self):
        b=budget(25,3,6,2);self.assertEqual(sum(b.values()),14586);self.assertEqual(b['unseen'],11475);self.assertEqual(b['seen'],2295)
    def test_deterministic_repeats(self):
        a=repetitions(self.cases,3,'test');self.assertEqual(a,repetitions(self.cases,3,'test'));validate_bank(a,2,3)
        self.assertEqual(len(a),102);self.assertEqual(len({x['id'] for x in a}),102)
    def test_no_mutation(self):
        original=copy.deepcopy(self.cases);a=repetitions(self.cases,2,'a');self.assertEqual(original,self.cases)
        for c in a:
            if c.get('entry'):
                self.assertEqual(c['entry']['sensor_seed'],c['sensor_seed']);self.assertEqual(c['entry']['noise_repeat'],c['repeat']);self.assertEqual(c['entry']['id'],c['id'])
    def test_paired_physical_twins(self):
        a=repetitions(self.cases,3,'a');g=defaultdict(set)
        for c in a:g[c['seed'],c['physical_sha256'],c['repeat']].add(c['sensor_seed'])
        self.assertTrue(all(len(s)==1 for s in g.values()))
    def test_cohort_seed_disjoint(self):
        used={c['sensor_seed'] for c in self.cases};a=repetitions(self.cases,2,'a',used);b=repetitions(self.cases,2,'b',used)
        self.assertFalse({c['sensor_seed'] for c in a}&{c['sensor_seed'] for c in b});self.assertFalse({c['sensor_seed'] for c in a}&{c['sensor_seed'] for c in self.cases})
    def test_reject_missing_repeat(self):
        with self.assertRaises(RuntimeError):validate_bank(repetitions(self.cases,2,'a')[:-1],2,2)
    def test_reject_changed_geometry(self):
        a=repetitions(self.cases,2,'a');a[1]['hidden_sha256']='changed'
        with self.assertRaises(RuntimeError):validate_bank(a,2,2)
    def test_order_is_reproducible(self):
        a=ordered(ALL_NAMES,self.cases[0]);self.assertEqual(set(a),set(ALL_NAMES));self.assertEqual(a,ordered(ALL_NAMES,self.cases[0]));self.assertNotEqual(a,ordered(ALL_NAMES,self.cases[1]))
    def test_model_validation(self):
        samples=[dict(x=[.6,.2,.3,1.],traction=.3,yaw_gain=.9,roughness=.4,speed=.6)]*20
        coeff=np.zeros((8,4));coeff[0]=[.3,.9,.4,.6];prob=np.zeros((15,10));prob[:,3]=1
        q=model_metrics(dict(coeff=coeff.tolist(),dist=prob.tolist()),samples);self.assertLess(q['model_score'],1e-10)
    def test_rank_selection(self):
        scores={n:dict(qualified_90_zero=False,balanced_loss=20.,unsafe_missions=1,safe=30) for n in ALL_NAMES}
        scores['nav2_ind_slow']=dict(qualified_90_zero=True,balanced_loss=99.,unsafe_missions=0,safe=32)
        chosen=choose(scores);self.assertIn('nav2_ind_slow',chosen);self.assertEqual(len(chosen),7)
    def test_world_cluster(self):
        rows=[]
        for seed in (1,2,3):
            for k in (0,1,2):
                for n,v in [('omr_b',True),('other',False)]:rows.append(dict(method=n,case_id=f'{seed}:{k}',seed=seed,safe=v,unsafe=not v,capped_time_s=20 if v else 160))
        a=primary_contrasts(rows,['omr_b','other']);self.assertEqual(a[0]['world_blocks'],3);self.assertEqual(a[0]['paired_missions'],9);self.assertEqual(a[0]['candidate_minus_omr'],-100.);self.assertEqual(a[0]['bonferroni_familywise_low'],-100.)
    def test_cache(self):
        with tempfile.TemporaryDirectory() as t:
            out=Path(t);c=self.cases[0];d={'cases':[c]};m={'manifest_id':'fake'};f=folder(out,0,c,'omr_b');f.mkdir(parents=True)
            def invoke():
                for name in ('result.json','trace.json','common_metrics.json'):write(f/name,{'safe':False})
                return {'safe':False}
            self.assertEqual(validated_task(out,d,m,0,'omr_b',invoke),{'safe':False})
            def no_rerun():raise AssertionError('Completed failure must not rerun')
            self.assertEqual(validated_task(out,d,m,0,'omr_b',no_rerun),{'safe':False});write(f/'trace.json',{'changed':True})
            with self.assertRaises(RuntimeError):validated_task(out,d,m,0,'omr_b',no_rerun)

if __name__=='__main__':unittest.main()
