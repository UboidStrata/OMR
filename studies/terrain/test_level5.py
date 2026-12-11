import unittest, tempfile, os, json
from pathlib import Path
from unittest.mock import patch
from importlib.util import find_spec
import numpy as np
import level5_roaming as s
import roaming_memory as rm
from test_roaming import sample, firm_map

class Tests(unittest.TestCase):
    def test_missions(self):
        maps=[m for m in s.tb.manifest()['maps'] if m['level']==5];self.assertEqual(len(maps),12)
        for m in maps:
            cs=s.missions(m,2026121105);self.assertEqual(len({c['id'] for c in cs}),6);self.assertTrue(all(c['straight_m']>=45 and c['map_sha']==m['sha256'] for c in cs));self.assertEqual(cs[-1]['roam_tag'],'final_01')
            pts=np.array([q for c in cs for q in (c['start'][:2],c['goal'])]);d=np.linalg.norm(pts[:,None]-pts[None,:],axis=-1)+np.eye(12)*100;self.assertGreaterEqual(d.min(),4.)
    def test_no_label_expansion(self):
        m=rm.empty();m['sem_n'][80,80]=8;m['sem_soft'][80,80]=0;m['lidar_n'][20,20]=1;f=rm.fields(m,strict=True);self.assertEqual(f['known'].sum(),2);self.assertEqual(f['firm'].sum(),1);self.assertEqual(f['supported'].sum(),1);self.assertFalse(f['allowed'].any())
    @unittest.skipUnless(find_spec("skimage"), "requires the scikit-image route solver")
    def test_no_unseen_route(self):
        m=rm.empty();self.assertIsNone(rm.route(m,[-27,0,0],[27,0],strict=True)[0]);m=firm_map();r,e=rm.route(m,[-27,0,0],[27,0],strict=True);self.assertIsNone(e);self.assertAlmostEqual(r['length_m'],54.)
        m['sem_n'][:,79:82]=0;self.assertIsNone(rm.route(m,[-27,0,0],[27,0],strict=True)[0])
    def test_contact_truth_is_ignored(self):
        a=[sample(v=.12,slip=.82) for _ in range(18)];b=[{**q,'soft_gt':1,'hazard':True} for q in a];x=rm.empty(rm.OBS);y=rm.empty(rm.OBS);rm.observe_trace(x,a);rm.observe_trace(y,b);self.assertEqual(rm.digest(x),rm.digest(y));self.assertGreater(x['bad_n'].sum(),0)
    def test_native_snapshot(self):
        root=Path(os.environ.get('OMR_NATIVE_ROOT',Path(__file__).resolve().parent/'runtime/decision'))
        if not root.exists():self.skipTest('Native root unavailable')
        import sys;sys.path.insert(0,str(root))
        from omr import mapping,configuration
        from mechanisms import install_profile
        cfg=configuration.load(overrides=s.rs.P['overrides']);audit=dict(gate_transitions=[],gate_ticks=[],propagation_suppressed=[],margin_events=[]);install_profile(s.rs.P,audit,cfg)
        with tempfile.TemporaryDirectory() as t:
            p=Path(t);rm.save(p/'in.npz',rm.empty())
            with patch.dict(os.environ,dict(ROAM_MODE='explore',ROAM_MEMORY=str(p/'in.npz'),ROAM_OBSERVATIONS=str(p/'obs.npz'),ROAM_LIVE=str(p/'live.npz'))):
                finish=rm.install(s.rs.P,audit,cfg);b=mapping.BeliefMap(161,.5,cfg=cfg);b.update_semantic(np.array([80,81]),np.array([80,81]),np.array([0.,1.]),np.array([1.,.15]));finish.snapshot(1.);q=sample();q['post_t']=2.;finish({'diagnostics':[q]});o=rm.load(p/'obs.npz',rm.OBS);self.assertEqual(o['sem_n'].sum(),1);self.assertEqual(o['sem_n'][80,80],1);self.assertEqual(o['sem_n'][81,81],0)
                with np.load(p/'live.npz') as live:self.assertEqual(live['sem_n'].shape,(2,161,161));self.assertEqual(live['t'].tolist(),[1.,2.])
if __name__=='__main__':unittest.main(verbosity=2)
