import unittest,sys,os,json,tempfile
from pathlib import Path
import numpy as np
import terrain_bank as t
from scipy.ndimage import distance_transform_edt
class BankTests(unittest.TestCase):
 def test_full_bank(self):self.assertEqual(len(t.validate()),60)
 def test_enlargement(self):
  b=t.manifest();self.assertEqual(b['version'],'sand_bank_v2_large');self.assertEqual(sum(len(m['patches']) for m in b['maps']),150)
  for m in b['maps']:
   self.assertGreaterEqual(m['soft_area_m2'],2*m['v1_soft_area_m2'])
   for p in m['patches']:
    self.assertGreaterEqual(p['area_ratio'],2)
    if p['shape']=='rectangle':
     self.assertLessEqual(abs(np.degrees(p['angle_rad'])),7.000001);self.assertGreaterEqual(p['bbox_height_m'],1.8*p['bbox_width_m'])
 def test_endpoint_identity(self):
  a=t.missions(1001);b=t.missions(1002);self.assertEqual(a,t.missions(1001));self.assertEqual(len({x['id'] for x in a}),60)
  for x,y in zip(a,b):
   self.assertEqual(x['map_sha'],y['map_sha']);self.assertNotEqual(x['physical_sha256'],y['physical_sha256']);self.assertNotEqual(x['start'],y['start']);self.assertNotEqual(x['goal'],y['goal']);self.assertGreaterEqual(x['straight_m'],30);self.assertTrue(-33<=x['start'][0]<=-23)
 def test_shapes(self):
  b=t.manifest();self.assertEqual({p['shape'] for m in b['maps'] for p in m['patches']},set(t.SHAPES))
 def test_endpoints_are_clear(self):
  for c,m in zip(t.missions(1001),t.manifest()['maps']):
   s=t.load_map(m)['soft'];clear=distance_transform_edt(s<=.08)*t.RES
   for p in (c['start'][:2],c['goal']):
    i,j=np.rint((np.asarray(p)+40)/.5).astype(int);self.assertGreaterEqual(clear[j,i],2.5)
 def test_challenge(self):
  self.assertTrue(all(x['direct_intersects'] for x in t.missions(1001,'crossing')));self.assertGreaterEqual(sum(x['direct_intersects'] for x in t.missions(1001,'mixed')),30)
 def test_injected_worker_compiles(self):
  p=t.ROOT/'engine'/'terrain_worker.py';src=p.read_text();before=src.split('sys.argv[0]=str(worker)')[0];ns={'__file__':str(p)};exec(compile(before,str(p),'exec'),ns);compile(ns['source'],str(ns['worker']),'exec');self.assertIn('terrain=native_terrain(case)',ns['source']);self.assertIn('simulator.camera',ns['source']);self.assertIn('information_mode',ns['source'])
if __name__=='__main__':unittest.main(verbosity=2)
