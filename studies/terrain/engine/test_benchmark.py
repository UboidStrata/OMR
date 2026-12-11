import unittest,sys,copy,json,tempfile
from pathlib import Path
from benchmark import OMR,NATIVE,BANK,E
from nav2_profiles import params
from observation_audit import fingerprint,install_sensor_audit,compare
from benchmark_metrics import summary,compare_pairs,audit_pair,normalize
import numpy as np
sys.path.insert(0,str(Path(__file__).parent/'nav2'))
from shared_perception import Grid
from costmap_check import sample
class Test(unittest.TestCase):
 def test_profile(self):
  q=copy.deepcopy(NATIVE['reactive_matched']);q['strategy']='omr';self.assertEqual(q,OMR);self.assertEqual(OMR['guard']['max_defer_m'],12.)
 def test_seen(self):
  d=json.loads((E/'seen_cases.json').read_text());self.assertEqual([len(d[k]) for k in ('development','calibration')],[34,51]);self.assertFalse({x['seed'] for x in d['development']}&{x['seed'] for x in d['calibration']})
 def test_nav(self):
  for p in BANK.values():
   d=params(p);self.assertEqual(d['velocity_smoother']['ros__parameters']['max_velocity'],[2.,0.,1.3]);self.assertEqual(d['velocity_smoother']['ros__parameters']['min_velocity'],[-.8,0.,-1.3]);self.assertTrue(d['collision_monitor']['ros__parameters']['enabled']);self.assertTrue(all(not d[k][k]['ros__parameters']['trinary_costmap'] for k in ('local_costmap','global_costmap')))
 def test_costs(self):
  p=copy.deepcopy(BANK['nav2_ind_severe_lethal']);g=Grid(11,.5,p);g.semantic([2,3],[2,3],[1,0],[3,3]);self.assertEqual(int(g.costs()[2,2]),95);self.assertEqual(int(g.costs()[3,3]),0);self.assertEqual(int(g.costs()[0,0]),20)
  for _ in range(3):g.update_contact([0,0],1,.1)
  self.assertEqual(int(g.costs()[5,5]),100);self.assertLess(int(g.costs()[4,5]),100)
  p['hard_semantic']=True;self.assertEqual(int(g.costs()[2,2]),100)
 def test_probe(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'sample.npz';np.savez(p,data=np.ones((10,10))*165,origin=[-5.,-5.],resolution=1.,sim_t=2.);self.assertEqual(sample(p,[0.,0.]),(165.,2.))
 def test_sensor(self):
  class S:
   def __init__(self,**kw):
    for k,v in dict(mass=50,wheel_radius=.17,track=.88,max_torque=40,physics_dt=1/120,control_dt=.1,sub=12,lidar_every=2,lidar_range=25).items():setattr(self,k,v)
   def state(self):return (0,0,0)
   def lidar(self):return np.ones((2,3)),np.zeros(3)
   def semantic_obs(self,*a):return [1],[2],[0],[.5]
   def proprio(self):return {'v':0.}
   def set_cmd(self,v,w):return None
  a=install_sensor_audit(S);s=S(terrain_contact_mode='wheels');s.lidar();s.semantic_obs();s.proprio();s.set_cmd(2,1.3);self.assertTrue(all(compare(a,a).values()));s.set_cmd(3,0);self.assertFalse(compare(a,a)['envelope_match'])
 def test_metrics(self):
  r=dict(method='a',case_id='1',seed=1,safe=True,success=True,unsafe=False,violations=0,time_s=10.,capped_time_s=10.,distance_m=5.,work_j=10.,critical_exposure_s=0.,hazard_s=0.,noncritical_hazard_s=0.,distinct_mild_patch_present=True,distinct_mild_safe_crossing_no_reverse=True,reverse_command_ticks=0,low_progress_ticks=0)
  s=summary([r,{**r,'case_id':'2','safe':False,'success':False,'capped_time_s':160.}]);self.assertEqual(s['work_per_safe_goal_j'],20.);self.assertEqual(s['capped_time_s'],85.);self.assertFalse(s['qualified_90_zero']);p=compare_pairs([r],[{**r,'method':'b','safe':False}]);self.assertEqual(p['delta_safe_pp'],-100)
if __name__=='__main__':unittest.main()
