import unittest,sys,copy
from importlib.util import find_spec
if find_spec("skimage") is None:
    raise unittest.SkipTest("requires the scikit-image route solver")
from pathlib import Path
import numpy as np
from adapted_policies import *
sys.path.insert(0,str(Path(__file__).parent/'nav2'))
from shared_perception import Grid

class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng=np.random.default_rng(43);samples=[]
        for i in range(1000):
            p,s,r,k=rng.random(4);y=np.clip(1-.65*p-.15*s,.1,1)
            samples.append(dict(x=[p,s,r,k],traction=y,yaw_gain=.9,roughness=r*.5,speed=2*y))
        cls.model=fit_model(samples)
    def grid(self):
        g=Grid(61,.5,{'soft_cost':85.,'unknown_cost':20.,'hard_contact':True,'hard_semantic':False});g.weight[:]=5.;return g
    def policy(self,method,variant='balanced'):
        return Policy(PROFILES[method+'_'+variant],self.model,123,[10,0],.5)
    def test_training(self):
        self.assertEqual(self.model['n'],1000);self.assertTrue(np.allclose(np.sum(self.model['dist'],axis=1),1));self.assertGreater(self.model['soft_samples'],20)
    def test_tail_exact(self):
        q=np.zeros(10);q[0]=.1;q[9]=.9;self.assertAlmostEqual(lower_cvar(q,.2),.5);self.assertLess(lower_cvar(q,.1),lower_cvar(q,.5))
    def test_traction_response(self):
        g=self.grid();g.soft[:,30:]=5
        for method in METHODS:
            a=self.policy(method).maps(g);self.assertLess(a['traction'][30,45],a['traction'][30,15],method);self.assertGreater(a['cost'][30,45],a['cost'][30,15],method)
    def test_obstacle(self):
        g=self.grid();g.obstacles[26:35,29:32]=True
        for method in METHODS:
            p=self.policy(method);p.replan([-10,0,0],g);self.assertTrue(p.map['hard'][30,30]);self.assertTrue(p.path)
            bad,_=sample_grid(p.map['hard'],p.path,.5);self.assertFalse(bad.any())
    def test_nominal_commands(self):
        for method in METHODS:
            p=self.policy(method);v,w=p.command([-10,0,0],{'v':0.},self.grid(),0)
            self.assertGreater(v,0,method);self.assertLessEqual(v,2);self.assertLessEqual(abs(w),1.3);self.assertGreaterEqual(p.samples,97)
    def test_collision_rollout(self):
        g=self.grid();g.obstacles[30,31]=True;p=self.policy('evora_inspired');p.replan([-1.,0,0],g);p.aim=np.array([10,0]);c=np.zeros((1,12,2));c[...,0]=2
        self.assertTrue(np.isinf(p.rollout([-1.,0,0],c)[0]))
    def test_salon_adapts_and_resets(self):
        p=self.policy('salon_inspired');old=p.coeff.copy();x=[.7,.1,.2,1.]
        before=(basis(x)@p.coeff)[0]
        for _ in range(20):p.update_online(x,[.1,.9,.2,.2])
        self.assertLess((basis(x)@p.coeff)[0],before);self.assertEqual(p.online_updates,20);self.assertTrue(np.array_equal(self.policy('salon_inspired').coeff,old))
        q=self.policy('wayfast_inspired');old=q.coeff.copy();q.update_online(x,[.1,.9,.2,.2]);self.assertTrue(np.array_equal(q.coeff,old))
    def test_step_risk(self):
        g=self.grid();g.slope[:,30:]=22;a=self.policy('step_inspired').maps(g);self.assertGreater(a['risk'][30,45],a['risk'][30,15])
    def test_travsuite_inpainting(self):
        g=self.grid();g.soft[:]=5;g.weight[30,30]=0;g.soft[30,30]=0
        f=feature_map(g);self.assertGreater(f[30,30,0],.9);self.assertEqual(f[30,30,3],0)
    def test_reverse_contract(self):
        g=self.grid();p=self.policy('wayfast_inspired');p.replan([0,0,0],g);self.assertEqual(p.checked_reverse([0,0,0]),-.6)
        g.obstacles[30,28]=True;p.replan([0,0,0],g);self.assertEqual(p.checked_reverse([0,0,0]),0)
    def test_cautious_tail(self):
        g=self.grid();p=self.policy('evora_inspired');q=self.policy('evora_inspired','cautious');a=p.maps(g);b=q.maps(g);self.assertTrue((b['traction']<=a['traction']+1e-10).all())
    def test_contact(self):
        g=self.grid();p=self.policy('wayfast_inspired');a=p.maps(g)
        for _ in range(3):g.update_contact([0,0],1,.1)
        b=p.maps(g);self.assertLess(b['traction'][30,30],a['traction'][30,30]);self.assertGreater(b['cost'][30,30],a['cost'][30,30])
    def test_fresh_geometry(self):
        g=self.grid();p=self.policy('wayfast_inspired');p.command([-10,0,0],{'v':0.},g,0);old=p.geometry_updates
        g.obstacles[30,13]=True;p.command([-10,0,0],{'v':0.},g,1)
        self.assertGreater(p.geometry_updates,old);self.assertTrue(p.map['hard'][30,13])
    def test_swept_segment(self):
        g=self.grid();g.obstacles[30,30]=True;p=self.policy('step_inspired');p.maps(g)
        self.assertGreater(p.clearance([-2,0]),0);self.assertGreater(p.clearance([2,0]),0)
        self.assertFalse(p.segment_clear(np.array([-2.,0]),np.array([2.,0])))
    def test_immediate_full_speed(self):
        g=self.grid();g.obstacles[30,33]=True;p=self.policy('evora_inspired');p.maps(g)
        self.assertFalse(p.immediate_clear([0,0,0],np.array([[2.,0.]]))[0])
if __name__=='__main__':unittest.main()
