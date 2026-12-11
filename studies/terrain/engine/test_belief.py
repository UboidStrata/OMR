"""Offline checks against original Nov16 mapping/planner/monitor source. No physics calls."""
from importlib.util import find_spec
import sys,types,unittest,math
import numpy as np
# Only permit import stubs for this offline test process if PyBullet is not installed.
try:import pybullet,pybullet_data
except ModuleNotFoundError:
    sys.modules['pybullet']=types.ModuleType('pybullet');sys.modules['pybullet_data']=types.ModuleType('pybullet_data')
from omr import mapping,planner,monitor
from local_belief import install,MU,TAIL
from run_belief import extra_metrics,paired
from test_selective import CrossingTests,p

N=41;RES=.5
native=mapping.BeliefMap(N,RES)
native.slope[:]=0;native.slope_std[:]=0;native._dirty=False
native.a_soft[:]=8;native.a_firm[:]=2
native.mobility_exclusion[10,10]=True
native_mask=native.lethal_mask().copy()
native_risk=native.cost_maps()[3].copy()
install('local')

def model():
    b=mapping.BeliefMap(N,RES);b.slope[:]=0;b.slope_std[:]=0;b._dirty=False
    b.a_soft[:]=8;b.a_firm[:]=2
    return b

def samples(b,x,y,s):
    for i in range(9):
        # Simulated separate contact locations close to the target cell.
        a=x+(-.15 if i%2==0 else .15)
        b.observe_local_mobility(a,y,p(s=s,v=1.0 if s<.5 else .12,raw=s),float(i)*.6)

class BeliefTests(unittest.TestCase):
    def test_prior_is_uncertain(self):
        self.assertGreater(TAIL,.05);self.assertLess(TAIL,.3);self.assertGreater(MU,.4);self.assertLess(MU,.65)
    def test_prior_lower_than_original(self):
        self.assertLess(model().cost_maps()[3][20,20],native_risk[20,20])
    def test_local_mild_decreases_expected_slip(self):
        b=model();before=b.expected_slip()[0][20,20];samples(b,0,0,.32);self.assertLess(b.expected_slip()[0][20,20],before);self.assertGreater(b.p_soft[20,20],.75)
    def test_local_severe_increases_risk(self):
        b=model();before=b.cost_maps()[3][20,20];samples(b,0,0,.92);self.assertGreater(b.cost_maps()[3][20,20],before+.15)
    def test_remote_patch_unchanged(self):
        b=model();before=b.cost_maps()[3][20,32];samples(b,0,0,.92);self.assertEqual(b.cost_maps()[3][20,32],before)
    def test_two_patches_separated(self):
        b=model();samples(b,-3,0,.32);samples(b,3,0,.92);a=b.xy_to_ij(-3,0);z=b.xy_to_ij(3,0);self.assertLess(b.cost_maps()[3][a],b.cost_maps()[3][z]);self.assertLess(b.expected_slip()[0][a],b.expected_slip()[0][z])
    def test_invalid_samples_rejected(self):
        b=model();b.observe_local_mobility(0,0,p(s=.9,slip_valid=False),0.);b.observe_local_mobility(0,0,p(s=.9,yaw_rate=.8),1.);b.observe_local_mobility(0,0,p(s=.9,slip_age_s=.5),2.);self.assertEqual(b._local_n.sum(),0)
    def test_no_repeated_tick_overconfidence(self):
        b=model();
        for i in range(100):b.observe_local_mobility(0,0,p(s=.4),i*.1)
        self.assertLessEqual(b._local_n[20,20],1.)
    def test_cache_invalidates(self):
        b=model();
        with b.read_cycle():
            old=b.cost_maps()[3][20,20];samples(b,0,0,.92);self.assertGreater(b.cost_maps()[3][20,20],old)
    def test_native_exclusion_preserved(self):
        b=model();b.mobility_exclusion[10,10]=True;self.assertTrue(np.array_equal(b.lethal_mask(),native_mask))
    def test_route_risk_uses_local_tail(self):
        b=model();xy=np.array([[-1.,0],[0,0],[1,0]]);samples(b,0,0,.92);risk=planner.evaluate_path(b,xy)[2];iy,ix,_,_=planner._path_projection(b,xy);expected=planner.stuck_term(b.cost_maps()[3][iy,ix],1.0);self.assertAlmostEqual(risk,expected)
    @unittest.skipUnless(find_spec("skimage"), "requires the scikit-image route solver")
    def test_monitor_snapshot_uses_local_tail(self):
        b=model();samples(b,0,0,.92);plan=planner.plan_path(b,(-3,0),(3,0),lam=.7);self.assertIsNotNone(plan);a=monitor.snapshot(b,plan,0.);iy,ix=np.array(plan.path_ij).T;np.testing.assert_allclose(a.cell_pstuck,b.cost_maps()[3][iy,ix])
    def test_mixed_patch_metric(self):
        tr=CrossingTests().trace([(x,0) for x in np.linspace(-3,3,61)]);tr['plans']=[{'path':[[-3,0],[0,0],[3,0]]}];tr['log']['x']=[q['post_xy'][0] for q in tr['log']['diagnostics']];tr['log']['y']=[0]*len(tr['log']['x']);tr['log']['t']=[q['post_t'] for q in tr['log']['diagnostics']];r=extra_metrics(tr,{'label':'stress:heterogeneous'},True);self.assertTrue(r['distinct_mild_safe_crossing_no_reverse']);self.assertTrue(r['initial_plan_mild_core_contact'])

if __name__=='__main__':unittest.main(verbosity=2)
