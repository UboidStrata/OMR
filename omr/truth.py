"""Read-only terrain-information control. This is not optimal control.

The policy sees height, slope and local softness without a synthetic scan. The
same heuristic vehicle model remains in use; access to terrain truth does not
imply access to true traction dynamics or future optimal actions.
"""
import numpy as np
from .mapping import BeliefMap


class TerrainTruthMap(BeliefMap):
    def __init__(self, terrain, **kwargs):
        super().__init__(terrain.N,terrain.res,**kwargs)
        # Read-only information controls do not consult or mutate an adaptive
        # sensor posterior. Their local true-softness override remains explicit.
        self.adaptive=self.hypotheses=None
        self._true_soft=np.array(terrain.soft,copy=True)
        self._true_rock=np.array(terrain.rock, dtype=bool, copy=True)
        self.n_obs.fill(1)
        self.h_mean=np.array(terrain.H,copy=True)
        self.h_std=np.zeros_like(self.h_mean)
        self.slope=np.array(terrain.slope_deg,copy=True)
        self.geometry_slope=self.slope.copy()
        self.slope_std=np.zeros_like(self.slope)
        self.observed=np.ones_like(self.n_obs,dtype=bool)
        self.slope_conf=np.ones_like(self.slope)
        for array in (self._true_soft, self._true_rock, self.h_mean, self.slope,
                      self.h_std, self.slope_std, self.observed):
            array.setflags(write=False)
        self._dirty=False

    def refresh(self):
        self._dirty=False

    def update_lidar(self,*args,**kwargs):
        pass

    def update_semantic(self,*args,**kwargs):
        pass

    def update_proprio(self,*args,**kwargs):
        pass

    def inject_slope_floor(self,*args,**kwargs):
        pass

    @property
    def p_soft(self):
        return (self._true_soft>.35).astype(float)

    @property
    def p_soft_var(self):
        return np.zeros_like(self._true_soft)

    def expected_slip(self):
        # Same stated slope rule as the normal map, with local true softness.
        mean=np.clip(self._true_soft+.6*np.clip((self.slope-12.)/20.,0,1),0,.95)
        return mean,np.zeros_like(mean)

    def measured_obstacles(self):
        # Oracle information is explicit here, never exposed through normal
        # perception or the learned parameter policy's observation projection.
        return self._true_rock

    def cost_maps(self,slope_gain=1.):
        mean,std,lethal,_=super().cost_maps(slope_gain)
        return mean,std,lethal,(self._true_soft>.85).astype(float)
