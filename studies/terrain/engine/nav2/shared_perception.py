"""Terrain-informed Nav2, no evaluator truth. Two independently declared front ends.
The independent one estimates semantic frequency, measured geometry and local slip.
The shared control uses the frozen OMR-B base mapping/common contact update ONLY.
No OMR decisions, recovery, strategic memory or planner/controller are installed.
"""
import json,os,math
from pathlib import Path
import numpy as np
from scipy.ndimage import distance_transform_edt,gaussian_filter,maximum_filter
from independent_base import IndependentGrid, SharedPerception as IndependentPerception, scan
from shared_base import SharedPerception as BasePerception, scan_from_shared_cloud


def settings():
    return json.loads(Path(os.environ['NAV2_TERRAIN_PROFILE']).read_text())

class Grid(IndependentGrid):
    def __init__(self,n,res,p):
        super().__init__(n,res);self.profile=p
        self.slope=np.zeros((n,n));self.contact_count=np.zeros((n,n));self.contact_sum=np.zeros((n,n));self.contact_max=np.zeros((n,n))
    def geometry(self,pts):
        super().geometry(pts)
        known=self.hcount>0
        if known.any():
            h=self.hsum/np.maximum(self.hcount,1)
            near=distance_transform_edt(~known,return_distances=False,return_indices=True)
            filled=gaussian_filter(h[tuple(near)],sigma=0.8)
            gy,gx=np.gradient(filled,self.res,self.res)
            support=maximum_filter(known.astype(np.uint8),size=3)>0
            self.slope=np.where(known&support,np.degrees(np.arctan(np.hypot(gx,gy))),0.)
    def update_contact(self,xy,wheel,body):
        if wheel<=.3:return None
        slip=float(np.clip(1-body/wheel,0,1));ix,iy=self.indices(xy)
        if 0<=ix<self.n and 0<=iy<self.n:
            self.contact[iy,ix]=max(self.contact[iy,ix],slip)
            self.contact_count[iy,ix]+=1;self.contact_sum[iy,ix]+=slip;self.contact_max[iy,ix]=max(self.contact_max[iy,ix],slip)
        return slip
    def costs(self):
        p=self.profile;frac=np.divide(self.soft,self.weight,out=np.zeros_like(self.soft),where=self.weight>0)
        semantic=np.where(self.weight>0,p['soft_cost']*frac,p['unknown_cost'])
        # Finite, graded contact risk is retained rather than treated as ordinary firm ground.
        contact=np.maximum(95*self.contact,95*np.divide(self.contact_sum,self.contact_count,out=np.zeros_like(self.contact_sum),where=self.contact_count>0))
        # Local contact evidence can extend one measured grid cell (not a truth mask).
        contact=maximum_filter(contact,size=3)
        grade=np.clip(np.maximum.reduce([semantic,contact,3*np.maximum(0,self.slope-10)]),0,99)
        out=np.rint(grade).astype(np.int8)
        hard=self.obstacles|(self.slope>32)
        if p['hard_contact']:
            hard|=(self.contact_count>=3)&(np.divide(self.contact_sum,self.contact_count,out=np.zeros_like(self.contact_sum),where=self.contact_count>0)>=.80)
        if p['hard_semantic']:
            hard|=(self.weight>=2)&(frac>=.70)
        out[hard]=100
        return out

class Independent(IndependentPerception):
    def __init__(self,sim,old_root):
        # Mirror native initial scan, then tick-0 proprio + scan schedule.
        self.sim=sim;self.grid=Grid(sim.t.N,sim.t.res,settings());self.scans=0;self.contact_updates=0;self.semantic_reports=0;self.map_updates=0;self.last_proprio={};self.new_scan()
    def step_sensors(self,k):
        p=self.sim.proprio();self.last_proprio={k:float(p[k]) for k in ('v','v_wheel','roll','pitch','yaw_rate','v_lat')}
        if k%self.sim.lidar_every==0:self.new_scan()
        vx,_,_=self.sim.body_velocity()
        # Do not learn a false forward-slip observation from active reversing or rotation.
        val=None
        if self.sim.v_cmd>=0.4 and abs(float(p['yaw_rate']))<=.6 and vx>=0:
            val=self.grid.update_contact(self.sim.state()[:2],p['v_wheel'],vx)
        if val is not None:self.contact_updates+=1
        self.last_proprio['independent_slip']=0. if val is None else val
        self.last_proprio['slip_ema']=float(p['slip_ema']);self.last_proprio['slip_valid']=bool(p.get('slip_valid',True))
        return p
    def message(self,kind='step',goal=None):
        return super().message(kind,goal)

class Shared(BasePerception):
    def __init__(self,sim,old_root):
        from omr.mapping import BeliefMap
        from omr import configuration
        p=json.loads(Path(os.environ['OMR_B_PROFILE']).read_text())
        cfg=configuration.load(overrides=p['overrides'])
        self.cfg=cfg;self.profile=settings();self.sim=sim;self.belief=BeliefMap(sim.t.N,sim.t.res,v_max=cfg['v_max'],cfg=cfg,
            prior_soft=cfg.get('prior_soft',.15),prior_strength=cfg.get('prior_strength',2.),soft_prior_level=cfg.get('soft_prior_level',.75),prior_slope_deg=cfg.get('prior_slope_deg',6.),prior_slope_std=cfg.get('prior_slope_std',12.))
        self.scans=0;self.contact_updates=0;self.semantic_reports=0;self.map_updates=0;self.last_cloud=np.empty((0,3));self.last_scan=[26.]*181;self.last_proprio=None
        self.last_patch_xy=(1e9,1e9);self.patch_updates=0;self.new_scan()
    def step_sensors(self,k):
        from omr.monitor import inject_patch_evidence,patch_settings
        p=super().step_sensors(k);x,y,yaw=self.sim.state()
        if p['v_wheel']>.3 and p['slip_ema']>self.cfg.get('common_patch_slip_threshold',.3) and math.hypot(x-self.last_patch_xy[0],y-self.last_patch_xy[1])>self.cfg.get('common_patch_min_move_m',2.):
            inject_patch_evidence(self.belief,x,y,heading=yaw,**patch_settings(self.cfg));self.last_patch_xy=(x,y);self.patch_updates+=1
        return p
    def message(self,kind='step',goal=None):
        # Same base map as OMR-B, including its common spatial slip update.
        # The projection is NOT the OMR objective and the controllers are independent.
        q=super().message(kind,goal)
        mean,std,lethal,bog=self.belief.cost_maps()
        ps=np.asarray(self.belief.p_soft)
        p=self.profile
        nominal=self.belief.res/float(self.cfg['v_max'])
        c= np.maximum(p['soft_cost']*ps, 20*np.maximum(0,mean/max(nominal,.001)-1)+15*std/np.maximum(mean,.1)+60*bog)
        grid=np.clip(np.rint(np.nan_to_num(c,nan=20,posinf=99)),0,99).astype(np.int8)
        hard=np.asarray(lethal,dtype=bool).copy()
        if p['hard_contact']:hard|=(bog>=.65)
        if p['hard_semantic']:hard|=(ps>=.80)
        grid[hard]=100;q['risk_map']=grid.ravel().tolist();q['map_seq']=self.scans+self.contact_updates+self.patch_updates
        return q
    def counters(self):return {**super().counters(),'common_patch_updates':self.patch_updates}

class SharedPerception:
    def __new__(cls,sim,old_root=None):
        return (Shared if settings()['frontend']=='shared' else Independent)(sim,old_root)
