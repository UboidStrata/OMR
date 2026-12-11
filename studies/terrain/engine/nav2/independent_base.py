"""Independent engineering adapter; no OMR mapping, cost objective or supervisor.
Input: simulator sensor reports, pose, wheel speed and body velocity only.
"""
import math
import numpy as np
from scipy.ndimage import distance_transform_edt, median_filter
N_BEAMS=181; RANGE_MAX=25.
class IndependentGrid:
    def __init__(self,n,res):
        self.n=n; self.res=res
        self.soft=np.zeros((n,n)); self.weight=np.zeros((n,n)); self.contact=np.zeros((n,n))
        self.hsum=np.zeros((n,n)); self.hcount=np.zeros((n,n)); self.obstacles=np.zeros((n,n),bool)
    def indices(self,xy):
        return np.rint(np.asarray(xy)/self.res+(self.n-1)/2).astype(int)
    def semantic(self,iy,ix,label,weight):
        iy,ix,label,weight=map(np.asarray,(iy,ix,label,weight)); ok=(iy>=0)&(iy<self.n)&(ix>=0)&(ix<self.n)&np.isfinite(weight)&(weight>0)&np.isfinite(label)
        iy=iy[ok].astype(int);ix=ix[ok].astype(int); w=weight[ok]
        np.add.at(self.soft,(iy,ix),w*np.clip(label[ok],0,1));np.add.at(self.weight,(iy,ix),w)
    def geometry(self,pts):
        if not len(pts):return
        ij=self.indices(pts[:,:2]);ix,iy=ij.T;ok=(ix>=0)&(ix<self.n)&(iy>=0)&(iy<self.n)
        np.add.at(self.hsum,(iy[ok],ix[ok]),pts[ok,2]);np.add.at(self.hcount,(iy[ok],ix[ok]),1)
        known=self.hcount>0
        if not known.any():return
        h=self.hsum/np.maximum(self.hcount,1); near=distance_transform_edt(~known,return_distances=False,return_indices=True); filled=h[tuple(near)]
        k=max(3,2*int(round(1.5/self.res))+1)
        self.obstacles=(self.hcount>=3)&((h-median_filter(filled,size=k))>.25)
    def update_contact(self,xy,wheel,body):
        if wheel<=.3:return None
        slip=float(np.clip(1-body/wheel,0,1)); ix,iy=self.indices(xy)
        if 0<=ix<self.n and 0<=iy<self.n:
            # Local measured slip only; no inferred forward patch or strategic memory.
            self.contact[iy,ix]=max(self.contact[iy,ix],slip)
        return slip
    def costs(self):
        # Fixed linear semantic cost. Unknown=20, firm=0, soft=85. Local observed slip can raise cost.
        fraction=np.divide(self.soft,self.weight,out=np.zeros_like(self.soft),where=self.weight>0)
        semantic=np.where(self.weight>0,85*fraction,20.)
        cost=np.rint(np.maximum(semantic,95*self.contact)).clip(0,95).astype(np.int8)
        cost[self.obstacles]=100
        return cost

def scan(points,pose,grid):
    result=np.full(N_BEAMS,RANGE_MAX+1.)
    if not len(points):return result.tolist()
    ix,iy=grid.indices(points[:,:2]).T; ok=(ix>=0)&(ix<grid.n)&(iy>=0)&(iy<grid.n); ids=np.flatnonzero(ok);ids=ids[grid.obstacles[iy[ids],ix[ids]]]
    dx,dy=(points[ids,:2]-np.asarray(pose[:2])).T;dist=np.hypot(dx,dy);a=(np.arctan2(dy,dx)-pose[2]+np.pi)%(2*np.pi)-np.pi
    b=np.rint((a+np.pi)*(N_BEAMS-1)/(2*np.pi)).astype(int);ok=(dist>.15)&(dist<RANGE_MAX);np.minimum.at(result,b[ok],dist[ok]);return result.tolist()

class SharedPerception:
    # Legacy interface name retained only to avoid changing the simulation harness.
    def __init__(self,sim,old_root=None):
        self.sim=sim;self.grid=IndependentGrid(sim.t.N,sim.t.res);self.scans=0;self.contact_updates=0;self.semantic_reports=0;self.map_updates=0;self.last_proprio={};self.new_scan()
    def new_scan(self):
        pts,origin=self.sim.lidar();self.last_cloud=np.asarray(pts,dtype=float);self.grid.geometry(self.last_cloud);sem=self.sim.semantic_obs(pts,origin);self.grid.semantic(*sem);self.scans+=1;self.semantic_reports+=len(sem[0]);self.last_scan=scan(self.last_cloud,self.sim.state(),self.grid)
    def step_sensors(self,step_number):
        p=self.sim.proprio() # consumes same noise draws; ignore all computed slip fields
        self.last_proprio={k:float(p[k]) for k in ('v','v_wheel','roll','pitch','yaw_rate','v_lat')}
        if step_number%self.sim.lidar_every==0:self.new_scan()
        vx,_,_=self.sim.body_velocity() # same ideal velocity used internally by OMR's slip sensor
        val=self.grid.update_contact(self.sim.state()[:2],p['v_wheel'],vx)
        if val is not None:self.contact_updates+=1
        self.last_proprio['independent_slip']=val if val is not None else 0.;return self.last_proprio
    def message(self,kind='step',goal=None):
        vx,_,wz=self.sim.body_velocity();g=self.grid;self.map_updates+=1
        result=dict(kind=kind,pose=list(map(float,self.sim.state())),linear=float(vx),angular=float(wz),scan=self.last_scan,map_seq=self.scans+self.contact_updates,lidar_seq=self.scans,sim_t=float(self.sim.time),risk_map=g.costs().ravel().tolist(),cloud=self.last_cloud.tolist(),contact=self.last_proprio)
        if kind=='init':result.update(goal=list(map(float,goal)),size=g.n,resolution=g.res)
        return result
    def counters(self):return dict(lidar_3d_scans=self.scans,semantic_reports=self.semantic_reports,valid_contact_updates=self.contact_updates,terrain_maps_sent=self.map_updates)
