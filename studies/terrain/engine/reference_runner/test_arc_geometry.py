#!/usr/bin/env python3
"""No-PyBullet smoke checks for the adaptive-arc geometry code.
These tests do not substitute for the native 5-version pilot.
"""
import math,sys,types
from pathlib import Path
import numpy as np
from improved_pursuit import arcs,install,CONTROLLER_ID

# exact arc geometry tests
p=arcs((0,0,0),[1],[0],1,.1)
assert p.shape==(1,10,2) and abs(p[0,-1,0]-1)<1e-8 and abs(p[0,-1,1])<1e-8
p=arcs((0,0,0),[1],[math.pi/2],1,.1)
assert abs(p[0,-1,0]-2/math.pi)<1e-6 and abs(p[0,-1,1]-2/math.pi)<1e-6

# Mock source interface to exercise install and permissive curving choice.
pl=types.ModuleType('omr.planner')
class Original:
    def __init__(self,lookahead=2.2,v_max=2,w_max=1.3,goal_tol=1.5,a_brake=1.2):
        self.L=lookahead;self.v_max=v_max;self.w_max=w_max;self.goal_tol=goal_tol;self.a_brake=a_brake
        self.idx=0;self.last_stop_reason=None
    def reset(self):self.idx=0;self.last_stop_reason=None
    def step(self,pose,path_xy,belief=None,speed_scale=1.,reverse_ok=False):
        # Represent existing false-negative chord feasibility in a tight curve.
        self.last_stop_reason='obstacle_chord'
        return 0.,0.,self.idx
pl.PurePursuit=Original
omr=types.ModuleType('omr');omr.planner=pl;omr.__path__=[]
sys.modules['omr']=omr;sys.modules['omr.planner']=pl
Ctrl=install()
assert pl.PurePursuit.controller_id==CONTROLLER_ID
class Belief:
    N=101;res=.5
    def __init__(self):
        self.mobility_exclusion=np.zeros((self.N,self.N),bool)
    def refresh(self):pass
    def xy_to_ij(self,x,y):
        return int(round(y/self.res))+50,int(round(x/self.res))+50
    def measured_obstacles(self):return np.zeros((101,101),bool)
    def p_lethal_slope(self):return np.zeros((101,101))
ctrl=Ctrl();ctrl.reset()
path=np.array([[0.,0.],[.5,0.],[1.,0.],[1.,.5],[1.,1.],[1.,1.5],[1.,2.],[2.,2.]])
v,w,idx=ctrl.step((0.,0.,0.),path,Belief())
assert (abs(v)>0 or abs(w)>0) and ctrl.last_stop_reason is None,(v,w,ctrl.last_stop_reason)
# A forward obstacle may block long chords, but a checked turn should not
# command a trajectory through the inflated obstacle.
class ObstacleBelief(Belief):
    def measured_obstacles(self):
        a=np.zeros((101,101),bool)
        iy,ix=self.xy_to_ij(1.75,0)
        a[iy-1:iy+2,ix-1:ix+2]=True
        return a
b=ObstacleBelief();ctrl.reset()
v,w,idx=ctrl.step((0.,0.,0.),path,b)
assert ctrl.last_stop_reason is None,(v,w,ctrl.last_stop_reason)
# Preserve a serious native hard stop; do not create a bypass arc.
old=Original.step
def hard_stop(self,*a,**kw):
    self.last_stop_reason='lethal_horizon'
    return 0.,0.,self.idx
Original.step=hard_stop
ctrl.reset();v,w,idx=ctrl.step((0.,0.,0.),path,b)
assert (v,w,ctrl.last_stop_reason)==(0.,0.,'lethal_horizon')
Original.step=old
print('PASS: arc geometry; collision-checked fallback; preserves native hard stops.')
