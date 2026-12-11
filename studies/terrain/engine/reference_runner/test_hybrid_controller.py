#!/usr/bin/env python3
"""No-physics regression checks: hybrid must preserve native decisions, rescue
only chord blocks, respect hard stops and cap local attempts.
"""
import sys,types,math
import numpy as np
from hybrid_pursuit import install,CONTROLLER_ID,MAX_NO_PROGRESS_STEPS

# Test arc equation separately using installed original support.
from improved_pursuit import arcs
p=arcs((0,0,0),[1.],[math.pi/2],1.,.1)
assert np.allclose(p[0,-1],[2/math.pi,2/math.pi],atol=1e-6)

pl=types.ModuleType('omr.planner')
class Native:
    calls=0
    response='normal'
    def __init__(self,lookahead=2.2,v_max=2,w_max=1.3,goal_tol=1.5,a_brake=1.2):
        self.L=lookahead;self.v_max=v_max;self.w_max=w_max;self.goal_tol=goal_tol;self.a_brake=a_brake
        self.idx=0;self.last_stop_reason=None
    def reset(self):self.idx=0;self.last_stop_reason=None
    def step(self,pose,path_xy,belief=None,speed_scale=1.,reverse_ok=False):
        Native.calls+=1
        if self.response=='normal':
            self.last_stop_reason=None;return 1.,.1,self.idx
        if self.response=='hard':
            self.last_stop_reason='lethal_horizon';return 0.,0.,self.idx
        if self.response=='chord':
            self.last_stop_reason='obstacle_chord';return 0.,0.,self.idx
        raise RuntimeError(self.response)
pl.PurePursuit=Native
omr=types.ModuleType('omr');omr.planner=pl;omr.__path__=[]
sys.modules['omr']=omr;sys.modules['omr.planner']=pl
Ctrl=install()
assert pl.PurePursuit.controller_id==CONTROLLER_ID
assert install() is Ctrl
class Belief:
    N=101;res=.5
    def __init__(self):self.mobility_exclusion=np.zeros((101,101),bool)
    def refresh(self):pass
    def xy_to_ij(self,x,y):return int(round(y/self.res))+50,int(round(x/self.res))+50
    def measured_obstacles(self):return np.zeros((101,101),bool)
    def p_lethal_slope(self):return np.zeros((101,101))
path=np.array([[0.,0.],[.5,0.],[1.,0.],[1.,.5],[1.,1.],[1.,1.5],[1.,2.],[2.,2.]])
ctrl=Ctrl();ctrl.reset();belief=Belief()
# Unblocked original controller is *unchanged* and invokes no arc sampling.
Native.response='normal';r=ctrl.step((0.,0.,0.),path,belief)
assert r==(1.,.1,0) and ctrl.report().get('rescue_attempts',0)==0
# Hard physical/map safety stops are NOT bypassed.
Native.response='hard';r=ctrl.step((0.,0.,0.),path,belief)
assert r==(0.,0.,0) and ctrl.last_stop_reason=='lethal_horizon'
# Reverse path preserves original semantics.
Native.response='chord';r=ctrl.step((0.,0.,0.),path,belief,reverse_ok=True)
assert r==(0.,0.,0) and ctrl.last_stop_reason=='obstacle_chord'
# A native chord veto can be rescued with checked local steering.
ctrl.reset();r=ctrl.step((0.,0.,0.),path,belief)
assert (abs(r[0])+abs(r[1]))>0 and ctrl.last_stop_reason is None,r
# If no actual movement/progress occurs, stop trying the local arc and
# pass the native blockage back to the existing supervisor.
for _ in range(MAX_NO_PROGRESS_STEPS+2):
    last=ctrl.step((0.,0.,0.),path,belief)
assert last[:2]==(0.,0.) and ctrl.last_stop_reason=='obstacle_chord',last
assert Ctrl.report()['watchdog_vetoes']>=1
# Reset/replan clears the watchdog for a new committed path.
ctrl.reset();r=ctrl.step((0.,0.,0.),path,belief)
assert (abs(r[0])+abs(r[1]))>0,r
print('PASS: native cruise, hard-stop, reverse semantics, chord-only arc rescue, stagnation veto, reset')
