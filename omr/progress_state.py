"""Small applied-command motion window; never reads evaluator failure state."""
from collections import deque
import math
import numpy as np


def route_projection(xy, path, index=0):
    """Local arc coordinate and remaining length, without clamping backsliding."""
    path=np.asarray(path,float)
    if len(path)<2:return 0.,0.
    lengths=np.linalg.norm(np.diff(path,axis=0),axis=1)
    arc=np.r_[0.,np.cumsum(lengths)]
    lo=max(0,index-5);hi=min(len(lengths),index+10)
    delta=path[lo+1:hi+1]-path[lo:hi]
    alpha=np.clip(np.sum((np.asarray(xy)-path[lo:hi])*delta,axis=1)/np.maximum(lengths[lo:hi]**2,1e-12),0.,1.)
    closest=path[lo:hi]+alpha[:,None]*delta
    k=int(np.argmin(np.linalg.norm(closest-xy,axis=1)))
    along=float(arc[lo+k]+alpha[k]*lengths[lo+k])
    return along,float(arc[-1]-along)


class MotionWindow:
    def __init__(self, seconds=2.5):
        self.seconds=seconds;self.samples=deque();self.previous=None

    def update(self, now, pose, proprio, command):
        if self.previous is not None:
            t,old_pose=self.previous;dt=now-t
            if dt>0:
                v=float(command[0]);direction=1. if v>=0 else -1.
                axis=np.array([math.cos(old_pose[2]),math.sin(old_pose[2])])
                advance=float(np.dot(np.asarray(pose[:2])-old_pose[:2],axis))*direction/dt
                speed=float(proprio['v'])*direction
                self.samples.append((now,dt,v,speed,advance))
        self.previous=(now,np.asarray(pose,float).copy())
        while self.samples and now-self.samples[0][0]>self.seconds:self.samples.popleft()

    def summary(self, direction=1, seconds=1.):
        if not self.samples:return dict(eligible_s=0.,speed=0.,advance=0.)
        now=self.samples[-1][0]
        values=[x for x in self.samples if now-x[0]<seconds and x[2]*direction>=.4]
        duration=sum(x[1] for x in values)
        return dict(eligible_s=duration,
                    speed=float(np.median([x[3] for x in values])) if values else 0.,
                    advance=sum(x[1]*x[4] for x in values)/duration if duration else 0.)
