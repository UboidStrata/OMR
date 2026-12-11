"""Observation-only trigger experiment. Ground truth never enters these functions."""
import copy, math
from collections import deque
import numpy as np

class TriggerStudy:
    def __init__(self, mode):
        self.mode=mode; self.samples=deque(); self.used=False; self.early_used=False; self.trial=None; self.last_probe=-1e6
    def observe(self,t,pose,p,cmd):
        keys=('v','v_wheel','slip','slip_ema','roll','pitch','yaw_rate','slip_age_s')
        valid=all(k in p and math.isfinite(float(p[k])) for k in keys) and bool(p.get('slip_valid')) and 0<=p['slip_age_s']<=.21 and cmd[0]>=.4 and p['v_wheel']>=.4 and abs(cmd[1])<=.75 and abs(p['yaw_rate'])<=.5 and max(abs(p['roll']),abs(p['pitch']))<=math.radians(8)
        if not valid or (self.samples and not 0<t-self.samples[-1][0]<=.21):self.samples.clear()
        if not valid:return dict(valid=False,early=False,stable=False)
        v=float(p['v']); ratio=v/max(float(cmd[0]),.4); slip=float(p['slip_ema']); self.samples.append((float(t),v,ratio,slip,float(cmd[0])))
        while len(self.samples)>1 and t-self.samples[0][0]>.81:self.samples.popleft()
        a=np.asarray(self.samples);ready=len(a)>=6 and a[-1,0]-a[0,0]>=.49
        if not ready:return dict(valid=True,early=False,stable=False,ratio=ratio)
        first=a[:len(a)//2]; last=a[-3:]; drop=float(first[:,2].mean()-last[:,2].mean()); rise=float(last[:,3].mean()-first[:,3].mean()); speed_drop=float(first[:,1].mean()-last[:,1].mean()); steady_cmd=float(np.ptp(a[:,4]))<=.35
        early=steady_cmd and bool(np.all(last[:,2]<.45)) and (drop>=.12 or bool(np.all(last[:,1]<.28))) and slip>=.22
        stable=steady_cmd and bool(np.all(last[:,1]>=.50)) and bool(np.all(last[:,2]>=.38)) and slip<=.60 and float(p['slip'])<=.72 and drop<=.08 and rise<=.07 and speed_drop<=.15
        return dict(valid=True,early=bool(early),stable=bool(stable),ratio=ratio,ratio_drop=drop,slip_rise=rise,speed_drop=speed_drop)
    def reset_motion(self):self.samples.clear();self.trial=None
    def decide(self,t,pose,features,out,probe):
        # One trial per mission, never renew it on a new warning or a recovery.
        due=bool(out['native_due']); request=due and not out['deferred']; reason=out['reason']; event='none'
        if self.trial is not None:
            start,xy,distance=self.trial
            distance+=float(np.linalg.norm(np.asarray(pose[:2])-xy));self.trial=(start,np.asarray(pose[:2],float).copy(),distance)
            if due and reason=='continuation_budget_limit' and features['stable'] and t-start<2.-1e-8 and distance<1.-1e-8:
                return 'delay_active',False,True
            self.trial=None;event='delay_release'
        if self.mode in ('delay','both') and not self.used and request and reason=='continuation_budget_limit' and features['stable']:
            self.used=True;self.trial=(t,np.asarray(pose[:2],float).copy(),0.);return 'delay_start',False,True
        if self.mode in ('early','both') and not self.early_used and features['early'] and not request and probe and probe['admissible']:
            self.early_used=True;return 'early_start',True,False
        return event,False,False

def anchor_probe(m,t,pose,p):
    # Reproduce native start ordering on a COPY, including current remember and avoidance.
    q=copy.copy(m);q.belief=copy.deepcopy(m.belief);q.diagnostic={};q.history=copy.deepcopy(m.history);q.last_time=t;q.remember(t,pose,p);q.avoidance(pose)
    path=q.choose_backtrack(pose);geometry=path is not None and q.geometry_clear(pose,path)
    budget=q.retreats_started<q.value('mobility_max_returns',3)
    return dict(admissible=bool(geometry and budget),anchor_available=path is not None,geometry_clear=bool(geometry),budget_available=bool(budget),distance_m=None if path is None else float(np.linalg.norm(np.diff(path,axis=0),axis=1).sum()),history_samples=len(q.history),firm_samples=sum(x['firm'] for x in q.history),anchor_search=q.diagnostic.get('anchor_search'))
