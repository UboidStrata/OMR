"""Causal 0.6 s mobility prediction. No terrain truth or future measurements in features."""
import math
from collections import deque
import numpy as np
HORIZON=6
FEATURES=['cmd_v','body_ratio','wheel_ratio','raw_slip','ema_slip','ratio_trend','raw_trend','yaw_abs','pitch_abs','wheel_accel']
class Window:
    def __init__(self): self.rows=deque(maxlen=5)
    def reset(self):self.rows.clear()
    def add(self,t,p,cmd):
        keys=('v','v_wheel','slip','slip_ema','slip_age_s','yaw_rate','pitch','roll')
        ok=(len(cmd)>=2 and all(k in p and math.isfinite(float(p[k])) for k in keys) and p.get('slip_valid',False) and 0<=p['slip_age_s']<=.21 and .4<=cmd[0]<=2.001 and p['v_wheel']>=.4 and abs(cmd[1])<=.45 and abs(p['yaw_rate'])<=.5 and max(abs(p['roll']),abs(p['pitch']))<=math.radians(8))
        if not ok:self.reset();return None
        if self.rows and (not .05<=t-self.rows[-1][0]<=.16 or abs(cmd[0]-self.rows[-1][1])>.12):self.reset()
        self.rows.append((t,float(cmd[0]),float(p['v']),float(p['v_wheel']),float(p['slip']),float(p['slip_ema']),abs(float(p['yaw_rate'])),abs(float(p['pitch']))))
        if len(self.rows)<5:return None
        a=np.asarray(self.rows);dt=a[-1,0]-a[0,0];ratio=np.clip(a[:,2]/a[:,1],-1,2);wheel=a[:,3]/a[:,1]
        return np.array([a[-1,1],ratio.mean(),wheel.mean(),a[:,4].mean(),a[:,5].mean(),(ratio[-2:].mean()-ratio[:2].mean())/dt,(a[-2:,4].mean()-a[:2,4].mean())/dt,a[:,6].mean(),a[:,7].mean(),(a[-1,3]-a[0,3])/dt])

def predict(model,x):
    z=(np.asarray(x)-np.asarray(model['mean']))/np.asarray(model['scale']);return float(1/(1+np.exp(-np.clip(np.dot(z,model['coef'])+model['intercept'],-35,35))))

def fit(X,y):
    from scipy.optimize import minimize
    X=np.asarray(X,float);y=np.asarray(y,float);mu=X.mean(0);sd=np.maximum(X.std(0),1e-5);Z=(X-mu)/sd
    def objective(w):
        a=Z@w[:-1]+w[-1];pr=1/(1+np.exp(-np.clip(a,-35,35)));loss=np.mean(np.logaddexp(0,a)-y*a)+.01*np.sum(w[:-1]**2);grad=np.r_[Z.T@(pr-y)/len(y)+.02*w[:-1],np.mean(pr-y)];return loss,grad
    res=minimize(objective,np.zeros(X.shape[1]+1),jac=True,method='L-BFGS-B');assert res.success,res.message
    return dict(features=FEATURES,mean=mu.tolist(),scale=sd.tolist(),coef=res.x[:-1].tolist(),intercept=float(res.x[-1]),horizon_s=.6)

def metrics(y,p,threshold):
    y=np.asarray(y,bool);p=np.asarray(p);hit=p>=threshold
    return dict(n=len(y),positive=int(y.sum()),negative=int((~y).sum()),recall=float(hit[y].mean()) if y.any() else None,fpr=float(hit[~y].mean()) if (~y).any() else None,brier=float(np.mean((p-y)**2)))

def examples(rows):
    """Each row observes previous command, before applying next command. Exclude
    windows containing future command changes; this is a held-command forecast."""
    win=Window();out=[]
    for i,r in enumerate(rows):
        x=win.add(r['t'],r['p'],r['previous']);future=rows[i+1:i+1+HORIZON]
        if x is None or len(future)!=HORIZON:continue
        cmd=r['previous'][0]
        if any(abs(q['previous'][0]-cmd)>.05 or abs(q['previous'][1])>.45 for q in future):continue
        target=float(np.mean([q['p']['v']/cmd for q in future]));out.append(dict(t=r['t'],x=x.tolist(),y=int(target<.5),future_ratio=target,persistence=float(x[1]<.5),soft_truth=r['soft_truth']))
    return out
