"""Experimental spatial mobility belief. Policy receives only native observations.
The tail of predicted slip is a bogging-risk surrogate, not a calibrated failure probability.
"""
import inspect, textwrap, math
import numpy as np
from scipy.special import ndtr
from scipy.stats import beta

# Fixed conditional soft-ground mixture, deliberately retains a severe tail.
# These are development hypotheses, not a measured soil distribution.
GRID=np.linspace(.01,.99,99)
MASS=.75*beta.pdf(GRID,4,6)+.25*beta.pdf(GRID,9,1.5)
MASS/=MASS.sum()
MU=float(GRID@MASS); SECOND=float((GRID**2)@MASS); TAIL=float(MASS[GRID>.85].sum())


def replace_fn(module,fn,edits,cls=None):
    src=textwrap.dedent(inspect.getsource(inspect.unwrap(fn)))
    for old,new in edits:
        if src.count(old)!=1: raise RuntimeError(f'Native source anchor mismatch: {old}')
        src=src.replace(old,new)
    scope={};exec(compile(src,inspect.getsourcefile(inspect.unwrap(fn)),'exec'),module.__dict__,scope)
    new=scope[fn.__name__]
    if cls is None:setattr(module,fn.__name__,new)
    else:setattr(cls,fn.__name__,new)


def observe(self,x,y,p,t):
    # Use only fresh, eligible forward-motion samples, not simulator terrain truth.
    keys=('v','v_wheel','slip','slip_ema','roll','pitch','yaw_rate','slip_age_s')
    if not all(k in p and math.isfinite(float(p[k])) for k in keys):return
    if not (p.get('slip_valid') and 0<=p['slip_age_s']<=.21 and p['v_wheel']>=.4 and p['v']>=-.03 and abs(p['yaw_rate'])<=.45 and max(abs(p['roll']),abs(p['pitch']))<=math.radians(8)):return
    s=float(np.clip(p['slip_ema'],0,1)); raw=float(np.clip(p['slip'],0,1))
    # Severe degradation can be observed even when the vehicle barely moves.
    if self._local_last is not None:
        lx,ly,lt,ls=self._local_last
        if math.hypot(x-lx,y-ly)<.25 and not (t-lt>=.5 and s>=.65 and s>ls+.04):return
    self._local_last=(x,y,t,s)
    radius=.75;half=(self.N-1)*self.res/2;cx=(x+half)/self.res;cy=(y+half)/self.res
    rc=int(math.ceil(radius/self.res));ix=int(round(cx));iy=int(round(cy));x0=max(0,ix-rc);x1=min(self.N,ix+rc+1);y0=max(0,iy-rc);y1=min(self.N,iy+rc+1)
    yy,xx=np.mgrid[y0:y1,x0:x1];w=np.maximum(0,1-np.hypot(xx-cx,yy-cy)*self.res/radius)
    z=np.s_[y0:y1,x0:x1]
    # Bounded effective evidence: neighbouring ticks are correlated, not independent trials.
    w=np.minimum(w,np.maximum(0,8-self._local_n[z]))
    # A severe observation still updates a previously well-observed cell: replace some old evidence.
    if s>.65:
        forget=np.where(w<=1e-10,np.maximum(0,1-.25*np.maximum(0,1-np.hypot(xx-cx,yy-cy)*self.res/radius)),1.)
        for a in (self._local_n,self._local_sum,self._local_sq,self._local_tail):a[z]*=forget
        w=np.minimum(np.maximum(0,1-np.hypot(xx-cx,yy-cy)*self.res/radius),np.maximum(0,8-self._local_n[z]))
    self._local_n[z]+=w;self._local_sum[z]+=w*s;self._local_sq[z]+=w*(s*s+.10**2)
    self._local_tail[z]+=w*float(ndtr((max(s,raw-.08)-.85)/.10))
    self.invalidate_reads()


def install(mode):
    if mode not in ('prior','local'):raise ValueError(mode)
    from omr import mapping,planner,monitor,runner
    B=mapping.BeliefMap; original=B.__init__
    def init(self,*a,**kw):
        original(self,*a,**kw)
        self._local_n=np.zeros((self.N,self.N));self._local_sum=self._local_n.copy();self._local_sq=self._local_n.copy();self._local_tail=self._local_n.copy();self._local_last=None
        self.mobility_model=mode
    B.__init__=init;B.observe_local_mobility=observe
    @mapping.cached_read
    def local_moments(self):
        ps=self.p_soft; n=self._local_n; prior_n=1.5
        # Prior is unconditional on terrain class; contact estimates are direct slip observations.
        # Low measured slip can lower local predicted slip even while P(soft) remains high.
        mean=(prior_n*ps*MU+self._local_sum)/(prior_n+n)
        second=(prior_n*ps*SECOND+self._local_sq)/(prior_n+n)
        var=np.maximum(.005,second-mean**2)
        tail=np.clip((prior_n*ps*TAIL+self._local_tail)/(prior_n+n),0,1)
        return mean,var,tail
    B.local_moments=local_moments
    @mapping.cached_read
    def expected_slip(self):
        self.refresh();mean,var,_=self.local_moments()
        slope=.6*np.clip((self.slope-12.)/20.,0,1)
        return np.clip(mean+slope,0,.95),var
    B.expected_slip=expected_slip
    replace_fn(mapping,B.cost_maps,[('p_stuck = self.p_soft * self.p_level_above(0.85)','p_stuck = self.local_moments()[2]')],B)
    # The same spatial risk must be used in route search, path scoring and committed-route monitoring.
    replace_fn(planner,planner.evaluate_path,[('stuck_term(belief.p_soft[iy, ix], belief.p_level_above(0.85))','stuck_term(p_stuck[iy, ix], 1.0)')])
    replace_fn(monitor,monitor.AssumptionMonitor.update,[('pl.stuck_term(belief.p_soft[iy, ix], belief.p_level_above(0.85))','pl.stuck_term(p_stuck[iy, ix], 1.0)'),('pl.stuck_term(a.cell_psoft[j0:j1], a.p_level_high)','pl.stuck_term(a.cell_pstuck[j0:j1], 1.0)')],monitor.AssumptionMonitor)
    if mode=='local':
        replace_fn(runner,runner._episode_steps,[('belief.update_proprio(pose[0], pose[1], prop["slip_ema"])','belief.update_proprio(pose[0], pose[1], prop["slip_ema"])\n            belief.observe_local_mobility(pose[0], pose[1], prop, float(sim.time))')])
