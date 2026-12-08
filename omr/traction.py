"""Experimental reversible traction inference, with explicit hypothesis provenance.

These are lightweight research filters, not calibrated desert terramechanics.
Histogram inference uses tempered likelihoods in log space; the Beta contender
uses discounted pseudo-counts and log-odds uses bounded sensor likelihood ratios.
Only independent support is discounted. Unseen ground never becomes measured
firm ground through aging. See docs/STACK_EXPERIMENTS.md for assumptions.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math

import numpy as np
from scipy.special import expit, logit, logsumexp
from scipy.stats import beta


@dataclass
class PatchHypothesis:
    source: str
    time_s: float
    pose: tuple
    bounds: tuple
    support: np.ndarray
    target: str = "soft"


class Hypotheses:
    """Bounded episode memory; individual assumptions can be contradicted locally."""

    def __init__(self, n, res, cfg):
        self.n, self.res, self.cfg = n, res, cfg
        self.patches = []
        self.events = deque(maxlen=128)
        self.now = 0.
        self.retractions = self.created = self.dropped = 0
        self._grid = None; self._target_grids={}
        self.version = 0
        self.changed_cells=0;self.retracted_mass=0.
        self._target_grids={}

    def advance(self, now):
        if now < self.now:
            raise ValueError("Hypothesis clock moved backwards")
        dt = now - self.now
        self.now = now
        if dt and self.patches:
            decay = 2. ** (-dt / self.cfg.get("hypothesis_half_life_s", 20.))
            for patch in self.patches:
                patch.support *= decay
            self.patches = [p for p in self.patches if p.support.max() > 1e-4]
            self._grid = None; self._target_grids={}
            self.version += 1

    def add(self, pose, *, source="mobility", forward=6., lateral=3., rear=.5, strength=None,target="soft"):
        if target not in ("soft","severe"):raise ValueError("Unknown hypothesis target")
        strength = self.cfg.get("hypothesis_strength", 2.) if strength is None else strength
        if strength <= 0 or forward <= 0 or lateral <= 0:
            return
        # A repeated trigger at the same contact is not independent evidence.
        for p in self.patches:
            angle = (p.pose[2] - pose[2] + math.pi) % (2 * math.pi) - math.pi
            if p.source == source and p.target==target and self.now-p.time_s < 2. and np.linalg.norm(np.subtract(p.pose[:2],pose[:2])) < 1. and abs(angle) < .5:
                return
        half = (self.n-1)*self.res/2
        radius = max(forward, lateral) + self.res
        x0 = max(0, int(math.floor((pose[0]-radius+half)/self.res)))
        x1 = min(self.n, int(math.ceil((pose[0]+radius+half)/self.res))+1)
        y0 = max(0, int(math.floor((pose[1]-radius+half)/self.res)))
        y1 = min(self.n, int(math.ceil((pose[1]+radius+half)/self.res))+1)
        if x0 >= x1 or y0 >= y1:
            return
        yy, xx = np.mgrid[y0:y1,x0:x1]
        dx, dy = xx*self.res-half-pose[0], yy*self.res-half-pose[1]
        c, s = math.cos(pose[2]), math.sin(pose[2])
        along, across = dx*c+dy*s, -dx*s+dy*c
        r2 = (along/forward)**2+(across/lateral)**2
        support = strength*np.exp(-2*r2)*(r2 <= 1)*(along >= -rear)
        if not support.any():
            return
        self.patches.append(PatchHypothesis(source,self.now,tuple(pose),(y0,y1,x0,x1),support,target))
        self.created += 1
        self.events.append(dict(t=self.now,kind="hypothesis_added",source=source,target=target,pose=list(pose),
                                forward_m=forward,lateral_m=lateral,rear_m=rear,strength=float(strength)))
        if len(self.patches) > 32:
            self.patches.pop(min(range(len(self.patches)),key=lambda i:float(self.patches[i].support.max())))
            self.dropped += 1
        self._grid = None; self._target_grids={}
        self.version += 1

    def contradict(self, iy, ix, firm_support):
        """Only traction/class observations retract support; clear LiDAR is insufficient."""
        iy, ix, weights = np.broadcast_arrays(iy,ix,firm_support)
        changed = False
        for patch in self.patches:
            y0,y1,x0,x1 = patch.bounds
            valid = (iy>=y0)&(iy<y1)&(ix>=x0)&(ix<x1)&(weights>0)
            if valid.any():
                # Products at repeated indices, rather than fancy-index assignment.
                yy,xx=iy[valid]-y0,ix[valid]-x0
                keys=np.unique(yy*patch.support.shape[1]+xx)
                before=patch.support.ravel()[keys].copy()
                np.multiply.at(patch.support,(yy,xx),np.exp(-weights[valid]))
                decrease=before-patch.support.ravel()[keys]
                count=int(np.count_nonzero(decrease>1e-12))
                self.changed_cells+=count
                self.retracted_mass+=float(decrease.sum())
                changed=changed or bool(count)
        if changed:
            self.retractions += 1
            self._grid = None; self._target_grids={}
            self.version += 1

    def grid(self,target=None):
        if target is not None:
            if target not in self._target_grids:
                fused=np.zeros((self.n,self.n))
                for p in self.patches:
                    if p.target!=target:continue
                    y0,y1,x0,x1=p.bounds
                    np.maximum(fused[y0:y1,x0:x1],p.support,out=fused[y0:y1,x0:x1])
                self._target_grids[target]=fused
            return self._target_grids[target]
        if self._grid is None:
            self._grid = np.zeros((self.n,self.n))
            for p in self.patches:
                y0,y1,x0,x1 = p.bounds
                # Overlapping assumptions do not multiply one observation's influence.
                np.maximum(self._grid[y0:y1,x0:x1],p.support,out=self._grid[y0:y1,x0:x1])
        return self._grid

    def snapshot(self):
        return dict(active=len(self.patches),created=self.created,retractions=self.retractions,
                    dropped=self.dropped,changed_cells=self.changed_cells,retracted_mass=self.retracted_mass,
                    max_support=float(self.grid().max()),
                    inferred_cells=int(np.count_nonzero(self.grid()>.1)),
                    last_added=None if not self.events else dict(self.events[-1]))


class AdaptiveEvidence:
    """Local posterior over slip-equivalent severity, conditional on qualified motion.

    False-positive/negative appearance likelihoods follow the simulator's stated
    range model, never its hidden terrain labels. The likelihood and forgetting
    settings remain calibration assumptions. No neural EVORA reproduction is
    implied by using a discrete traction distribution.
    """

    def __init__(self, n, res, cfg, a_soft, a_firm, prior_soft, prior_level):
        self.n,self.res,self.cfg = n,res,cfg
        self.mode = cfg["evidence_mode"]
        self.a,self.b = a_soft,a_firm
        self.a0,self.b0 = float(a_soft[0,0]),float(a_firm[0,0])
        self.p0 = prior_soft
        self.grid = np.linspace(0.,.98,cfg.get("traction_bins",31))
        soft = beta.pdf(np.clip(self.grid,.001,.999),3*prior_level,3*(1-prior_level))
        soft /= soft.sum()
        firm = np.exp(-.5*((self.grid-.02)/.04)**2); firm /= firm.sum()
        prior = (1-prior_soft)*firm+prior_soft*soft if self.mode=="histogram" else soft
        self.log_prior = np.log(np.maximum(prior,1e-12)); self.log_prior -= logsumexp(self.log_prior)
        self.log_q = np.broadcast_to(self.log_prior,(n,n,len(self.grid))).copy()
        self.log_odds = np.full((n,n),logit(prior_soft))
        self.last_semantic = np.full((n,n),-np.inf)
        self.last_contact = np.full((n,n),-np.inf)
        self.negative_support=np.zeros((n,n))
        self.now = None
        self.synthetic_time = 0.
        self.context = {}
        self.updates = self.rejected_contact = 0
        self.version = 0
        self._distribution_cache = None
        self._distribution_token = None

    def begin(self, now, proprio=None):
        if self.now is not None and now < self.now:
            raise ValueError("Evidence clock moved backwards")
        self.now = now
        self.context = proprio or {}

    def _weight(self, iy, ix, weight, stamps, now):
        if now is None:
            now = self.now
        if now is None:
            self.synthetic_time += self.cfg.get("evidence_correlation_s",1.)
            now = self.synthetic_time
        dt = np.maximum(0.,now-stamps[iy,ix])
        independent = -np.expm1(-dt/self.cfg.get("evidence_correlation_s",1.))
        weights = np.asarray(weight,float)*independent
        stamps[iy,ix] = now
        return weights

    def _class_update(self, iy, ix, label, weights, likelihood_ratio):
        if np.any(weights>0):self.version += 1
        rho = np.exp(-weights/self.cfg.get("evidence_memory",20.))
        self.a[iy,ix] = self.a0+rho*(self.a[iy,ix]-self.a0)+weights*label
        self.b[iy,ix] = self.b0+rho*(self.b[iy,ix]-self.b0)+weights*(1-label)
        bound = self.cfg.get("evidence_log_odds_bound",5.)
        self.log_odds[iy,ix] = np.clip(logit(self.p0)+rho*(self.log_odds[iy,ix]-logit(self.p0))+
                                       weights*likelihood_ratio,-bound,bound)

    def _distribution_update(self, iy, ix, weights, log_likelihood):
        if np.any(weights>0):self.version += 1
        rho = np.exp(-weights/self.cfg.get("evidence_memory",20.))[:,None]
        value = self.log_prior+rho*(self.log_q[iy,ix]-self.log_prior)+weights[:,None]*log_likelihood
        self.log_q[iy,ix] = value-logsumexp(value,axis=-1,keepdims=True)
        self.updates += int(np.count_nonzero(weights))

    def semantic(self, iy, ix, label, weights, *, origin=None, now=None):
        # Collapse duplicate reports to one weighted report per cell per frame.
        iy,ix,label,weights = map(np.asarray,(iy,ix,label,weights))
        if not len(iy):
            return iy,ix,weights
        keys, inv = np.unique(iy*self.n+ix,return_inverse=True)
        sums = np.bincount(inv,weights=weights)
        labels = np.bincount(inv,weights=weights*label)/np.maximum(sums,1e-12)
        w = np.zeros(len(keys)); np.maximum.at(w,inv,weights)
        iy,ix = keys//self.n,keys%self.n
        w = self._weight(iy,ix,w,self.last_semantic,now)
        if origin is None:
            tp = np.full(len(keys),.8)
        else:
            half = (self.n-1)*self.res/2
            r = np.hypot(ix*self.res-half-origin[0],iy*self.res-half-origin[1])
            tp = .92-.72*np.clip((r-3.)/10.,0,1)
        cap=self.cfg.get("semantic_negative_cap",0.)
        if cap:
            negative=w*(1-labels)
            allowed=np.minimum(negative,np.maximum(0.,cap-self.negative_support[iy,ix]))
            self.negative_support[iy,ix]+=allowed
            w=w*labels+allowed
        fp = .08
        ls = labels*np.log(tp)+(1-labels)*np.log1p(-tp)
        lf = labels*math.log(fp)+(1-labels)*math.log1p(-fp)
        self._class_update(iy,ix,labels,w,ls-lf)
        if self.mode=="histogram":
            likelihood = np.where(self.grid[None,:]>.35,ls[:,None],lf[:,None])
            self._distribution_update(iy,ix,w,likelihood)
        return iy,ix,w*(1-labels)*.1

    def contact_qualified(self):
        p = self.context
        tilt = math.degrees(max(abs(p.get("roll",0.)),abs(p.get("pitch",0.))))
        if self.cfg.get("contact_model")=="command_aware" and abs(p.get("command_w",0.))>.25:
            return False
        return (abs(p.get("yaw_rate",0.)) <= self.cfg.get("contact_max_yaw_rate",.35)
                and tilt <= self.cfg.get("contact_max_tilt_deg",12.))

    def contact(self, iy, ix, slip, weights, *, now=None):
        if not self.contact_qualified():
            self.rejected_contact += 1
            return np.zeros_like(weights)
        w = self._weight(iy,ix,weights,self.last_contact,now)
        label = float(slip>self.cfg.get("slip_label_threshold",.25))
        if self.cfg.get("contact_model")=="command_aware":
            p=self.context;wheel=abs(float(p.get("v_wheel",0.)));speed=max(0.,float(p.get("v",0.)))
            if not p.get("slip_valid",wheel>.25) or wheel<=.3:
                self.rejected_contact+=1
                return np.zeros_like(w)
            vmax=self.cfg.get("v_max",2.)
            predicted=np.minimum(wheel,vmax*(1-self.grid))
            sigma=self.cfg.get("traction_sigma",.12)*vmax
            likelihood=np.log(.95*np.exp(-.5*((predicted-speed)/sigma)**2)+.05)
            self._distribution_update(iy,ix,w,np.broadcast_to(likelihood,(len(w),len(self.grid))))
            saturated=slip>self.cfg.get("slip_label_threshold",.25)
            severity=1-speed/vmax if saturated else 0.
            class_weight=w if saturated or wheel>=.8*vmax else np.zeros_like(w)
            label=float(severity>.25) if saturated else 0.
            self._class_update(iy,ix,label,class_weight,np.full_like(w,2. if label else -2.))
            return class_weight*(1-label)
        self._class_update(iy,ix,label,w,np.full_like(w,2. if label else -2.))
        sigma = self.cfg.get("traction_sigma",.12)
        # A small outlier component prevents one collision or bad speed sample
        # from assigning a permanently impossible probability to other severities.
        gaussian = np.exp(-.5*((self.grid-slip)/sigma)**2)
        likelihood = np.log(.95*gaussian+.05)
        self._distribution_update(iy,ix,w,np.broadcast_to(likelihood,(len(w),len(self.grid))))
        return w*(1-label)

    def distribution(self, hypothesis=None, *, hypothesis_version=None,severe_hypothesis=None):
        token=(self.version,hypothesis_version)
        cacheable=(hypothesis is None and severe_hypothesis is None) or hypothesis_version is not None
        if cacheable and token==self._distribution_token and self._distribution_cache is not None:
            return self._distribution_cache
        q = np.exp(self.log_q)
        h = 0. if hypothesis is None else hypothesis
        if self.mode=="histogram":
            if np.any(h):
                # Binary soft/firm tilting has an exact inexpensive normalizer;
                # avoid another full logsumexp over the entire local map.
                soft=self.grid>.35
                prior_mass=q[...,soft].sum(axis=-1)
                factor=np.exp(np.minimum(h,80.))
                normalizer=1+prior_mass*(factor-1)
                q[...,soft]*=factor[...,None]
                q/=normalizer[...,None]
            if severe_hypothesis is not None and np.any(severe_hypothesis):
                severe=self.grid>.75
                factor=np.exp(np.minimum(severe_hypothesis,80.))
                normalizer=1+q[...,severe].sum(axis=-1)*(factor-1)
                q[...,severe]*=factor[...,None]
                q/=normalizer[...,None]
        else:
            if self.mode=="log_odds":
                p = expit(self.log_odds+h)
            else:
                p = expit(logit(np.clip(self.a/(self.a+self.b),1e-9,1-1e-9))+h)
            q*=p[...,None]
            q[...,0] += 1-p
        q.setflags(write=False)
        if cacheable:
            self._distribution_token=token
            self._distribution_cache=q
        return q

    def snapshot(self):
        return dict(mode=self.mode,updates=self.updates,rejected_contact=self.rejected_contact,
                    effective_support_max=float(np.max(self.a+self.b-self.a0-self.b0)),
                    hypothesis_is_measurement=False)
