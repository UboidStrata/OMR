"""Opt-in regulated tracking and sampling control for the native skid-steer stack.

Inspired by Nav2 RPP/MPPI architecture; this is an independent small NumPy
implementation, not a ROS plugin or a reproduction of Nav2 performance. All
selected controls, including weighted MPPI averages, pass the same footprint
validator. Predicted motion is kinematic: native qualification remains required.
"""
from __future__ import annotations

import math
import numpy as np
from .instrumentation import timed


def wrap(value):
    return (value+np.pi)%(2*np.pi)-np.pi


class FootprintValidator:
    """Conservative raster footprint and sub-cell motion sampling.

    Cell-square projections cover discretization at the footprint boundary.
    This 2-D check is not a terrain-contact, rollover, or traction certificate.
    """

    def __init__(self, belief, cfg, *, include_exclusion=True):
        self.belief,self.cfg = belief,cfg
        self.include_exclusion = include_exclusion
        margin = cfg.get("footprint_margin_m",.08)
        self.half_length = cfg.get("footprint_length_m",1.2)/2+margin
        self.half_width = cfg.get("footprint_width_m",.85)/2+margin
        radius=int(math.ceil(math.hypot(self.half_length,self.half_width)/belief.res))+1
        axis=np.arange(-radius,radius+1)
        self.offsets=np.stack(np.meshgrid(axis,axis),-1).reshape(-1,2)
        self.refresh()

    def refresh(self):
        b = self.belief
        layered=b.cfg.get("route_contract")=="layered"
        raw = (((b.p_geometry_slope()>=.5)|(b.p_lethal_slope()>=.5)) if layered else (b.p_lethal_slope()>.5))|b.measured_obstacles()
        if self.cfg.get("geometry_contract",False):
            raw=(b.p_geometry_slope()>=.5)|(b.p_lethal_slope()>=.5)|b.measured_obstacles()
        # Layered exclusion is screened on the centerline. A rear bumper may
        # overlap the occupied cell during departure; geometry is never exempt.
        if self.include_exclusion and not layered:
            raw |= b.mobility_exclusion
        self.blocked = raw
        self.observed = (b.n_obs>0)|(b.slope_conf>.3)

    def _indices(self, poses):
        angle = poses[...,2,None]
        half = (self.belief.N-1)*self.belief.res/2
        center=np.rint(np.clip(np.nan_to_num((poses[...,:2]+half)/self.belief.res,nan=-1.),-1,self.belief.N)).astype(int)
        cells=center[...,None,:]+self.offsets
        dx=cells[...,0]*self.belief.res-half-poses[...,0,None]
        dy=cells[...,1]*self.belief.res-half-poses[...,1,None]
        c,s=np.cos(angle),np.sin(angle)
        # Necessary rectangle-square overlap tests on the body axes. These
        # include all intersecting cells without an extra whole-cell dilation.
        pad=.5*self.belief.res*(np.abs(c)+np.abs(s))
        inside=(np.abs(dx*c+dy*s)<=self.half_length+pad)&(np.abs(-dx*s+dy*c)<=self.half_width+pad)
        inside &= (np.abs(dx)<=self.half_length*np.abs(c)+self.half_width*np.abs(s)+self.belief.res/2)
        inside &= (np.abs(dy)<=self.half_length*np.abs(s)+self.half_width*np.abs(c)+self.belief.res/2)
        outside=((cells<0)|(cells>=self.belief.N)).any(axis=-1)
        ix=np.clip(cells[...,0],0,self.belief.N-1)
        iy=np.clip(cells[...,1],0,self.belief.N-1)
        return iy,ix,outside,inside

    @timed("tracker.footprint_check")
    def valid(self, poses, *, observed_rotation=False, allow_nearfield_prior=False):
        """Return one validity value per trajectory, accepting shape (K,T,3)."""
        poses = np.asarray(poses,float)
        if poses.ndim==2:
            poses = poses[None]
        iy,ix,outside,inside = self._indices(poses)
        collision = (self.blocked[iy,ix]|outside)&inside
        result = ~collision.any(axis=(-1,-2))&np.isfinite(poses).all(axis=(-1,-2))
        half=(self.belief.N-1)*self.belief.res/2
        result &= (np.abs(poses[...,:2])<=half).all(axis=(-1,-2))
        if observed_rotation:
            # Occupying the initial footprint does not verify arbitrary new
            # ground swept while turning. Initial cells alone get an exception.
            initial = np.zeros_like(self.observed)
            initial[iy[0,0,inside[0,0]],ix[0,0,inside[0,0]]] = True
            unknown = ~self.observed[iy,ix]&~initial[iy,ix]&inside
            if allow_nearfield_prior:
                # Explicitly retain the reference stack's 1.6 m near-field
                # geometry prior; this is not newly measured free space.
                coords=np.arange(self.belief.N)*self.belief.res-half
                xx,yy=np.meshgrid(coords,coords)
                local=(xx-poses[0,0,0])**2+(yy-poses[0,0,1])**2<=1.6**2
                local &= self.belief.p_lethal_slope()<.3
                unknown &= ~local[iy,ix]
            result &= ~unknown.any(axis=(-1,-2))
        return result

    def clearance(self, pose, *, radius=3.):
        """Exact rectangle-to-square distance to nearby raw cells, in metres.

        Used only to rank short escape primitives. Infinity means no raw cell
        within the search window, not a globally verified free corridor.
        """
        pose=np.asarray(pose,float)
        if not self.valid(pose[None])[0]:return 0.
        b=self.belief;half=(b.N-1)*b.res/2
        cy,cx=b.xy_to_ij(*pose[:2]);n=int(math.ceil(radius/b.res))
        y0,y1=max(0,cy-n),min(b.N,cy+n+1)
        x0,x1=max(0,cx-n),min(b.N,cx+n+1)
        cells=np.argwhere(self.blocked[y0:y1,x0:x1])
        if not len(cells):return math.inf
        centers=(cells[:,::-1]+[x0,y0])*b.res-half
        corners=np.array([[-1,-1],[1,-1],[1,1],[-1,1]],float)
        squares=centers[:,None,:]+corners*b.res/2
        c,s=math.cos(pose[2]),math.sin(pose[2])
        body=(corners*[self.half_length,self.half_width])@np.array([[c,s],[-s,c]])+pose[:2]
        def point_segments(points, starts, ends):
            delta=ends-starts
            t=np.clip(np.sum((points-starts)*delta,axis=-1)/np.sum(delta*delta,axis=-1),0,1)
            return np.linalg.norm(points-starts-t[...,None]*delta,axis=-1)
        body_to_square=point_segments(body[None,:,None,:],squares[:,None,:,:],np.roll(squares,-1,axis=1)[:,None,:,:])
        square_to_body=point_segments(squares[:,:,None,:],body[None,None,:,:],np.roll(body,-1,axis=0)[None,None,:,:])
        return float(min(body_to_square.min(),square_to_body.min()))

    @timed("tracker.rollout")
    def rollout(self, pose, controls, dt, *, linear_gain=None, angular_gain=1.):
        controls = np.asarray(controls,float)
        if controls.ndim==2:
            controls = controls[None]
        k,t,_ = controls.shape
        radius = math.hypot(self.half_length,self.half_width)
        gain_bound=1. if linear_gain is None else max(1.,float(np.max(np.abs(linear_gain))))
        displacement = (float(np.max(abs(controls[...,0])))*gain_bound+
                        float(np.max(abs(controls[...,1])))*abs(angular_gain)*radius)*dt
        spacing=min(.4*self.belief.res,.05) if self.cfg.get("geometry_contract",False) else .4*self.belief.res
        substeps = max(1,int(math.ceil(displacement/spacing)))
        states = np.empty((k,t*substeps+1,3)); states[:,0] = pose
        step = dt/substeps
        j = 0
        for v,w in controls.transpose(1,2,0):
            for _ in range(substeps):
                previous = states[:,j]; j += 1
                gain=1.
                if linear_gain is not None:
                    half=(self.belief.N-1)*self.belief.res/2
                    ix=np.clip(np.rint((previous[:,0]+half)/self.belief.res).astype(int),0,self.belief.N-1)
                    iy=np.clip(np.rint((previous[:,1]+half)/self.belief.res).astype(int),0,self.belief.N-1)
                    gain=linear_gain[iy,ix]
                omega=w*angular_gain
                theta = previous[:,2]+omega*step/2
                states[:,j,0] = previous[:,0]+v*gain*np.cos(theta)*step
                states[:,j,1] = previous[:,1]+v*gain*np.sin(theta)*step
                states[:,j,2] = previous[:,2]+omega*step
        return states


class RegulatedTracker:
    name="regulated"
    def __init__(self, belief, cfg):
        self.belief,self.cfg = belief,cfg
        self.validator = FootprintValidator(belief,dict(cfg,footprint_margin_m=0.) if cfg.get("geometry_contract",False) else cfg)
        self.v_max,self.w_max = cfg.get("v_max",2.),cfg.get("tracker_w_max",1.3)
        self.dt = .1
        self.previous = np.zeros(2)
        self.proprio = {}
        self.idx = 0
        self.progress = 0.
        self.last_pose = None
        self.last_stop_reason = None
        self.diagnostic = {}
        self.time_s = 0.
        self.probe_position = None
        self.probes = 0
        self.probe_until = self.next_probe = -np.inf
        self.speed_cap = self.v_max

    def observe(self, proprio, previous_command, dt, time_s=None):
        self.proprio = proprio
        self.previous = np.asarray(previous_command,float)
        self.dt = dt
        self.time_s = self.time_s+dt if time_s is None else time_s

    def reset(self):
        self.idx,self.progress,self.last_pose = 0,0.,None
        self.last_stop_reason = None

    def _target(self, pose, path):
        cumulative = np.r_[0.,np.cumsum(np.linalg.norm(np.diff(path,axis=0),axis=1))]
        moved = 0. if self.last_pose is None else float(np.linalg.norm(np.subtract(pose[:2],self.last_pose[:2])))
        allowed = self.progress+max(.75,2*moved)
        stop = max(self.idx+1,int(np.searchsorted(cumulative,allowed,side="right")))
        stop = min(stop,len(path))
        distances = np.linalg.norm(path[self.idx:stop]-pose[:2],axis=1)
        self.idx += int(np.argmin(distances))
        self.progress = max(self.progress,float(cumulative[self.idx]))
        self.last_pose = tuple(pose)
        look = np.clip(.6+.8*abs(self.previous[0]),.5,self.cfg.get("tracker_lookahead_m",2.2))
        along = min(cumulative[-1],self.progress+look)
        target = np.array([np.interp(along,cumulative,path[:,j]) for j in (0,1)])
        return target,float(distances.min()),look

    def _nominal(self, pose, path, speed_scale, reverse_ok):
        target,deviation,look = self._target(pose,path)
        error = float(wrap(math.atan2(*(target-np.asarray(pose[:2]))[::-1])-pose[2]))
        reverse = reverse_ok and abs(error)>math.pi/2
        heading_error = float(wrap(error-math.pi)) if reverse else error
        if deviation>2.:
            return np.zeros(2),target,"path_deviation"
        if abs(heading_error)>.9:
            return np.array([0.,np.clip(2*heading_error,-self.w_max,self.w_max)]),target,None
        distance = max(.3,float(np.linalg.norm(target-pose[:2])))
        curvature = 2*math.sin(error)/distance
        v = min(self.v_max*speed_scale,math.sqrt(.6/max(abs(curvature),1e-6)))
        d_unknown,d_lethal = self.belief.horizon_along(path[self.idx:])
        # Unknown terrain permits low-speed sensing, never fast blind motion.
        v = min(v,max(.15,.5*(d_unknown-1.5)))
        v = min(v,math.sqrt(2*self.cfg.get("tracker_a_brake",1.2)*max(0.,d_lethal-1.)) )
        local,_ = self.belief.expected_slip()
        y,x = self.belief.xy_to_ij(*target)
        v *= max(.2,1-float(local[y,x]))
        v = min(v,max(.1,float(np.linalg.norm(path[-1]-pose[:2]))))
        v = -v if reverse else v
        return np.array([v,np.clip(v*curvature,-self.w_max,self.w_max)]),target,None

    def _constrain(self, controls, reverse_ok):
        controls = np.asarray(controls,float).copy()
        if controls.ndim==2:
            controls = controls[None]
        previous = np.broadcast_to(self.previous,(len(controls),2)).copy()
        delta = np.array([self.cfg.get("controller_accel",.8),self.cfg.get("controller_angular_accel",1.5)])*self.dt
        for t in range(controls.shape[1]):
            controls[:,t] = np.clip(controls[:,t],previous-delta,previous+delta)
            lower = -.6 if reverse_ok else np.minimum(0.,previous[:,0]+delta[0])
            upper = np.maximum(self.speed_cap,previous[:,0]-delta[0])
            controls[:,t,0] = np.clip(controls[:,t,0],lower,upper)
            controls[:,t,1] = np.clip(controls[:,t,1],-self.w_max,self.w_max)
            previous = controls[:,t]
        return controls

    def sensing_turn(self, pose):
        """Bounded active sensing on verified geometry; never a blind reverse."""
        self.diagnostic=dict(controller="observation_turn",active=False,probe=self.probes,final_trajectory_checked=False)
        limit=self.cfg.get("hold_observation_turns",0)
        if not limit:
            return 0.,0.
        if self.probe_position is None or np.linalg.norm(np.subtract(pose[:2],self.probe_position))>=1.:
            self.probe_position=tuple(pose[:2]);self.probes=0;self.next_probe=self.time_s+1.
        if abs(self.previous[0])>=.05 or abs(self.proprio.get("v",0.))>=.1:
            return 0.,0.  # Settle before spending a sensing-turn attempt.
        if self.time_s>=self.probe_until:
            if self.probes>=limit or self.time_s<self.next_probe:
                return 0.,0.
            self.probes+=1;self.probe_until=self.time_s+1.2;self.next_probe=self.probe_until+2.
        self.validator.refresh()
        desired=np.array([0.,.35 if self.probes%2 else -.35])
        controls=self._constrain(np.repeat(desired[None,None,:],10,axis=1),False)
        _,valid=self._validate(pose,controls,strict_rotation=True)
        self.diagnostic=dict(controller="observation_turn",active=True,probe=self.probes,valid=bool(valid[0]),final_trajectory_checked=bool(valid[0]))
        return tuple(map(float,controls[0,0])) if valid[0] else (0.,0.)

    def _braking_tail(self, controls):
        """Append a checked deceleration tail; do not stop at the horizon boundary."""
        tail = []
        last = controls[:,-1].copy()
        delta = np.array([self.cfg.get("tracker_a_brake",1.2),self.cfg.get("controller_angular_accel",1.5)])*self.dt
        for _ in range(int(np.ceil(np.max(np.abs(last)/delta)))+1):
            last = np.sign(last)*np.maximum(0.,np.abs(last)-delta)
            tail.append(last.copy())
        return np.concatenate([controls,np.stack(tail,axis=1)],axis=1)

    def _validate(self, pose, sequences, *, strict_rotation=False):
        controls=self._braking_tail(sequences)
        nominal = self.validator.rollout(pose,controls,self.dt)
        valid = self.validator.valid(nominal,observed_rotation=strict_rotation)
        states=nominal
        if getattr(self.belief,"adaptive",None) is not None:
            slip,_=self.belief.expected_slip()
            angular_gain=1.
            if abs(self.previous[1])>.2:
                angular_gain=float(np.clip(self.proprio.get("yaw_rate",self.previous[1])/self.previous[1],.3,1.2))
            states=self.validator.rollout(pose,controls,self.dt,linear_gain=np.clip(1-slip,.05,1.),angular_gain=angular_gain)
            valid &= self.validator.valid(states,observed_rotation=strict_rotation)
        stationary_turn = (np.max(abs(sequences[...,0]),axis=1)<.1)&(np.max(abs(sequences[...,1]),axis=1)>.1)
        if stationary_turn.any():
            tilt=math.degrees(max(abs(self.proprio.get("roll",0.)),abs(self.proprio.get("pitch",0.))))
            allow_prior=(not strict_rotation and self.cfg.get("turn_unknown_policy")=="nearfield_prior" and tilt<8.)
            valid[stationary_turn] &= self.validator.valid(states[stationary_turn],observed_rotation=True,allow_nearfield_prior=allow_prior)
        # The stopping tail is a safety contingency, not intended progress.
        # Optimize at the actual MPC horizon while validating the entire tail.
        substeps=(states.shape[1]-1)//controls.shape[1]
        return states[:,:sequences.shape[1]*substeps+1],valid

    def command_safe(self, pose, command):
        """Check an executive override for this reaction step plus stopping.

        A new optimization follows next tick. This does not certify unmodeled
        actuator lag, terrain deformation, or rollover dynamics.
        """
        self.validator.refresh()
        _,valid=self._validate(pose,np.asarray(command,float)[None,None,:])
        self.diagnostic["executive_override_checked"]=True
        self.diagnostic["executive_override_valid"]=bool(valid[0])
        return bool(valid[0])

    @timed("tracker.trajectory_cost")
    def _score(self, states, controls, path, target):
        # Path attraction permits local detours instead of treating the route
        # centreline as a hard constraint. Stop/brake costs use actual distance.
        b=self.belief
        half=(b.N-1)*b.res/2
        iy=np.clip(np.rint((states[...,1]+half)/b.res).astype(int),0,b.N-1)
        ix=np.clip(np.rint((states[...,0]+half)/b.res).astype(int),0,b.N-1)
        mean,std,_,risk=b.cost_maps()
        from .risk import exposure_per_cell
        if self.cfg.get("objective_mode")=="integrated":
            charge=self.cfg.get("failure_cost_s",90.)*exposure_per_cell(risk,b.res,self.cfg)
        else:
            charge=90.*risk*.1
        density=(mean+self.cfg.get("lam_plan",.7)*std+charge)/b.res
        steps=np.linalg.norm(np.diff(states[...,:2],axis=1),axis=-1)
        cost=np.sum(.5*(density[iy[:,:-1],ix[:,:-1]]+density[iy[:,1:],ix[:,1:]])*steps,axis=1)
        terminal=np.linalg.norm(states[:,-1,:2]-target,axis=1)
        error=np.abs(wrap(np.arctan2(target[1]-states[:,-1,1],target[0]-states[:,-1,0])-states[:,-1,2]))
        cost += 6*terminal+.4*error+.05*np.sum(controls[...,1]**2,axis=1)*self.dt
        local=path[self.idx:self.idx+max(8,int(4./b.res))]
        if len(local):
            distance=np.min(np.linalg.norm(states[...,:2,None]-local.T,axis=-2),axis=-1)
            cost+=.25*np.mean(distance**2,axis=1)
        return cost

    @timed("tracker.step")
    def step(self, pose, path_xy, belief=None, speed_scale=1., reverse_ok=False):
        self.last_stop_reason=None
        self.diagnostic=dict(controller=self.name,final_trajectory_checked=False)
        if path_xy is None or len(path_xy)<2:
            self.last_stop_reason="no_path"
            return 0.,0.,self.idx
        path=np.asarray(path_xy,float)
        if path.ndim!=2 or path.shape[1]!=2 or not np.isfinite(path).all() or not np.isfinite(pose).all() or not math.isfinite(speed_scale) or speed_scale<0:
            self.last_stop_reason="invalid_state_or_path"
            return 0.,0.,self.idx
        desired,target,reason=self._nominal(pose,path,speed_scale,reverse_ok)
        self.speed_cap=min(self.v_max*speed_scale,max(.15,abs(desired[0])))
        if reason:
            self.last_stop_reason=reason
            return 0.,0.,self.idx
        self.validator.refresh()
        horizon=self.cfg.get("controller_horizon_s",2.)
        if abs(desired[0])>.1:
            horizon=min(horizon,max(.4,float(np.linalg.norm(target-pose[:2]))/abs(desired[0])))
        n=max(2,int(math.ceil(horizon/self.dt)))
        candidates=[desired,np.array([0.,0.])]
        # A small dynamic-window fallback offers an executable local alternative.
        for v in (desired[0]*.5,0.):
            for w in (-.6,-.3,.3,.6):
                candidates.append(np.array([v,w]))
        controls=self._constrain(np.repeat(np.asarray(candidates)[:,None,:],n,axis=1),reverse_ok)
        states,valid=self._validate(pose,controls)
        costs=self._score(states,controls,path,target)
        costs[~valid]=np.inf
        selected=int(np.argmin(costs))
        if not np.isfinite(costs[selected]):
            self.last_stop_reason="footprint_blocked"
            return 0.,0.,self.idx
        command=controls[selected,0]
        if np.linalg.norm(command)<1e-8:
            self.last_stop_reason="no_progress_trajectory"
        self.diagnostic=dict(controller="regulated",valid_trajectories=int(valid.sum()),
                             candidate_count=len(valid),selected=selected,final_trajectory_checked=True)
        return float(command[0]),float(command[1]),self.idx


class ConstrainedMPPI(RegulatedTracker):
    """MPPI-style sampling MPC with checked averaging, not a Nav2 reproduction."""
    name="mppi"

    def __init__(self, belief, cfg):
        super().__init__(belief,cfg)
        self.rng=np.random.default_rng(cfg.get("controller_seed",0))
        self.sequence=None

    def reset(self):
        super().reset()
        self.sequence=None

    @timed("tracker.step")
    def step(self, pose, path_xy, belief=None, speed_scale=1., reverse_ok=False):
        self.last_stop_reason=None
        self.diagnostic=dict(controller=self.name,final_trajectory_checked=False)
        if path_xy is None or len(path_xy)<2:
            self.last_stop_reason="no_path"
            return 0.,0.,self.idx
        path=np.asarray(path_xy,float)
        if path.ndim!=2 or path.shape[1]!=2 or not np.isfinite(path).all() or not np.isfinite(pose).all() or not math.isfinite(speed_scale) or speed_scale<0:
            self.last_stop_reason="invalid_state_or_path"
            return 0.,0.,self.idx
        desired,target,reason=self._nominal(pose,path,speed_scale,reverse_ok)
        self.speed_cap=min(self.v_max*speed_scale,max(.15,abs(desired[0])))
        if reason:
            self.last_stop_reason=reason
            return 0.,0.,self.idx
        self.validator.refresh()
        n=max(2,int(math.ceil(self.cfg.get("controller_horizon_s",2.)/self.dt)))
        # Sampling control targets horizon-scale progress, not the much nearer
        # pure-pursuit carrot, which would otherwise cause unnecessary slowing.
        cumulative=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(path,axis=0),axis=1))]
        along=min(cumulative[-1],self.progress+max(2.,abs(desired[0])*n*self.dt))
        target=np.array([np.interp(along,cumulative,path[:,j]) for j in (0,1)])
        k=self.cfg.get("mppi_samples",96)
        if self.sequence is None or len(self.sequence)!=n:
            self.sequence=np.repeat(desired[None,:],n,axis=0)
        noise=self.rng.normal(size=(k,n,2))*np.array([.35,.55])
        for t in range(1,n):
            noise[:,t]=.7*noise[:,t-1]+.3*noise[:,t]
        sampled=self.sequence+noise
        sampled[0]=desired
        sampled[1]=0.
        sampled[2]=[0.,.6];sampled[3]=[0.,-.6]
        controls=self._constrain(sampled,reverse_ok)
        states,valid=self._validate(pose,controls)
        costs=self._score(states,controls,path,target)
        costs[~valid]=np.inf
        if not valid.any():
            self.last_stop_reason="footprint_blocked"
            return 0.,0.,self.idx
        best=int(np.argmin(costs))
        weights=np.zeros(k)
        weights[valid]=np.exp(-(costs[valid]-costs[best])/self.cfg.get("mppi_temperature",1.))
        weights/=weights.sum()
        chosen=np.einsum("k,ktj->tj",weights,controls)
        averaged_states,averaged_valid=self._validate(pose,chosen[None])
        averaged_cost=float(self._score(averaged_states,chosen[None],path,target)[0])
        # Averaging two maneuver families can also yield a safe standstill.
        # Retain the feasible best sample when averaging destroys its progress.
        fallback=(not bool(averaged_valid[0]) or not math.isfinite(averaged_cost)
                  or averaged_cost>costs[best]+max(.1,.1*abs(costs[best])))
        if fallback:
            chosen=controls[best]
        command=chosen[0].copy()
        self.sequence=np.vstack([chosen[1:],chosen[-1]])
        self.diagnostic=dict(controller="mppi",valid_trajectories=int(valid.sum()),candidate_count=k,
                             weighted_average_rejected=fallback,final_trajectory_checked=True,
                             best_sample_cost=float(costs[best]))
        if np.linalg.norm(command)<1e-8:
            self.last_stop_reason="no_progress_trajectory"
        return float(command[0]),float(command[1]),self.idx


class HybridTracker(RegulatedTracker):
    """Pure pursuit with a bounded regulated fallback on chord-only vetoes."""
    name = "hybrid"

    def __init__(self, belief, cfg):
        super().__init__(belief, cfg)
        self.pursuit = make_pure_pursuit(cfg)
        self.reset()

    def reset(self):
        super().reset()
        self.pursuit.reset()
        self.fallback_started = self.last_progress_time = None
        self.fallback_progress = 0.
        self.fallback_exhausted = False

    def step(self, pose, path_xy, belief=None, speed_scale=1., reverse_ok=False):
        self.pursuit.idx = self.idx
        command = self.pursuit.step(pose, path_xy, self.belief, speed_scale, reverse_ok)
        self.idx = command[2]
        self.last_stop_reason = self.pursuit.last_stop_reason
        self.diagnostic = dict(controller="pure_pursuit", fallback=False)
        chord_veto = self.last_stop_reason in ("obstacle_chord", "avoidance_chord")
        if reverse_ok or not chord_veto or self.fallback_exhausted:
            return command

        path = np.asarray(path_xy, dtype=float)
        progress = float(np.linalg.norm(np.diff(path[:self.idx + 1], axis=0), axis=1).sum())
        if self.fallback_started is None:
            self.fallback_started = self.last_progress_time = self.time_s
            self.fallback_progress = progress
        if progress - self.fallback_progress >= .45:
            self.last_progress_time = self.time_s
            self.fallback_progress = progress
        if (self.time_s - self.last_progress_time >= 3.2
                or self.time_s - self.fallback_started >= 6.5):
            self.fallback_exhausted = True
            return command

        veto = self.last_stop_reason
        self.progress = max(self.progress, progress)
        candidate = super().step(pose, path, self.belief, min(speed_scale, .6), False)
        if candidate[:2] == (0., 0.):
            self.last_stop_reason = veto
            self.idx = command[2]
            return command
        self.diagnostic.update(fallback=True, native_veto=veto)
        return candidate


def make_pure_pursuit(cfg):
    from .planner import PurePursuit
    return PurePursuit(v_max=cfg.get("v_max", 2.), lookahead=cfg.get("tracker_lookahead_m", 2.2),
                       w_max=cfg.get("tracker_w_max", 1.3), a_brake=cfg.get("tracker_a_brake", 1.2))


def make_tracker(belief,cfg):
    mode=cfg.get("tracker","legacy")
    if mode=="legacy":
        return make_pure_pursuit(cfg)
    return {"hybrid": HybridTracker, "regulated": RegulatedTracker, "mppi": ConstrainedMPPI}[mode](belief,cfg)
