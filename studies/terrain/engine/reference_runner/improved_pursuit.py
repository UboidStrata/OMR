"""Collision-checked, turn-flexible local tracker for the supplied OMR packages.

This is an experimental local-controller change, not a proven safety controller.
Does NOT change terrain belief, OMR policy, planner, strategic return or
mobility recovery. All drive commands remain subject to the native final
motion-admission and vehicle-physics layers.

Design:
* Normal straight-line tracking retains the native controller when safe.
* For large heading changes or pursuit-chord vetoes, enumerate unicycle arcs.
* Account for vehicle footprint (inflated geometry for checked stacks).
* Reject sampled collision/avoidance crossings; never treat unknown as a
  guaranteed traversable surface.
* For validated geometry stacks, confirm the selected arc using the original
  continuous path check (not a replacement or bypass of safety checks).
* Use speed/curvature and near-goal caps, and safe in-place turns when needed.

No source packages are modified. install() patches the imported planner class
inside the isolated worker process before a Strategy is instantiated.
"""
from __future__ import annotations
import math
import numpy as np

CONTROLLER_ID='adaptive_arc_pp_v1'


def wrap(a):
    return (a + math.pi) % (2.0*math.pi) - math.pi


def arcs(pose, velocities, angular, horizon=1.0, dt=.1):
    """N x T x 2 sampled unicycle trajectory, excluding initial pose."""
    v=np.asarray(velocities, dtype=float).reshape(-1,1)
    w=np.asarray(angular, dtype=float).reshape(-1,1)
    ts=np.arange(1,int(round(horizon/dt))+1,dtype=float)*dt
    theta=pose[2]+w*ts[None,:]
    # Exact constant-control kinematic arc; stable straight-line limit.
    x=np.where(abs(w)>.000001,
               pose[0] + v/np.where(abs(w)>.000001,w,1.0)*(np.sin(theta)-math.sin(pose[2])),
               pose[0]+v*ts[None,:]*math.cos(pose[2]))
    y=np.where(abs(w)>.000001,
               pose[1] - v/np.where(abs(w)>.000001,w,1.0)*(np.cos(theta)-math.cos(pose[2])),
               pose[1]+v*ts[None,:]*math.sin(pose[2]))
    return np.stack([x,y],axis=-1)


def install():
    from omr import planner as pl
    from scipy import ndimage
    if getattr(pl.PurePursuit,'controller_id',None)==CONTROLLER_ID:
        return
    Original=pl.PurePursuit
    validation=None
    try:
        from omr import validation as validation
    except ImportError:
        pass

    class AdaptiveArcPursuit(Original):
        controller_id=CONTROLLER_ID

        def reset(self):
            super().reset()
            self._controller_stat={'arc_rescues':0, 'arc_choices':0,
                                   'safe_turns':0, 'candidate_rejections':0}

        def step(self, pose, path_xy, belief=None, speed_scale=1.0, reverse_ok=False):
            self.last_stop_reason=None
            if path_xy is None or len(path_xy)==0:
                return super().step(pose,path_xy,belief,speed_scale=speed_scale,reverse_ok=reverse_ok)
            path=np.asarray(path_xy,float)
            # Strategic return can have deliberate rearward segments. Preserve
            # the original reverse semantics; this experiment primarily tests
            # forward pursuit and turn execution.
            if reverse_ok:
                return super().step(pose,path,belief,speed_scale=speed_scale,reverse_ok=True)
            if belief is None:
                return super().step(pose,path,belief,speed_scale=speed_scale,reverse_ok=False)
            x,y,yaw=map(float,pose[:3]);xy=np.array((x,y))
            lo=max(0,self.idx-5);hi=min(len(path),self.idx+40)
            if hi<=lo:return super().step(pose,path,belief,speed_scale=speed_scale)
            self.idx=lo+int(np.argmin(np.linalg.norm(path[lo:hi]-xy,axis=1)))
            # Adaptive target: shorten lookahead as the route turns. Do not
            # point past a tight corner simply because it is within 2.2 m.
            ahead=path[self.idx:min(len(path),self.idx+25)]
            if len(ahead)>2:
                v1=ahead[1]-ahead[0];v2=ahead[min(len(ahead)-1,4)]-ahead[1]
                bend=abs(wrap(math.atan2(v2[1],v2[0])-math.atan2(v1[1],v1[0])))
            else:bend=0.
            look=float(np.clip(self.L/(1+.9*bend), .7, self.L))
            target=self.idx
            while target<len(path)-1 and np.linalg.norm(path[target]-xy)<look:
                target+=1
            goal_dist=float(np.linalg.norm(path[-1]-xy))
            tx,ty=path[target]
            err=wrap(math.atan2(ty-y,tx-x)-yaw)

            # Keep familiar straight tracking when the original command is
            # admissible and the route doesn't demand unusually sharp turns.
            native_v,native_w,native_idx=super().step(pose,path,belief,speed_scale=speed_scale,reverse_ok=False)
            native_reason=self.last_stop_reason
            need_alt=(native_reason in ('obstacle_chord','avoidance_chord','rotation_inferred_avoidance')
                      or abs(err)>.42 or bend>.4)
            # The original native stop remains authoritative for all reasons
            # except a straight pursuit chord veto, which this upgrade is
            # specifically designed to address through a checked curved arc.
            if native_reason not in (None,'obstacle_chord','avoidance_chord'):
                return native_v,native_w,native_idx
            if abs(native_v)<1e-9 and abs(native_w)<1e-9 and native_reason is None:
                return native_v,native_w,native_idx
            if not need_alt:
                return native_v,native_w,native_idx

            checked=bool(validation is not None and validation.enabled(belief))
            if checked:
                masks=validation.layers(belief)
                geometry=np.asarray(masks['geometry'],bool)
                exclusion=np.asarray(masks['inferred_avoidance'],bool)
                # Already inflated by the native checked geometry contract.
            else:
                belief.refresh()
                raw_ob=np.asarray(belief.measured_obstacles(),bool) if hasattr(belief,'measured_obstacles') else np.zeros((belief.N,belief.N),bool)
                hard_slope=np.asarray(belief.p_lethal_slope()>.3,bool)
                raw_excl=np.asarray(getattr(belief,'mobility_exclusion',np.zeros_like(raw_ob)),bool)
                # Same 0.75-m disc footprint and 0.10-m margin as the
                # checked-mode navigation stack, with a conservative raster
                # inflation appropriate to the 0.5-m grid.
                rad=.85
                nc=int(math.ceil((rad+belief.res*.7071)/belief.res))
                dy,dx=np.mgrid[-nc:nc+1,-nc:nc+1]
                kernel=((dx*belief.res)**2+(dy*belief.res)**2 <= (rad+belief.res*.7071)**2)
                geometry=ndimage.binary_dilation(raw_ob|hard_slope,structure=kernel)
                exclusion=ndimage.binary_dilation(raw_excl,structure=kernel)

            # Candidate actions: include tight turns, gently curved arcs and
            # a wide set of angular velocities. We never create blind reverse.
            desired_w=np.clip(1.7*err,-self.w_max,self.w_max)
            speeds=[0., .25, .5, .8, min(1.15,self.v_max*float(speed_scale)),
                    max(0.,min(self.v_max*float(speed_scale),float(native_v)))]
            speeds=sorted({round(max(0.,min(self.v_max*float(speed_scale),v)),4) for v in speeds})
            omega_candidates=np.array([-self.w_max,-.8,-.4,0.,.4,.8,self.w_max,
                                      desired_w,float(native_w)],float)
            omega_candidates=np.unique(np.round(np.clip(omega_candidates,-self.w_max,self.w_max),4))
            pairs=[(v,float(w)) for v in speeds for w in omega_candidates if (v>.001 or abs(w)>.05)]
            vel=np.array([z[0] for z in pairs]);omg=np.array([z[1] for z in pairs])
            if len(vel)==0:return native_v,native_w,native_idx
            trajectories=arcs((x,y,yaw),vel,omg,horizon=1.0,dt=.1)
            half=(belief.N-1)*belief.res*.5
            grid=np.rint((trajectories+half)/belief.res).astype(int)
            valid_bounds=(grid>=2)&(grid<(belief.N-2))
            valid_bounds=valid_bounds.all(axis=(1,2))
            ix=np.clip(grid[:,:,0],0,belief.N-1)
            iy=np.clip(grid[:,:,1],0,belief.N-1)
            occupied=geometry[iy,ix]|exclusion[iy,ix]
            # Inferred exclusion at the current footprint may be left only;
            # no excursion into a new exclusion. The full checked native
            # geometry validator remains authoritative below.
            # A robot already inside a *soft* inferred exclusion may leave
            # once during the native 1.6m escape allowance; it may not reenter.
            # Measured geometry is never relaxed.
            initial_i=belief.xy_to_ij(x,y)
            starting_in_exclusion=bool(exclusion[initial_i])
            if starting_in_exclusion:
                travel=np.abs(vel[:,None])*np.arange(1,trajectories.shape[1]+1)[None,:]*.1
                first_free=np.argmax(~exclusion[iy,ix],axis=1)
                has_free=(~exclusion[iy,ix]).any(axis=1)
                allowed=(np.arange(trajectories.shape[1])[None,:]<first_free[:,None]) & (travel<=1.6)
                # When *all* points remain in the exclusion, at most 1.6m
                # can be treated as exit; native validation still decides.
                allowed=np.where(has_free[:,None],allowed,travel<=1.6)
                occupied=geometry[iy,ix] | (exclusion[iy,ix] & ~allowed)
            valid=valid_bounds & ~occupied.any(axis=1)
            self._controller_stat['candidate_rejections']+=int((~valid).sum())
            ids=np.flatnonzero(valid)
            if not len(ids):
                # If the native tracker gave an independently validated command,
                # do not replace it with a blind command.
                self.last_stop_reason=native_reason or 'arc_no_clear_candidate'
                return (native_v,native_w,native_idx) if native_reason is None else (0.,0.,self.idx)

            end=trajectories[ids,-1]
            seg=path[self.idx:min(len(path),self.idx+35)]
            dists=np.linalg.norm(end[:,None,:]-seg[None,:,:],axis=2)
            nearest=np.argmin(dists,axis=1)
            cross=dists[np.arange(len(ids)),nearest]
            progress=nearest.astype(float)*belief.res
            goal=np.linalg.norm(end-path[-1],axis=1)
            # Desired heading points toward a nearby route point. This avoids
            # rewarding shortcut chords through a corner.
            next_i=np.minimum(nearest+2,len(seg)-1)
            delta=seg[next_i]-end
            desired_heading=np.arctan2(delta[:,1],delta[:,0])
            ending_yaw=yaw+omg[ids]*1.0
            heading=np.abs((desired_heading-ending_yaw+np.pi)%(2*np.pi)-np.pi)
            spin=(vel[ids]<.001)
            # lower is better. Progress and path tracking dominate when safe;
            # speed/steering costs break ties and reduce needless spin.
            score=3.0*cross + 1.2*heading + .10*goal - 1.2*progress + \
                  .20*np.abs(omg[ids]) + .30*spin + .08*np.square(vel[ids])
            ordering=ids[np.argsort(score)]
            for choice in ordering[:15]:
                v=float(vel[choice]);w=float(omg[choice])
                if checked:
                    polyline=np.vstack([xy,trajectories[choice]])
                    screen=validation.check_path(belief,polyline,allow_inferred_exit_m=1.6)
                    self.last_path_check=screen.to_dict()
                    if screen.blocked:
                        continue
                # Use conservative near-goal and curvature speed regulation.
                if v>.001:
                    v=min(v,max(.2,.8*goal_dist))
                    if abs(w)>.001:
                        v=min(v,max(.15, .75*self.w_max/max(abs(w),.01)))
                # A final speed cap can change the arc radius. Recheck the
                # actual command before issuing it; never validate one curve
                # and drive another.
                final_arc=arcs((x,y,yaw),[v],[w],horizon=1.0,dt=.1)[0]
                fgrid=np.rint((final_arc+half)/belief.res).astype(int)
                if ((fgrid<2)|(fgrid>=(belief.N-2))).any():
                    continue
                fx=fgrid[:,0];fy=fgrid[:,1]
                if geometry[fy,fx].any():
                    continue
                if checked:
                    final_check=validation.check_path(belief,np.vstack([xy,final_arc]),allow_inferred_exit_m=1.6)
                    self.last_path_check=final_check.to_dict()
                    if final_check.blocked:
                        continue
                elif exclusion[fy,fx].any():
                    # Preserve legacy avoidance without inventing permission
                    # to re-enter an inferred mobility exclusion.
                    if not starting_in_exclusion:
                        continue
                    is_block=exclusion[fy,fx]
                    free=np.flatnonzero(~is_block)
                    cutoff=free[0] if len(free) else len(is_block)
                    travel=abs(v)*np.arange(1,len(is_block)+1)*.1
                    allow=(np.arange(len(is_block))<cutoff)&(travel<=1.6)
                    if (is_block & ~allow).any():
                        continue
                if abs(v)<.001:
                    self._controller_stat['safe_turns']+=1
                self.last_stop_reason=None
                self._controller_stat['arc_choices']+=1
                if native_reason is not None:self._controller_stat['arc_rescues']+=1
                return v,w,self.idx
            # If no new candidate passes native continuous geometry checks,
            # leave original stop in place. Never manufacture a safe path.
            self.last_stop_reason=native_reason or 'arc_checked_no_candidate'
            return (native_v,native_w,native_idx) if native_reason is None else (0.,0.,self.idx)

    pl.PurePursuit=AdaptiveArcPursuit
    return AdaptiveArcPursuit
