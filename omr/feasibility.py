"""Versioned centerline contracts; no ground truth or dynamics certificate.

Reference preserves the reviewed shared screen. The layered candidate permits
only the contiguous occupied-cell prefix through planning slope/exclusion.
Geometry and bounds always apply, including during departure and re-entry.
"""
from dataclasses import dataclass
import numpy as np
from .mapping import cached_read

SLOPE_PROBABILITY_LIMIT = .3
SLOPE_RAW_LIMIT = .5


def layered(belief):
    return belief.cfg.get("route_contract")=="layered"


@cached_read
def layers(belief):
    """Geometry depends on height generation, not semantic/traction writes.

    Explicit per-control-cycle cache semantics are retained. The optional
    persistent cache separates geometry from versioned mobility memory.
    """
    from scipy.ndimage import binary_dilation
    belief.refresh()
    enabled=belief.cfg.get("derived_layer_cache",False)
    key=(belief._height_generation,belief.cfg.get("geometry_contract",False),belief.cfg.get("obstacle_height_m"),
         belief.cfg.get("obstacle_neighborhood_m",3.),belief.res,
         belief.cfg.get("footprint_length_m",1.2),belief.cfg.get("footprint_width_m",.85),
         belief.cfg.get("footprint_margin_m",.08),belief.SLOPE_LIMIT_DEG,
         SLOPE_RAW_LIMIT,SLOPE_PROBABILITY_LIMIT)
    cache=getattr(belief,"_geometry_layer_cache",None)
    if enabled and cache is not None and cache[0]==key:
        physical,slope=cache[1]
    else:
        obstacle=belief.measured_obstacles();probability=belief.p_lethal_slope()
        geometry=((belief.p_geometry_slope()>=SLOPE_RAW_LIMIT)|(probability>=SLOPE_RAW_LIMIT)|obstacle)
        physical=geometry|binary_dilation(obstacle,iterations=2)
        if belief.cfg.get("geometry_contract",False):
            hard,_,_=rock_geometry(belief)
            physical=(belief.p_geometry_slope()>=SLOPE_RAW_LIMIT)|(probability>=SLOPE_RAW_LIMIT)|hard
        slope=binary_dilation(probability>=SLOPE_PROBABILITY_LIMIT,iterations=2)
        if enabled:belief._geometry_layer_cache=(key,(physical,slope))
    n=belief.cfg.get("mobility_exclusion_inflation_cells",2)
    memory_key=(belief.mobility_memory_version,n,belief.cfg.get("failed_attempt_memory",False))
    cache=getattr(belief,"_exclusion_layer_cache",None)
    if enabled and cache is not None and cache[0]==memory_key:exclusion=cache[1]
    else:
        exclusion=belief.mobility_exclusion
        if belief.cfg.get("failed_attempt_memory",False):exclusion=exclusion|belief.failed_exclusion
        if n:exclusion=binary_dilation(exclusion,iterations=n)
        if enabled:belief._exclusion_layer_cache=(memory_key,exclusion)
    combined=(key,memory_key)
    cache=getattr(belief,"_layer_cache",None)
    if enabled and cache is not None and cache[0]==combined:return cache[1]
    result=(physical,slope,exclusion)
    if enabled:belief._layer_cache=(combined,result)
    return result


@dataclass(frozen=True)
class Screen:
    ok: bool
    reason: str | None = None
    layer: str | None = None
    cell: tuple[int, int] | None = None


def _result(belief, ok, reason=None, layer=None, cell=None):
    belief.last_path_screen=dict(scope="shared_center_path",blocked=not ok,
                                 reason=reason,layer=layer,cell=cell)
    return Screen(ok,reason,layer,cell)


def raw_hazards(belief):
    return ((belief.p_lethal_slope() > SLOPE_PROBABILITY_LIMIT) | belief.measured_obstacles()
            | belief.mobility_exclusion)


def departure_cells(belief, pose):
    """Identical inferred-margin exemption for search, selection and tracking."""
    yy, xx = np.indices((belief.N, belief.N))
    half = (belief.N-1)*belief.res/2
    radius = belief.cfg.get("departure_radius_m", 1.5)
    nearby = np.hypot(xx*belief.res-half-pose[0], yy*belief.res-half-pose[1]) <= radius
    return nearby & ~raw_hazards(belief)


def relax_search_start(belief, cost, mean, pose, *, allow_start_exit=False):
    if layered(belief):
        cell=belief.xy_to_ij(*pose[:2])
        physical,_,_=layers(belief)
        if allow_start_exit and not physical[cell] and cost[cell]<0:
            cost[cell]=mean[cell]*3.
        return
    exempt = departure_cells(belief, pose) & (cost < 0)
    cost[exempt] = mean[exempt]*3.


def screen_path(belief, path_xy, pose, *, allow_start_exit=False, goal_xy=None):
    """Screen the actual pose-to-route connection and every sampled segment."""
    path = np.asarray(path_xy, dtype=float)
    if path.ndim != 2 or path.shape[1] != 2 or not len(path) or not np.isfinite(path).all():
        return _result(belief,False, "invalid_path")
    origin = np.asarray(pose[:2], dtype=float)
    if not np.isfinite(origin).all():return _result(belief,False, "invalid_pose")
    points = np.vstack([origin, path])
    samples = [origin]
    for a, b in zip(points[:-1], points[1:]):
        n = max(1, int(np.ceil(np.linalg.norm(b-a)/(.5*belief.res))))
        samples.extend(a+(b-a)*i/n for i in range(1, n+1))
    samples = np.asarray(samples)
    half = (belief.N-1)*belief.res/2
    # Match the mission's two-metre map border, before integer conversion.
    if np.any(np.abs(samples) > half-2.):return _result(belief,False, "map_border")
    ij = np.rint((samples+half)/belief.res).astype(int)
    iy, ix = ij[:,1], ij[:,0]
    if layered(belief):
        physical,slope,exclusion=layers(belief)
        if belief.cfg.get("geometry_contract",False):
            from .control import FootprintValidator
            validator=FootprintValidator(belief,dict(belief.cfg,footprint_margin_m=0.),include_exclusion=False)
            actual=getattr(belief,"execution_pose",None)
            yaw=float(actual[2]) if allow_start_exit and actual is not None and np.linalg.norm(np.asarray(actual[:2])-origin)<.05 else None
            nonzero=[(a,b) for a,b in zip(points[:-1],points[1:]) if np.linalg.norm(b-a)>1e-10]
            initial_heading=yaw if yaw is not None else (float(np.arctan2(*(nonzero[0][1]-nonzero[0][0])[::-1])) if nonzero else 0.)
            if not validator.valid(np.array([[*origin,initial_heading]]))[0]:
                return _result(belief,False,"raw_body","measured_geometry")
            chunks=[]
            for a,b in nonzero:
                poses=motion_samples(a,b,yaw);chunks.append(poses);yaw=float(poses[-1,2])
            if chunks and not validator.valid(np.vstack(chunks))[0]:
                return _result(belief,False,"raw_body","measured_geometry")
            # Continuous body was checked; grid inflation is not an occupied-cell veto.
            physical=(belief.p_geometry_slope()>=SLOPE_RAW_LIMIT)|(belief.p_lethal_slope()>=SLOPE_RAW_LIMIT)
        if physical[iy,ix].any():
            j=int(np.flatnonzero(physical[iy,ix])[0])
            cell=(int(iy[j]),int(ix[j]))
            inferred=(belief.p_lethal_slope()[cell]>=SLOPE_RAW_LIMIT and belief.p_geometry_slope()[cell]<SLOPE_RAW_LIMIT)
            return _result(belief,False,"raw_geometry","inferred_slope_limit" if inferred else "geometry",cell)
        start_cell=belief.xy_to_ij(*origin)
        first_outside=0
        if allow_start_exit and not physical[start_cell]:
            while first_outside<len(ij) and (int(iy[first_outside]),int(ix[first_outside]))==start_cell:
                first_outside+=1
        if ((slope | exclusion)[start_cell] and first_outside==len(ij)
                and not (goal_xy is not None and np.linalg.norm(origin-np.asarray(goal_xy))<1.5)):
            return _result(belief,False,"non_exiting_stub","planning",start_cell)
        blocked=(slope | exclusion)[iy[first_outside:],ix[first_outside:]]
        if blocked.any():
            j=first_outside+int(np.flatnonzero(blocked)[0]);cell=(int(iy[j]),int(ix[j]))
            return _result(belief,False,"planning_hazard",
                           "mobility_exclusion" if exclusion[cell] else "planning_slope",cell)
        return _result(belief,True)
    raw = raw_hazards(belief)
    if raw[iy,ix].any():
        j=int(np.flatnonzero(raw[iy,ix])[0]);cell=(int(iy[j]),int(ix[j]))
        layer=("mobility_exclusion" if belief.mobility_exclusion[cell] else
               "positive_relief" if belief.measured_obstacles()[cell] else "slope_probability")
        return _result(belief,False,"raw_hazard",layer,cell)
    lethal = belief.lethal_mask()
    if (lethal & ~departure_cells(belief, origin))[iy,ix].any():
        return _result(belief,False, "inflated_hazard")
    return _result(belief,True)


def admissible(belief, plan, pose, goal_xy=None, *, allow_start_exit=False):
    if plan is None:return _result(belief,False, "no_route")
    result = screen_path(belief, plan.path_xy, pose, allow_start_exit=allow_start_exit,goal_xy=goal_xy)
    if not result.ok:return result
    cap=belief.cfg.get("max_candidate_stuck",1.)
    if cap<1.:
        from .planner import evaluate_path
        _,_,risk,_=evaluate_path(belief,plan.path_xy)
        if not np.isfinite(risk) or risk>cap:return _result(belief,False,"stuck_limit")
    if goal_xy is not None:
        tolerance = 1.5-belief.cfg.get("goal_acceptance_margin_m", .1)
        if np.linalg.norm(np.asarray(plan.path_xy[-1])-goal_xy) >= tolerance:
            return _result(belief,False, "outside_goal_region")
    return result


def lattice_geometry(cfg, res):
    """Exact square-distance stencil for the configured body at lattice nodes.

    Rock cells are closed squares. Only the current no-ambiguous-node regime
    is supported; callers must not silently generalize the 3x3 result.
    """
    length=cfg.get("footprint_length_m",1.2)/2
    width=cfg.get("footprint_width_m",.85)/2
    inner=min(length,width);outer=float(np.hypot(length,width))
    radius=int(np.ceil(outer/res+.5))+1
    axis=np.arange(-radius,radius+1)
    y,x=np.meshgrid(axis,axis,indexing="ij")
    distance=np.hypot(np.maximum(abs(x)*res-res/2,0),np.maximum(abs(y)*res-res/2,0))
    ambiguous=(distance>=inner)&(distance<=outer)
    if ambiguous.any():
        raise ValueError("Footprint/resolution has heading-dependent lattice nodes; an oriented planner is required")
    return distance<inner,distance


def rock_geometry(belief):
    """Rock-only hard nodes and finite proximity cost; cached by height/config."""
    from scipy.ndimage import binary_dilation
    belief.refresh()
    cfg=belief.cfg
    key=(belief._height_generation,belief.res,cfg.get("obstacle_height_m"),cfg.get("obstacle_neighborhood_m",3.),
         cfg.get("footprint_length_m",1.2),cfg.get("footprint_width_m",.85),cfg.get("footprint_margin_m",.08))
    cache=getattr(belief,"_rock_geometry_cache",None)
    if cache is not None and cache[0]==key:return cache[1]
    obstacle=belief.measured_obstacles();structure,distance=lattice_geometry(cfg,belief.res)
    hard=binary_dilation(obstacle,structure=structure)
    # Exact point-to-occupied-square distance in the finite relevant stencil.
    clearance=np.full(obstacle.shape,np.inf)
    radius=distance.shape[0]//2
    outer=np.hypot(cfg.get("footprint_length_m",1.2)/2+cfg.get("footprint_margin_m",.08),
                   cfg.get("footprint_width_m",.85)/2+cfg.get("footprint_margin_m",.08))
    for iy,ix in np.argwhere(distance<=outer+.15):
        dy,dx=int(iy-radius),int(ix-radius)
        sy=slice(max(0,-dy),min(belief.N,belief.N-dy));sx=slice(max(0,-dx),min(belief.N,belief.N-dx))
        ty=slice(max(0,dy),min(belief.N,belief.N+dy));tx=slice(max(0,dx),min(belief.N,belief.N+dx))
        region=clearance[ty,tx]
        np.minimum(region,np.where(obstacle[sy,sx],distance[iy,ix],np.inf),out=region)
    # Seconds per cell, not a new probability or lethal obstacle.
    penalty=belief.res*4.*np.clip((outer+.15-clearance)/(outer+.15),0,1)**2
    result=hard,clearance,penalty
    belief._rock_geometry_cache=(key,result)
    return result


def motion_samples(start, end, yaw=None, *, spacing=.05, angle_step=np.deg2rad(5), reverse=False):
    """Rotate then translate, including both endpoints; no motion model claim."""
    a=np.asarray(start[:2],float);b=np.asarray(end[:2],float);delta=b-a
    heading=float(np.arctan2(delta[1],delta[0])) if np.linalg.norm(delta)>1e-10 else float(yaw or 0.)
    if reverse and np.linalg.norm(delta)>1e-10:heading+=np.pi
    rows=[]
    if yaw is not None:
        turn=(heading-yaw+np.pi)%(2*np.pi)-np.pi
        n=max(1,int(np.ceil(abs(turn)/angle_step)))
        rows.extend((a[0],a[1],yaw+turn*j/n) for j in range(n+1))
    n=max(1,int(np.ceil(np.linalg.norm(delta)/spacing)))
    rows.extend((*(a+delta*j/n),heading) for j in range(n+1))
    return np.asarray(rows)


def connector_options(belief, xy, cost, *, incoming_yaw=None, goal=False, allow_start_exit=False):
    """Validated physical-pose/grid connections; never reopen a hard grid node."""
    from .control import FootprintValidator
    validator=FootprintValidator(belief,dict(belief.cfg,footprint_margin_m=0.),include_exclusion=False)
    origin=np.asarray(xy[:2],float);center=belief.xy_to_ij(*origin)
    radius=belief.cfg.get("connector_radius_m",1.)
    cells=int(np.ceil(radius/belief.res));options=[]
    for iy in range(max(0,center[0]-cells),min(belief.N,center[0]+cells+1)):
        for ix in range(max(0,center[1]-cells),min(belief.N,center[1]+cells+1)):
            if cost[iy,ix]<0:continue
            node=np.array(belief.ij_to_xy(iy,ix));length=float(np.linalg.norm(node-origin))
            if length>radius+1e-9:continue
            a,b=(node,origin) if goal else (origin,node)
            samples=motion_samples(a,b,None if goal else incoming_yaw)
            if not validator.valid(samples)[0]:continue
            screen=screen_path(belief,np.array([a,b]),a,allow_start_exit=allow_start_exit)
            if not screen.ok:continue
            # Do not approve arbitrary new ground swept by a start rotation.
            if not goal and incoming_yaw is not None:
                turn=samples[np.linalg.norm(samples[:,:2]-origin,axis=1)<1e-9]
                if len(turn)>1 and not validator.valid(turn,observed_rotation=True)[0]:continue
            options.append((length,(iy,ix),np.array([a,b])))
    return sorted(options,key=lambda item:(item[0],item[1]))


def geometry_horizon(belief,path_xy,start_xy):
    """Dense continuous-body horizon with the same occupied planning prefix."""
    from .control import FootprintValidator
    origin=np.asarray(start_xy if start_xy is not None else path_xy[0],float)[:2]
    points=np.vstack([origin,path_xy]);actual=getattr(belief,"execution_pose",None)
    yaw=actual[2] if actual is not None and np.linalg.norm(np.asarray(actual[:2])-origin)<.05 else None
    pieces=[]
    for a,b in zip(points[:-1],points[1:]):
        if np.linalg.norm(b-a)<1e-9:continue
        poses=motion_samples(a,b,yaw);pieces.append(poses);yaw=poses[-1,2]
    poses=np.vstack(pieces) if pieces else np.array([[*origin,float(yaw or 0.)]])
    dist=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(poses[:,:2],axis=0),axis=1))]
    cells=np.array([belief.xy_to_ij(*xy) for xy in poses[:,:2]]);iy,ix=cells.T
    _,slope,exclusion=layers(belief);planning=(slope|exclusion)[iy,ix].copy()
    start=belief.xy_to_ij(*origin)
    if start_xy is not None:
        j=0
        while j<len(cells) and tuple(cells[j])==start:planning[j]=False;j+=1
    validator=FootprintValidator(belief,dict(belief.cfg,footprint_margin_m=0.),include_exclusion=False)
    hard=~validator.valid(poses[:,None,:])|(belief.p_lethal_slope()[iy,ix]>=SLOPE_RAW_LIMIT)
    unknown=(belief.n_obs[iy,ix]==0)&(belief.slope_conf[iy,ix]<.3)&(dist>1.6)
    bad=hard|planning
    return (float(dist[np.flatnonzero(unknown)[0]]) if unknown.any() else float("inf"),
            float(dist[np.flatnonzero(bad)[0]]) if bad.any() else float("inf"))
