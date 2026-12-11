#!/usr/bin/env python3
"""Husky/PyBullet host for the equal-observation mechanism baselines.
Only observation-derived grid, measured proprioception, pose and goal reach Policy.
"""
import argparse,json,math,os,sys,time
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'nav2'))
from nav2_episode import generate_world,sha
from shared_perception import Independent
from observation_audit import install_sensor_audit
from adapted_policies import Policy,feature_map,sample_grid

def atomic(p,z,clean):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(clean(z),allow_nan=False));tmp.replace(p)

def main():
    ap=argparse.ArgumentParser()
    for key in ('case-file','result','old-root','new-root','profile'):ap.add_argument('--'+key,required=True)
    ap.add_argument('--model');a=ap.parse_args();start=time.perf_counter();target=Path(a.result);case=json.loads(Path(a.case_file).read_text());profile=json.loads(Path(a.profile).read_text());model=json.loads(Path(a.model).read_text()) if a.model else None
    old=Path(a.old_root).resolve();new=Path(a.new_root).resolve()
    for rel in ('omr/terrain.py','omr/energy.py','omr/instrumentation.py'):
        if sha(old/rel)!=sha(new/rel):raise RuntimeError('Physics prerequisite mismatch: '+rel)
    world=generate_world(case,old,new)
    from omr import sim,calibration,configuration
    from study_runtime import load_wheel_physics
    shared=load_wheel_physics(sim, old, new)
    if sim.OffroadSim._wheel_terrain_interaction.__code__.co_filename!=str(shared):raise RuntimeError('Wheel physics not active')
    audit=install_sensor_audit(sim.OffroadSim)
    cfg=configuration.load(overrides=json.loads((HERE/'protocols/omr_b.json').read_text())['overrides'])
    simulator=sim.OffroadSim(world,seed=case['sensor_seed'],with_texture=False,terrain_contact_mode='wheels',energy_model=cfg.get('energy_model'))
    # This frontend uses no OMR belief, supervisor or terrain truth. Only map dimensions.
    os.environ['NAV2_TERRAIN_PROFILE']=str(HERE/'protocols/adapted_frontend.json')
    try:
        perception=Independent(simulator,old);g=perception.grid;policy=Policy(profile,model,case['sensor_seed'],world.goal,g.res)
        simulator.set_cmd(0.,0.);ticks=[];plans=[];samples=[];distance=0.;success=False;terminal=None;previous=(0.,0.);last_replans=0
        for k in range(1600):
            pre=float(simulator.time);pose=list(simulator.state());prop=perception.step_sensors(k)
            # Past command / present measured response: training and online updates use only this causal pair.
            if (profile['method'] in ('collector','salon_inspired') and k%3==0 and previous[0]>.4 and prop['v_wheel']>.3 and abs(float(prop['yaw_rate']))<.7 and prop['v']>=0):
                feature,_=sample_grid(feature_map(g),pose[:2],g.res)
                traction=float(np.clip(prop['v']/max(prop['v_wheel'],.3),0,1))
                yawgain=float(np.clip(prop['yaw_rate']/previous[1],.35,1.2)) if abs(previous[1])>.2 else 1.
                roughness=float(np.clip((abs(math.degrees(prop['roll']))+abs(math.degrees(prop['pitch'])))/25+abs(prop['v_lat'])/.8,0,1))
                y=[traction,yawgain,roughness,float(np.clip(prop['v'],0,2))]
                if profile['method']=='collector':samples.append(dict(t=pre,x=feature.tolist(),traction=y[0],yaw_gain=y[1],roughness=y[2],speed=y[3]))
                else:policy.update_online(feature,y)
            v,w=map(float,policy.command(pose,prop,g,k));raw=[v,w]
            if not np.isfinite([v,w]).all():raise RuntimeError('Policy produced nonfinite command')
            if abs(math.degrees(float(prop['pitch'])))>8 and v>.8:v=.8
            if not (-.800001<=v<=2.000001 and abs(w)<=1.300001):raise RuntimeError('Policy command exceeded envelope')
            simulator.set_cmd(v,w);p0=np.asarray(pose[:2]);fail=simulator.step();p1=np.asarray(simulator.state()[:2]);distance+=float(np.linalg.norm(p1-p0));previous=(v,w)
            if policy.replans!=last_replans:
                if policy.path:plans.append(dict(t=pre,path=policy.path,version=policy.replans,kind='observation_grid'))
                last_replans=policy.replans
            # Truth accessed only by the passive trace/evaluator, never by Policy or training.
            iy,ix=world.xy_to_ij(float(p1[0]),float(p1[1]));ticks.append(dict(pre_t=pre,post_t=float(simulator.time),pre_pose=pose,post_xy=p1.tolist(),proprio=calibration.clean(prop),final_command=[v,w],raw_command=raw,events=[],mobility={'state':'unknown'},decision=None,soft=float(world.soft[iy,ix]),slope=float(world.slope_deg[iy,ix]),hazard=bool(world.hazard[iy,ix]),rock=bool(world.rock[iy,ix]),critical=bool(world.lethal[iy,ix]),policy_detail={**policy.detail,'observed_clearance_pre_m':float(policy.clearance(p0)),'observed_clearance_post_m':float(policy.clearance(p1)),'geometry_updates':policy.geometry_updates,'guard_rejections':policy.guard_rejections,'observed_obstacle_cells':int(policy.geometry_mask.sum())}))
            if fail:terminal=fail;break
            if np.linalg.norm(p1-np.asarray(world.goal))<1.5:success=True;break
        if not success and not terminal:terminal='timeout'
        tr=dict(terrain=dict(soft=world.soft.tolist(),slope=world.slope_deg.tolist(),rock=world.rock.tolist(),hidden=world.hidden.tolist(),hazard=world.hazard.tolist(),extent=world.extent,start=world.start,goal=world.goal,res=world.res),log=dict(diagnostics=ticks,t=[q['post_t'] for q in ticks],x=[q['post_xy'][0] for q in ticks],y=[q['post_xy'][1] for q in ticks],soft_gt=[q['soft'] for q in ticks],slope_gt=[q['slope'] for q in ticks],hazard=[q['hazard'] for q in ticks]),plans=plans,audit={'sensor_contract':audit})
        result=dict(case=case,profile=profile,model_sha=sha(a.model) if a.model else None,physics_sha256=sha(shared),success=success,safe=bool(success and simulator.violations==0),failure=terminal,time_s=float(simulator.time),distance_m=distance,work_j=float(simulator.work.summary(distance,simulator.mass)['positive_work_j']),hazard_s=float(simulator.hazard_time),violations=int(simulator.violations),max_roll_deg=float(simulator.max_roll),wall_s=time.perf_counter()-start,policy_stats=dict(replans=policy.replans,rollouts=policy.samples,online_updates=policy.online_updates,geometry_updates=policy.geometry_updates,guard_rejections=policy.guard_rejections,recovery_events=policy.recovery_events),perception_counters=perception.counters())
        if profile['method']=='collector':atomic(target.parent/'training_samples.json',samples,calibration.clean)
        atomic(target.parent/'trace.json',tr,calibration.clean);atomic(target,result,calibration.clean)
        print(profile['method'],case['label'],result['safe'],terminal,flush=True)
    finally:simulator.close()
if __name__=='__main__':main()
