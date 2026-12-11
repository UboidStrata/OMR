#!/usr/bin/env python3
"""Real Nav2 + SHARED native OMR LiDAR/semantics/slip belief, same frozen world and wheel physics.
Runs in updated Unified's Python 3.11 venv; ROS2 Jazzy is a separate /usr/bin/python3 process.
"""
from __future__ import annotations
import argparse, hashlib, importlib.util, json, math, os, socket, subprocess, sys, time, traceback
from pathlib import Path
import numpy as np
from shared_perception import SharedPerception
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from observation_audit import install_sensor_audit

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def send(sock,msg):
    sock.sendall((json.dumps(msg,allow_nan=False,separators=(',',':'))+'\n').encode())
    data=b''
    while not data.endswith(b'\n'):
        bit=sock.recv(100000)
        if not bit:raise RuntimeError('ROS2 bridge disconnected; inspect bridge log')
        data+=bit
        if len(data)>100000:raise RuntimeError('Malformed ROS2 bridge response')
    return json.loads(data)

def generate_world(case,old,new):
    sys.path.insert(0,str(old))
    from omr import calibration, terrain
    if case['recipe']=='frozen_sand_bank':
        sys.path.insert(1,str(HERE.parents[1]))
        from terrain_bank import native_terrain
        world=native_terrain(case);identity=calibration.physical_identity(world)
    elif case['recipe']=='canonical':world,identity=calibration.make_world(case['entry'])
    else:
        spec=importlib.util.spec_from_file_location('omr.terrain_experiments',new/'omr/terrain_experiments.py')
        mod=importlib.util.module_from_spec(spec);sys.modules[spec.name]=mod;spec.loader.exec_module(mod)
        if case['recipe']=='selective_ladder':
            from ladder import make
            world=make(mod,case['seed'],case['family'])
        elif case['recipe']=='stress':
            world=mod.make(case['family'],case['seed'])
        else:raise RuntimeError('Unknown terrain recipe')
        identity=calibration.physical_identity(world)
    hidden=hashlib.sha256(world.hidden.tobytes()).hexdigest()
    if identity!=case['physical_sha256'] or hidden!=case['hidden_sha256']:
        raise RuntimeError('FROZEN PHYSICAL TERRAIN/HIDDEN MASK MISMATCH')
    return world

def main():
    pa=argparse.ArgumentParser()
    for key in ('case-file','result','old-root','new-root','params','bridge-log','nav-log'):
        pa.add_argument('--'+key,required=True)
    pa.add_argument('--horizon',type=float,default=160.)
    pa.add_argument('--domain',type=int,required=True)
    a=pa.parse_args()
    case=json.loads(Path(a.case_file).read_text())
    old=Path(a.old_root).resolve();new=Path(a.new_root).resolve()
    for rel in ('omr/terrain.py','omr/energy.py','omr/instrumentation.py'):
        if sha(old/rel)!=sha(new/rel):raise RuntimeError('Shared simulator prerequisite changed: '+rel)
    world=generate_world(case,old,new)
    from omr import sim
    from omr import calibration
    # Nav2 uses identical Nov18 *wheel-contact code*; old terrain/sensors/vehicle shared.
    shared=new/'omr/sim.py'
    from study_runtime import load_wheel_physics
    load_wheel_physics(sim, old, new)
    if sim.OffroadSim._wheel_terrain_interaction.__code__.co_filename!=str(shared):
        raise RuntimeError('Updated wheel physics not active')
    audit=install_sensor_audit(sim.OffroadSim)
    env=os.environ.copy();env['ROS_DOMAIN_ID']=str(a.domain)
    env['NAV2_PROBE_DIR']=str(Path(a.result).resolve().parent)
    env['OMP_NUM_THREADS']='1'
    nav_log=Path(a.nav_log);bridge_log=Path(a.bridge_log)
    nav_log.parent.mkdir(parents=True,exist_ok=True)
    bridge_f=bridge_log.open('w')
    cmd=['/usr/bin/python3',str(HERE/'ros_nav2_bridge.py'),
         '--params',a.params,'--log',str(nav_log)]
    bridge=subprocess.Popen(cmd,env=env,stdout=subprocess.PIPE,stderr=bridge_f,
                            text=True,start_new_session=True)
    s=None;simulator=None
    started=time.perf_counter()
    try:
        # The sole stdout line is the bridge TCP port; diagnostics go to stderr/logs.
        import select
        ready,_,_=select.select([bridge.stdout],[],[],35.)
        if not ready:raise RuntimeError('ROS bridge startup timed out; inspect bridge log')
        line=bridge.stdout.readline().strip()
        if not line.startswith('BRIDGE_READY:'):
            raise RuntimeError('ROS bridge did not start: '+line)
        port=int(line.split(':',1)[1]);s=socket.create_connection(('127.0.0.1',port),timeout=15)
        from omr import configuration
        cfg=configuration.load(overrides=json.loads(Path(os.environ['OMR_B_PROFILE']).read_text())['overrides'])
        simulator=sim.OffroadSim(world,seed=case['sensor_seed'],with_texture=False,terrain_contact_mode='wheels',energy_model=cfg.get('energy_model'))
        perception=SharedPerception(simulator,old)
        initial=perception.message('init',world.goal)
        simulator.set_cmd(0.,0.)
        ticks=[]
        map_evidence=[]
        truth_hazard=world.hazard.copy();truth_lethal=world.lethal.copy()
        poll={'kind':'poll'}
        # Poll packets do not overwrite the active sensor frame.
        state=send(s,initial)
        if not state['nav2_process_alive']:raise RuntimeError('Nav2 launch failed (check nav2.log)')
        # Wait while Nav2 lifecycle activates; car stays stationary, simulation clock not spent.
        t0=time.monotonic()
        while not state['goal_accepted']:
            if state['goal_status'] is not None:raise RuntimeError('Nav2 rejected the navigation goal: '+str(state['goal_status']))
            if not state['nav2_process_alive']:raise RuntimeError('Nav2 process exited; inspect nav2.log')
            if time.monotonic()-t0>120.:raise RuntimeError('Nav2 goal not accepted within 120 wall seconds; lifecycle: '+str(state.get('lifecycle_states')))
            time.sleep(.1);state=send(s,poll)
        distance=0.;trace=[];no_cmd_s=0.;last_cmd_s=0.;nonzero_ticks=0
        beginning=np.asarray(simulator.state()[:2]);starting_goal_dist=float(np.linalg.norm(beginning-np.asarray(world.goal)))
        max_goal_reduction=0.;rotation_only_ticks=0;positive_forward_ticks=0;reverse_ticks=0
        actual_forward_motion=0.0;actual_heading_change=0.0
        last_pose=simulator.state()
        terminal=None;success=False
        wall0=time.monotonic();n_steps=0
        while simulator.time < a.horizon:
            tick_wall=time.monotonic()
            # Same 3-D laser/semantic/proprioceptive schedule as native OMR.
            # Nav2 receives this shared perception via costmaps + full cloud + slip topic.
            pre_t=float(simulator.time);pre_pose=list(simulator.state())
            prop=perception.step_sensors(n_steps)
            frame=perception.message()
            # Record cost ranges from the map actually submitted, not from truth.
            if n_steps%10==0:
                g=np.asarray(frame['risk_map'],dtype=np.int16)
                map_evidence.append(dict(t=pre_t,graded=int(((g>0)&(g<100)).sum()),lethal=int((g==100).sum()),minimum=int(g.min()),maximum=int(g.max())))
            snap=send(s,frame)
            if not snap['nav2_process_alive']:raise RuntimeError('Nav2 crashed during episode')
            v,w=[float(x) for x in snap['cmd']]
            raw_command=[v,w]
            # Shared native vehicle pitch rule; not an OMR policy transfer.
            if abs(math.degrees(float(prop['pitch'])))>8. and v>.8:v=.8
            if abs(v)<0.05 and abs(w)>0.1: rotation_only_ticks+=1
            if v>0.1: positive_forward_ticks+=1
            if v<-.1: reverse_ticks+=1
            if abs(v)>1e-5 or abs(w)>1e-5:
                no_cmd_s=0.;last_cmd_s=simulator.time
            else:no_cmd_s+=simulator.control_dt
            # Preserve evaluated vehicle limits; Nav2 issues commands that pass to the Husky motor controller.
            v=float(np.clip(v,-.8,2.0));w=float(np.clip(w,-1.3,1.3))
            if abs(v)>0.01 or abs(w)>0.01:nonzero_ticks+=1
            simulator.set_cmd(v,w)
            p0=np.asarray(simulator.state()[:2]);fail=simulator.step();p1=np.asarray(simulator.state()[:2])
            distance+=float(np.linalg.norm(p1-p0));n_steps+=1
            current_pose=simulator.state()
            iy,ix=world.xy_to_ij(float(p1[0]),float(p1[1]))
            ticks.append(dict(pre_t=pre_t,post_t=float(simulator.time),pre_pose=pre_pose,post_xy=p1.tolist(),proprio=calibration.clean(prop),final_command=[v,w],raw_command=raw_command,events=[],mobility={'state':'unknown'},decision=None,soft=float(world.soft[iy,ix]),slope=float(world.slope_deg[iy,ix]),hazard=bool(truth_hazard[iy,ix]),rock=bool(world.rock[iy,ix]),critical=bool(truth_lethal[iy,ix]),status=snap['goal_status'],cmd_age_sim_s=snap.get('cmd_age_sim_s'),stale_command=bool(snap.get('cmd_age_sim_s') is None or snap.get('cmd_age_sim_s',0)>=.8)))
            hd=(current_pose[2]-last_pose[2]+math.pi)%(2*math.pi)-math.pi
            actual_heading_change+=abs(hd)
            actual_forward_motion+=float((p1[0]-p0[0])*math.cos(last_pose[2])+(p1[1]-p0[1])*math.sin(last_pose[2]))
            last_pose=current_pose
            if n_steps%10==0:
                trace.append(dict(t=round(simulator.time,2),x=float(p1[0]),y=float(p1[1]),
                                  v=v,w=w,status=snap['goal_status'],
                                  command_stages=snap.get('cmd_source_counts',{}),
                                  terrain_maps=snap.get('terrain_map_messages',0),
                                  cmd_age_sim_s=snap.get('cmd_age_sim_s'),
                                  stage_last_cmd=snap.get('stage_last_cmd',{}),
             costmap_counts=snap.get('costmap_counts',{}),
             costmap_graded_counts=snap.get('costmap_graded_counts',{}),
                                  yaw=float(current_pose[2])))
            dist=float(np.linalg.norm(p1-np.asarray(world.goal)))
            max_goal_reduction=max(max_goal_reduction,starting_goal_dist-dist)
            if fail:terminal=fail;break
            if dist<1.5:success=True;break
            if snap['goal_status'] and ('exception' in snap['goal_status'] or snap['goal_status']=='rejected'):
                raise RuntimeError('ROS action infrastructure error: '+str(snap['goal_status']))
            if snap['goal_status'] and snap['goal_status']!='succeeded':
                terminal='nav2_'+snap['goal_status'];break
            if snap['goal_status']=='succeeded' and dist>=1.5:
                terminal='nav2_action_success_outside_eval_goal';break
            # The ROS2 planner/controller requires real CPU time; do not speed up simulation behind it.
            elapsed=time.monotonic()-tick_wall
            if elapsed<simulator.control_dt:time.sleep(simulator.control_dt-elapsed)
        if not success and not terminal:terminal='timeout'
        result=dict(arm='nav2_rpp',case=case,success=bool(success),safe=bool(success and simulator.violations==0),
             failure=terminal,time_s=float(simulator.time),distance_m=distance,
             positive_work_j=float(simulator.work.summary(distance,simulator.mass)['positive_work_j']),
             hazard_s=float(simulator.hazard_time),violations=int(simulator.violations),
             max_roll_deg=float(simulator.max_roll),wheel_contact=True,
             physics_sha256=sha(shared),
             wall_s=time.perf_counter()-started,nav2_goal_status=snap['goal_status'] if n_steps else state['goal_status'],
             n_steps=n_steps,nonzero_command_ticks=nonzero_ticks,
             final_goal_distance_m=float(np.linalg.norm(np.asarray(simulator.state()[:2])-np.asarray(world.goal))),
             controller='Nav2 RegulatedPurePursuitController',
             clock='PyBullet /clock: Nav2 sim time, ROS wall-time bridge executor',
             starting_goal_distance_m=starting_goal_dist,max_goal_reduction_m=max_goal_reduction,
             cumulative_abs_heading_change_rad=actual_heading_change,
             signed_body_forward_travel_m=actual_forward_motion,
             rotation_only_ticks=rotation_only_ticks,positive_forward_ticks=positive_forward_ticks,
             reverse_ticks=reverse_ticks,
             nav2_error_code=snap.get('nav2_error_code'),nav2_error_msg=snap.get('nav2_error_msg'),
             cmd_nonzero_counts=snap.get('cmd_nonzero_counts',{}),
             stage_last_cmd=snap.get('stage_last_cmd',{}),
             costmap_counts=snap.get('costmap_counts',{}),
             costmap_graded_counts=snap.get('costmap_graded_counts',{}),
             planner='Nav2 NavfnPlanner A*',trace_1hz=trace,
             information_contract='terrain-informed Nav2; observation-only front end, no evaluator truth',
             sensor_contract=audit,terrain_profile=json.loads(Path(os.environ['NAV2_TERRAIN_PROFILE']).read_text()),
             params_sha256=sha(a.params),map_evidence=map_evidence,
             perception_counters=perception.counters(),
             command_source_counts=snap.get('cmd_source_counts',{}) if n_steps else state.get('cmd_source_counts',{}),
             map_messages=snap.get('terrain_map_messages',0) if n_steps else state.get('terrain_map_messages',0),
             lidar_cloud_messages=snap.get('lidar_3d_cloud_messages',0) if n_steps else state.get('lidar_3d_cloud_messages',0))
        target=Path(a.result);target.parent.mkdir(parents=True,exist_ok=True)
        # Raw truth is written only after execution, in the evaluator archive.
        terrain=dict(soft=world.soft.tolist(),slope=world.slope_deg.tolist(),rock=world.rock.tolist(),hidden=world.hidden.tolist(),hazard=truth_hazard.tolist(),extent=world.extent,start=world.start,goal=world.goal,res=world.res)
        # Nav2 global plans are captured from its real /plan topic by the bridge.
        plans=[]
        plan_file=target.parent/'paths.jsonl'
        if plan_file.exists():
            for line in plan_file.read_text().splitlines():
                try:q=json.loads(line)
                except json.JSONDecodeError:continue
                if q['topic']=='/plan' and q['frame']=='map' and len(q['xy'])>=2:
                    plans.append(dict(t=q['sim_t'],path=q['xy'],version=len(plans),kind='nav2_global'))
        log=dict(diagnostics=ticks,t=[q['post_t'] for q in ticks],x=[q['post_xy'][0] for q in ticks],y=[q['post_xy'][1] for q in ticks],soft_gt=[q['soft'] for q in ticks],slope_gt=[q['slope'] for q in ticks],hazard=[q['hazard'] for q in ticks])
        trace=dict(terrain=terrain,log=log,plans=plans,audit={'sensor_contract':audit})
        trace_target=target.parent/'trace.json';tmp=trace_target.with_suffix('.tmp');tmp.write_text(json.dumps(calibration.clean(trace),allow_nan=False));tmp.replace(trace_target)
        result['stale_command_ticks']=sum(q['stale_command'] for q in ticks)
        result['plan_messages']=len(plans)
        result['sensor_counts_match_schedule']=audit['counts'].get('proprio')==n_steps and audit['counts'].get('lidar')==1+(n_steps+simulator.lidar_every-1)//simulator.lidar_every and audit['counts'].get('semantic_obs')==audit['counts'].get('lidar')

        temp=target.with_suffix('.tmp');temp.write_text(json.dumps(calibration.clean(result),allow_nan=False)+'\n')
        temp.replace(target)
        print(f"Nav2 {case['label']} seed={case['seed']} safe={result['safe']} failure={terminal} sim={simulator.time:.1f}s",flush=True)
    finally:
        if s:
            try:send(s,{'kind':'end'})
            except Exception:pass
            try:s.close()
            except Exception:pass
        if simulator:
            try:simulator.close()
            except Exception:pass
        import signal
        try:os.killpg(bridge.pid,signal.SIGINT)
        except ProcessLookupError:pass
        try:bridge.wait(timeout=10)
        except subprocess.TimeoutExpired:
            try:os.killpg(bridge.pid,signal.SIGKILL)
            except ProcessLookupError:pass
        bridge_f.close()
if __name__=='__main__':
    try:main()
    except Exception:traceback.print_exc();sys.exit(1)
