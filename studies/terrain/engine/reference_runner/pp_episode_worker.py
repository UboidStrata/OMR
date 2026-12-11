#!/usr/bin/env python3
"""One original-Nov16 Unified OMR episode with a selected historic PP controller.

November 18 terrain recipes and wheel-contact simulator are overlaid in memory.
The old OMR planner, belief, decision strategy and mobility remain untouched.
"""
from __future__ import annotations
import argparse, functools, hashlib, importlib.util, json, os, sys, time, traceback
from pathlib import Path

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
sys.path.insert(1,str(HERE.parent))  # Portable simulator asset path

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ('design','output','old-root','new-root'):p.add_argument('--'+arg,required=True)
    p.add_argument('--index',type=int,required=True)
    p.add_argument('--probe',action='store_true')
    a=p.parse_args()
    design=json.loads(Path(a.design).read_text())
    job=design['jobs'][a.index]
    old=Path(a.old_root).resolve();new=Path(a.new_root).resolve()
    if old!=Path(design['old_root']) or new!=Path(design['new_root']):
        raise RuntimeError('Codebase roots differ from frozen study design')
    for key,rel in design['source_files'].items():
        root=old if key.startswith('old:') else new if key.startswith('new:') else HERE
        if sha(root/rel)!=design['source_hashes'][key]:
            raise RuntimeError('Study source changed since prepare: '+key)
    sys.path.insert(0,str(old))
    from omr import sim,runner,calibration,configuration
    from omr import terrain as old_terrain, planner
    # Equal physics: November 18 source executes into the old omr.sim module.
    # All direct imports/references in the old runner use the same class.
    shared_sim=new/'omr/sim.py'
    for rel in ('omr/terrain.py','omr/energy.py','omr/instrumentation.py'):
        if sha(old/rel)!=sha(new/rel):
            raise RuntimeError(f'Physical/sensor prerequisite differs: {rel}')
    from study_runtime import load_wheel_physics
    load_wheel_physics(sim, old, new)
    runner.OffroadSim=functools.partial(sim.OffroadSim,terrain_contact_mode='wheels')
    if sim.OffroadSim._terrain_interaction.__code__.co_filename!=str(shared_sim):
        raise RuntimeError('November 18 wheel-contact code was not installed')
    spec=importlib.util.spec_from_file_location('omr.terrain_experiments',new/'omr/terrain_experiments.py')
    stress=importlib.util.module_from_spec(spec);sys.modules[spec.name]=stress;spec.loader.exec_module(stress)
    case=job['case']
    if case['recipe']=='canonical':
        terrain,physical=calibration.make_world(case['entry'])
    else:
        terrain=stress.make(case['family'],case['seed']);physical=calibration.physical_identity(terrain)
    hidden=hashlib.sha256(terrain.hidden.tobytes()).hexdigest()
    if physical!=case['physical_sha256'] or hidden!=case['hidden_sha256']:
        raise RuntimeError('Generated terrain/visibility does not match frozen case hash')
    # Preserve the literal old Unified repaired defaults, not an updated profile.
    cfg=configuration.load()
    if cfg.get('information_mode','normal')!='normal':
        raise RuntimeError('Policy must not access simulator truth')
    if not cfg.get('allow_revert',True):
        raise RuntimeError('Full OMR strategic revert must remain active')
    controller=job['arm']
    if controller=='original_pp':
        Ctrl=planner.PurePursuit
    elif controller=='improved_pp':
        from improved_pursuit import install
        Ctrl=install()
    elif controller=='hybrid_pp':
        from hybrid_pursuit import install
        Ctrl=install()
    else:raise RuntimeError('Unknown controller arm')
    expected={'original_pp':None,'improved_pp':'adaptive_arc_pp_v1',
              'hybrid_pp':'hybrid_native_arc_watchdog_v1'}[controller]
    if getattr(Ctrl,'controller_id',None)!=expected:
        raise RuntimeError('Controller was not installed as expected')
    if a.probe:
        print(json.dumps(dict(status='probe_ok',arm=controller,case=case['label'],
            wheel_contact=True,physical_sha256=physical,hidden_sha256=hidden,
            controller_id=expected)))
        return
    # Read-only instrumentation of rescue proposals and their final simulator dispatch.
    # It does NOT change any issued command or vehicle motion.
    rescue_events=[]
    dispatch_counts={'rescue_forwarded_exact':0,'rescue_modified_before_sim':0,'rescue_proposal_unforwarded':0}
    if controller=='hybrid_pp':
        original_step=Ctrl.step
        native_set_cmd=sim.OffroadSim.set_cmd
        pending={'request':None}
        def step_with_trace(self, pose, path_xy, belief=None, speed_scale=1., reverse_ok=False):
            before=dict(Ctrl._counters)
            v,w,idx=original_step(self,pose,path_xy,belief,speed_scale=speed_scale,reverse_ok=reverse_ok)
            after=dict(Ctrl._counters)
            if after.get('rescue_windows_started',0)>before.get('rescue_windows_started',0):
                rescue_events.append(dict(event='fallback_started',t_sim=None,
                    controller_tick=getattr(self,'_hybrid_call_count',None),
                    x=float(pose[0]),y=float(pose[1]),
                    reason=str(getattr(self,'_hybrid_initial_reason',None)),
                    v=None,w=None))
            if after.get('rescue_commands',0)>before.get('rescue_commands',0):
                pending['request']=(float(v),float(w))
                rescue_events.append(dict(event='rescue_proposed',t_sim=None,
                    controller_tick=getattr(self,'_hybrid_call_count',None),
                    x=float(pose[0]),y=float(pose[1]),
                    reason=str(getattr(self,'_hybrid_initial_reason',None)),
                    v=float(v),w=float(w)))
            if after.get('watchdog_vetoes',0)>before.get('watchdog_vetoes',0):
                rescue_events.append(dict(event='watchdog_veto',t_sim=None,
                    controller_tick=getattr(self,'_hybrid_call_count',None),
                    x=float(pose[0]),y=float(pose[1]),reason='no_progress_or_budget',
                    v=float(v),w=float(w)))
            return v,w,idx
        def set_cmd_with_trace(self,v,w):
            request=pending['request']
            pending['request']=None
            if request is not None:
                exact=abs(float(v)-request[0])<1.e-8 and abs(float(w)-request[1])<1.e-8
                key='rescue_forwarded_exact' if exact else 'rescue_modified_before_sim'
                dispatch_counts[key]+=1
                rescue_events.append(dict(event='rescue_forwarded' if exact else 'rescue_modified',
                    t_sim=float(self.time),controller_tick=None,x=None,y=None,
                    reason='final_command',v=float(v),w=float(w)))
            return native_set_cmd(self,v,w)
        Ctrl.step=step_with_trace
        sim.OffroadSim.set_cmd=set_cmd_with_trace
    started=time.perf_counter()
    result,log,_=runner.run_episode(kind='feshfesh',seed=case['seed'],strategy='omr',
        cfg=cfg,terrain_override=terrain,sensor_seed=case['sensor_seed'],
        max_time=design['horizon_s'],with_texture=False,diagnostics=False)
    # Native result violations use the same truth definition across arms.
    if not isinstance(result.get('success'),bool) or not isinstance(result.get('violations'),int):
        raise RuntimeError('Missing native success or violation counters')
    if not log.get('t'):raise RuntimeError('Empty native trajectory log')
    stats={}
    if controller=='hybrid_pp':
        stats=Ctrl.report()
        if pending['request'] is not None: dispatch_counts['rescue_proposal_unforwarded']+=1
        stats.update(dispatch_counts)
    elif controller=='improved_pp':stats={}
    row=dict(status='complete',job_id=a.index,arm=controller,case=case,
        common_contact='wheels',simulator_sha256=sha(shared_sim),
        physical_sha256=physical,hidden_sha256=hidden,
        controller_id=expected,controller_stats=stats,
        success=bool(result['success']),safe=bool(result['success'] and result['violations']==0),
        result=result,wall_s=time.perf_counter()-started,
        source_hashes=design['source_hashes'],rescue_events=rescue_events)
    target=Path(a.output);target.parent.mkdir(parents=True,exist_ok=True)
    tmp=target.with_name(target.name+f'.tmp.{os.getpid()}')
    tmp.write_text(json.dumps(calibration.clean(row),allow_nan=False)+'\n')
    os.replace(tmp,target)
    print(f"{controller} {case['label']} seed={case['seed']} goal={result['success']} "
          f"safe={row['safe']} failure={result.get('failure')} wall={row['wall_s']:.1f}s",flush=True)

if __name__=='__main__':
    try:main()
    except Exception:
        traceback.print_exc();sys.exit(1)
