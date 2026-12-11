"""Launch original worker in process with guarded modifications and passive traces."""
import os,sys,json
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
sys.path.insert(0,str(HERE.parent))
worker=HERE/'reference_runner/pp_episode_worker.py'
source=worker.read_text()
def change(old,new):
    global source
    if source.count(old)!=1:raise RuntimeError('Native worker source anchor mismatch: '+old)
    source=source.replace(old,new)
change("    if case['recipe']=='canonical':", "    if case['recipe']=='selective_ladder':\n        from ladder import make\n        terrain=make(stress,case['seed'],case['family']);physical=calibration.physical_identity(terrain)\n    elif case['recipe']=='frozen_sand_bank':\n        from terrain_bank import native_terrain\n        terrain=native_terrain(case);physical=calibration.physical_identity(terrain)\n    elif case['recipe']=='canonical':")
change('    cfg=configuration.load()', '''    from mechanisms import install_profile
    profile=json.loads(Path(os.environ['SELECTIVE_PROFILE']).read_text())
    cfg=configuration.load(overrides=profile['overrides'])
    audit=dict(gate_transitions=[],gate_ticks=[],propagation_suppressed=[],margin_events=[])
    install_profile(profile,audit,cfg)
    from roaming_memory import install as install_roaming
    finish_roaming=install_roaming(profile,audit,cfg)''')
change("    if not cfg.get('allow_revert',True):\n        raise RuntimeError('Full OMR strategic revert must remain active')", "    if cfg.get('mobility_return_scope') != 'independent' or cfg.get('feasibility_mode') != 'checked' or not cfg.get('mobility_guard'):\n        raise RuntimeError('Shared physical recovery/checked safety contract violated')")
change("strategy='omr',", "strategy=profile['strategy'],")
change('    started=time.perf_counter()\n', '''    from observation_audit import install_sensor_audit
    audit["sensor_contract"]=install_sensor_audit(sim.OffroadSim)
    original_run=runner.run_episode
    def capture(*args,**kwargs):
        plans=[]
        belief_frames=[]
        camera_dir=os.environ.get('SAND_CAMERA_DIR')
        camera_failed=False
        if camera_dir:
            from PIL import Image
            camera_dir=Path(camera_dir);camera_dir.mkdir(parents=True,exist_ok=True)
        def frame(simulator,belief,strat,log,k):
            nonlocal camera_failed
            if camera_dir and not camera_failed and k%2==0:
                try:
                    rgb=simulator.camera(width=480,height=320,mode='chase')
                    Image.fromarray(rgb).save(camera_dir/f'frame_{k//2:06d}.jpg',quality=85)
                except Exception as exc:
                    camera_failed=True
                    (camera_dir/'error.txt').write_text(repr(exc))
            if finish_roaming is not None and k%20==0: finish_roaming.snapshot(float(simulator.time))
            plan=strat.plan
            if os.environ.get("BELIEF_NPZ"):
                from belief_visuals import snapshot
                snapshot(belief,strat,simulator,log,k,belief_frames,cfg,10)
            if not plans or plans[-1]['version']!=strat.plan_version:
                plans.append(dict(t=float(simulator.time),version=strat.plan_version,kind=getattr(plan,'kind',None),path=plan.path_xy.tolist() if plan is not None else []))
        kwargs.update(diagnostics=True,frame_cb=frame,frame_every=1)
        if camera_dir: kwargs['with_texture']=True
        result,log,terrain=original_run(*args,**kwargs)
        if finish_roaming is not None: finish_roaming(log)
        # Keep complete decisions and motion samples. Drop duplicated per-tick
        # diagnostic candidate path data only after saving decisions separately.
        plans=[dict(t=q["t"],version=q["version"],kind=q["kind"],path=q["path"]) for q in audit["commit_diagnostics"]] or plans
        data=dict(log=log,plans=plans,audit=audit,terrain=dict(soft=terrain.soft.tolist(),rock=terrain.rock.tolist(),hidden=terrain.hidden.tolist(),slope=terrain.slope_deg.tolist(),hazard=terrain.hazard.tolist(),extent=terrain.extent,start=terrain.start,goal=terrain.goal,res=terrain.res))
        target=Path(os.environ['SELECTIVE_TRACE']);tmp=target.with_suffix('.tmp');tmp.write_text(json.dumps(calibration.clean(data),allow_nan=False));os.replace(tmp,target)
        if os.environ.get("BELIEF_NPZ"):
            import numpy as np
            if not belief_frames: raise RuntimeError("No belief snapshots")
            np.savez_compressed(os.environ["BELIEF_NPZ"], **{key:np.asarray([f[key] for f in belief_frames]) for key in belief_frames[0]})
        return result,log,terrain
    runner.run_episode=capture
    started=time.perf_counter()
''')
change('    target=Path(a.output);','    row["selective_profile"]=profile\n    target=Path(a.output);')
sys.argv[0]=str(worker)
exec(compile(source,str(worker),'exec'),{'__file__':str(worker),'__name__':'__main__'})
