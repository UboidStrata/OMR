#!/usr/bin/env python3
"""Train, check, or evaluate SAC, TD3, and PPO on the bounded parameter task."""

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from omr import benchmarking as b
from omr import configuration
from omr import calibration as c
from omr.learning import (
    FEATURE_NAMES,
    OBSERVATION_VERSION,
    TASK_VERSION,
    ParameterTask,
    gym_environment,
    require_disjoint_worlds,
)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument("command", choices=("check", "train", "evaluate", "train-many"))
    parser.add_argument("--algorithm", choices=("sac", "td3", "ppo"), default="sac")
    parser.add_argument(
        "--cfg-file",
        default=str(ROOT / "configs/repaired_default.json"),
    )
    parser.add_argument("--out", required=True)
    parser.add_argument("--checkpoint")
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cpu")
    parser.add_argument("--training-seed", type=int, default=0)
    parser.add_argument("--seed0", type=int, default=920000)
    parser.add_argument("--worlds", type=int, default=4)
    parser.add_argument("--transitions", type=int, default=1024)
    parser.add_argument("--energy-coefficient", type=float, default=0.0)
    parser.add_argument("--reward-mode",choices=("legacy","capped_time"),default="legacy")
    parser.add_argument("--work-scale-j", type=float)

    parser.add_argument("--workers",type=int,default=1)
    parser.add_argument("--algorithms",nargs='+',choices=("sac","td3","ppo"),default=["sac"])
    parser.add_argument("--training-seeds",nargs='+',type=int,default=[0])
    parser.add_argument("--checkpoint-every",type=int,default=512)
    parser.add_argument("--resume",action="store_true")
    parser.add_argument("--constant",action="store_true",help="Evaluate the initial static parameter setting without a trained actor")
    parser.add_argument("--torch-threads",type=int,default=1)
    parser.add_argument("--batch-child",action="store_true",help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if min(args.workers,args.checkpoint_every,args.torch_threads)<1:parser.error("Workers, checkpoint interval and thread count must be positive")

    if args.worlds < 1 or args.transitions < 1:
        parser.error("worlds and transitions must be positive")

    if args.command == "train" and args.algorithm == "ppo":
        if args.transitions % 64:
            parser.error(
                "PPO transitions must be a multiple of 64; "
                "partial rollouts would exceed the declared budget"
            )

    if args.command == "evaluate" and not (args.checkpoint or args.constant or args.resume):
        parser.error("evaluate requires --checkpoint, --constant, or --resume")

    if args.command != "evaluate" and args.checkpoint:
        parser.error(
            "--checkpoint is an evaluation input; "
            "training starts a new independent run"
        )
    if args.constant and args.checkpoint:parser.error("Choose a checkpoint or --constant")
    if args.constant and args.command!='evaluate':parser.error('--constant is only valid for evaluation')

    return args


def resolve_device(requested, torch):
    available = torch.cuda.is_available()

    if requested == "cuda" and not available:
        raise RuntimeError(
            "CUDA was requested, but PyTorch cannot access a CUDA GPU. "
            "Check the PyTorch build, NVIDIA driver, and GPU visibility."
        )

    if requested == "auto":
        return "cuda" if available else "cpu"

    return requested


def validate_checkpoint(args, metadata, cases):
    """Validate the task and evaluation split, then recover the saved algorithm."""
    checkpoint = Path(args.checkpoint)
    saved = c.read_json(checkpoint.parent / "metadata.json")
    if saved.get("task_version") != TASK_VERSION:
        raise ValueError("Checkpoint uses a different navigation task; keep it as historical evidence and train on the repaired task")

    for key in (
        "cfg",
        "observation_version",
        "features",
        "history",
        "action_bounds",
        "reward",
    ):
        # JSON arrays and tuple feature names have equivalent wire meaning.
        if c.digest(saved[key]) != c.digest(metadata[key]):
            raise ValueError(f"Checkpoint task mismatch: {key}")


    require_disjoint_worlds(saved["cases"],cases)

    args.algorithm = saved["algorithm"]
    metadata.update(
        algorithm=args.algorithm,
        policy_training_seed=saved["training_seed"],
        checkpoint=str(checkpoint),
        training_source=saved["source"],
        controller_kind=args.algorithm+'_parameters',
    )


def check_task(env, cases, cfg, target, check_env):
    """Check the Gymnasium API and constant-action native equivalence."""
    import numpy as np

    from omr.calibration import make_world
    from omr.contracts import PARAMETER_BOUNDS
    from omr.runner import run_episode

    check_env(env, warn=True)
    # Release the checker environment before creating another physics task.
    env.close()

    world = cases[0]
    terrain, _ = make_world(world)

    reference, reference_log, _ = run_episode(
        kind="feshfesh",
        seed=world["layout"]["seed"],
        cfg=cfg,
        terrain_override=terrain,
        sensor_seed=world["sensor_seed"],
    )

    values = [cfg["lam_plan"], cfg["switch_margin_s"]]
    action = np.array(
        [
            2 * (value - low) / (high - low) - 1
            for value, (low, high) in zip(values, PARAMETER_BOUNDS)
        ],
        dtype=np.float32,
    )

    control = ParameterTask([world], cfg)

    try:
        control.reset()
        while not control.finished:
            control.step(action)

        result, log, _ = control.session.outcome

        def physical_digest(result, log):
            return c.digest(
                {
                    "result": {
                        key: value
                        for key, value in result.items()
                        if key != "wall"
                    },
                    "log": log,
                }
            )

        if physical_digest(reference, reference_log) != physical_digest(result, log):
            raise RuntimeError("Constant-action native equivalence failed")
    finally:
        control.close()

    c.write_json(
        target / "check.json",
        dict(
            status="passed",
            gymnasium_api=True,
            constant_action_native_equivalence=True,
            case=world,
        ),
    )


def train(args, env, task, target, model_class, device):
    from stable_baselines3.common.callbacks import BaseCallback
    from omr.rl_support import latest,train_with_evidence,align_training_records,restore_random_state
    if args.resume:
        bundle,state=latest(target)
        model=model_class.load(bundle/'policy.zip',env=env,device=device)
        if state['replay_buffer']:model.load_replay_buffer(bundle/'replay.pkl')
        task.resume_index=state['next_case_index'];task.training_seed=state['training_seed']
        restore_random_state(state.get('rng'))
        if args.transitions<model.num_timesteps:raise ValueError('Target transitions precede the saved checkpoint')
        align_training_records(target,model.num_timesteps)
    else:
        common=dict(seed=args.training_seed,device=device,verbose=0,policy_kwargs=dict(net_arch=[64,64]))
        if args.algorithm=='ppo':model=model_class('MlpPolicy',env,n_steps=64,batch_size=64,**common)
        else:
            extra={}
            if args.algorithm=='td3':
                import numpy as np
                from stable_baselines3.common.noise import NormalActionNoise
                extra['action_noise']=NormalActionNoise(np.zeros(2),.1*np.ones(2))
            model=model_class('MlpPolicy',env,learning_starts=256,batch_size=64,buffer_size=100000,**extra,**common)
    return train_with_evidence(args,model,task,target,BaseCallback)


_evaluation_models={}


def evaluate_job(payload):
    checkpoint,algorithm,case,cfg,device,seed=payload
    import numpy as np
    task=ParameterTask([case],cfg,training_seed=seed)
    try:
        if checkpoint:
            from stable_baselines3 import SAC,TD3,PPO
            import torch
            torch.set_num_threads(1)
            key=(checkpoint,algorithm,device)
            if key not in _evaluation_models:
                _evaluation_models[key]=dict(sac=SAC,td3=TD3,ppo=PPO)[algorithm].load(checkpoint,device=device)
            model=_evaluation_models[key]
        else:model=None
        obs,_=task.reset()
        bounds=((0.,1.4),(1.5,6.))
        values=(cfg['lam_plan'],cfg['switch_margin_s'])
        action=np.array([2*(v-lo)/(hi-lo)-1 for v,(lo,hi) in zip(values,bounds)],np.float32)
        while not task.finished:
            if model is not None:action,_=model.predict(obs,deterministic=True)
            obs,_,_,_,info=task.step(action)
        result,_,terrain=task.session.outcome
        return dict(case=case,result=result,strategy=algorithm+'_parameters' if model else 'static_parameters',
                    status='complete',physical_sha256=c.physical_identity(terrain),
                    actual_source_sha256=c.source_identity()['sha256'])
    except Exception as error:
        import traceback
        return dict(case=case,status='error',error=str(error),traceback=traceback.format_exc())
    finally:task.close()


def evaluate(args, cases, cfg, target, device):
    from omr.runtime import workers,native_logs,record_stream
    from omr.progress import BatchProgress
    import multiprocessing as mp
    import json
    path=target/'evaluation_episodes.jsonl'
    previous={r['case']['id']:r for r in c.read_attempts(path)}
    pending=[case for case in cases if case['id'] not in previous or previous[case['id']]['status']!='complete']
    count=workers(args.workers,len(pending))
    if device=='cuda':count=min(count,1)
    if pending:
        payloads=[(args.checkpoint,args.algorithm,case,cfg,device,args.training_seed) for case in pending]
        with native_logs(target),mp.get_context('spawn').Pool(count) as pool,record_stream(path) as stream,BatchProgress('Evaluation',len(cases),done=len(cases)-len(pending),workers=count) as progress:
            for row in pool.imap_unordered(evaluate_job,payloads):
                stream.write(json.dumps(c.clean(row),allow_nan=False)+'\n');stream.flush();previous[row['case']['id']]=row
                outcome='error' if row['status']!='complete' else 'goal' if row['result']['safe_success'] else 'failed'
                progress.update(f"{row['case']['world_block']} {outcome}",outcome)
    outcomes=[previous[case['id']] for case in cases]
    c.write_json(target/'evaluation.json',dict(results=outcomes,episodes=len(outcomes),
        safe_goals=sum(x.get('result',{}).get('safe_success',False) for x in outcomes),
        software_errors=sum(x['status']!='complete' for x in outcomes),learning_enabled=False))
    return 2 if any(x['status']!='complete' for x in outcomes) else 0


def main(argv=None):
    args = parse_args(argv)
    if args.command=='train-many':
        from scripts.train_batch import run
        return run(args)

    from omr.progress import message
    if not args.batch_child:message("Loading")
    try:
        import stable_baselines3 as sb3
        import torch
        from stable_baselines3 import PPO, SAC, TD3
        from stable_baselines3.common.env_checker import check_env
    except ImportError as error:
        raise RuntimeError(
            "Use the optional learning environment; see docs/USAGE.md"
        ) from error

    if not c.doctor()["ready_for_physics"]:
        raise RuntimeError("Native dependencies are missing")

    # The check command exercises the environment, not a neural network.
    device = None if args.command == "check" else resolve_device(args.device, torch)

    torch.set_num_threads(args.torch_threads)
    cfg = configuration.load(args.cfg_file)
    cases = b.canonical_cases(args.seed0, args.worlds)
    from omr.runtime import destination
    target = destination(args.out,resume=args.resume)
    message(f"Output {target}")
    prior=None
    if args.resume:
        prior=c.read_json(target/'metadata.json')
        if prior.get('task_version') != TASK_VERSION or prior.get('observation_version') != OBSERVATION_VERSION:
            raise ValueError('This checkpoint uses a different navigation task; start a new learner folder')
        cfg=prior['cfg'];cases=prior['cases'];args.algorithm=prior['algorithm']
        args.training_seed=prior['training_seed']
        args.reward_mode=prior['reward'].get('mode','legacy')
        args.energy_coefficient=prior['reward']['energy_coefficient']
        args.work_scale_j=prior['reward']['work_scale_j']
        # Validate after reading the saved algorithm too. A resumed PPO run
        # must obey the same rollout budget rule as a fresh PPO run.
        if args.command=='train' and args.algorithm=='ppo' and args.transitions%64:
            raise ValueError('PPO transitions must be a multiple of 64')
        if prior.get('purpose')!=args.command:
            raise ValueError('Resume the same command as the original run')

    runtime = dict(
        requested_device=args.device,
        resolved_device=device,
        torch_version=str(torch.__version__),
        stable_baselines3_version=sb3.__version__,
        torch_cuda_version=torch.version.cuda,
    )
    if device == "cuda":
        runtime["gpu_name"] = torch.cuda.get_device_name(
            torch.cuda.current_device()
        )

    metadata = dict(
        source=c.source_identity(),
        task_version=TASK_VERSION,
        environment=c.environment(),
        runtime=runtime,
        algorithm=args.algorithm,
        cfg=cfg,
        cases=cases,
        training_seed=args.training_seed,
        observation_version=OBSERVATION_VERSION,
        features=FEATURE_NAMES,
        history=3,
        action_interval_s=2.0,
        action_bounds=[[0.0, 1.4], [1.5, 6.0]],
        reward=dict(
            goal=10.0,
            failure=-10.0,
            time_scale_s=160.0,
            energy_coefficient=args.energy_coefficient,
            work_scale_j=args.work_scale_j,
            route_change=0.01,
        ),
        purpose=args.command,
        controller_kind='static_parameters' if args.constant else args.algorithm+'_parameters',
        torch_threads=args.torch_threads,
        simulator_restart_on_resume=True,
    )

    if args.reward_mode!='legacy':metadata['reward']['mode']=args.reward_mode
    if args.checkpoint and not args.resume:
        validate_checkpoint(args, metadata, cases)
        import shutil
        shutil.copyfile(args.checkpoint,target/'actor.zip.tmp')
        (target/'actor.zip.tmp').replace(target/'actor.zip')
        args.checkpoint=str(target/'actor.zip')
        metadata['frozen_actor']='actor.zip'
    elif args.command=='evaluate' and args.resume and not args.constant:
        args.checkpoint=str(target/'actor.zip')
        if not Path(args.checkpoint).is_file():raise ValueError('The frozen actor is missing from this evaluation')
    if args.resume:
        if prior.get('controller_kind',metadata['controller_kind'])!=metadata['controller_kind']:
            raise ValueError('Resume controller differs')
        for key in ('cfg','cases','algorithm','training_seed','features','history','action_bounds','reward'):
            if c.digest(prior[key])!=c.digest(metadata[key]):raise ValueError('Resume task differs: '+key)
        for key in ('policy_training_seed','checkpoint','training_source','frozen_actor'):
            if key in prior:metadata[key]=prior[key]

    models = dict(sac=SAC, td3=TD3, ppo=PPO)

    task = ParameterTask(
        cases,
        cfg,
        training_seed=args.training_seed,
        energy_coefficient=args.energy_coefficient,
        work_scale_j=args.work_scale_j,
        reward_mode=args.reward_mode,
    )

    try:
        env = gym_environment(task)
    except Exception:
        task.close()
        raise

    from omr.runtime import native_logs
    native_scope=native_logs(target);native_scope.__enter__()
    try:
        target.mkdir(parents=True,exist_ok=True)
        c.write_json(target / ("resume_metadata.json" if args.resume else "metadata.json"), metadata)

        if args.command == "check":
            check_task(env, cases, cfg, target, check_env)
        elif args.command == "train":
            with c.run_lock(target):return train(args, env, task, target, models[args.algorithm], device)
        else:
            with c.run_lock(target):return evaluate(args,cases,cfg,target,device)
    finally:
        try:env.close()
        finally:native_scope.__exit__(None,None,None)

    message("Done",stream=sys.stdout)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, RuntimeError, FileNotFoundError) as error:
        print(str(error), file=sys.stderr)
        raise SystemExit(2)
