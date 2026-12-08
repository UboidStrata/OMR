"""Run independent learners in bounded processes; preserve each learner's update schedule."""
from pathlib import Path
import itertools
import json
import os
import signal
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from omr import calibration as c
from omr.runtime import destination,workers
from omr.progress import BatchProgress
from omr.rl_support import latest


def has_checkpoint(directory):
    """The atomic bundles, rather than the convenience pointer, are authoritative."""
    try:latest(directory)
    except ValueError:return False
    return True


def run(args):
    if len(set(args.algorithms))!=len(args.algorithms) or len(set(args.training_seeds))!=len(args.training_seeds):
        raise ValueError('Algorithms and training seeds must be unique')
    if 'ppo' in args.algorithms and args.transitions%64:raise ValueError('PPO needs a transition budget divisible by 64')
    root=destination(args.out,resume=args.resume);jobs=list(itertools.product(args.algorithms,args.training_seeds))
    count=workers(args.workers,len(jobs))
    if args.device in ('cuda','auto'):count=1
    print(f'Output {root}',file=sys.stderr,flush=True)
    active={};remaining=list(jobs);completed=[]
    with BatchProgress('Training batch',len(jobs)*args.transitions,workers=count) as progress:
        try:
            while active or remaining:
                while remaining and len(active)<count:
                    algorithm,seed=remaining.pop(0)
                    plan_path=root/'batch_plan.json'
                    plan=c.read_json(plan_path) if plan_path.exists() else {}
                    key=f'{algorithm}_{seed}';out=root/plan.get(key,key)
                    saved=has_checkpoint(out)
                    if out.exists() and not saved:
                        number=1
                        while (root/f'{key}_restart_{number}').exists():number+=1
                        out=root/f'{key}_restart_{number}'
                    plan[key]=out.name;c.write_json(plan_path,plan)
                    command=[sys.executable,str(Path(__file__).with_name('learn_parameters.py')),'train',
                        '--algorithm',algorithm,'--training-seed',str(seed),'--seed0',str(args.seed0),
                        '--worlds',str(args.worlds),'--transitions',str(args.transitions),'--device',args.device,
                        '--checkpoint-every',str(args.checkpoint_every),'--torch-threads',str(args.torch_threads),
                        '--cfg-file',args.cfg_file,'--out',str(out),'--batch-child',
                        '--energy-coefficient',str(args.energy_coefficient),'--reward-mode',args.reward_mode]
                    if args.work_scale_j is not None:command+=['--work-scale-j',str(args.work_scale_j)]
                    if args.resume and saved:command+=['--resume']
                    log=(root/f'{algorithm}_{seed}.log').open('a')
                    env={**os.environ,'OMP_NUM_THREADS':str(args.torch_threads),'MKL_NUM_THREADS':str(args.torch_threads)}
                    process=subprocess.Popen(command,stdout=log,stderr=log,env=env)
                    active[process.pid]=(process,log,out,algorithm,seed)
                done_steps=sum(x['transitions'] for x in completed)
                for pid,(process,log,out,algorithm,seed) in list(active.items()):
                    state={}
                    try:state=c.read_json(out/'progress.json')
                    except (FileNotFoundError,json.JSONDecodeError):pass
                    code=process.poll()
                    if code is None:done_steps+=min(args.transitions,state.get('transitions',0));continue
                    log.close();del active[pid]
                    row=dict(algorithm=algorithm,training_seed=seed,exit_code=code,
                             transitions=state.get('transitions',0),out=str(out))
                    completed.append(row);done_steps+=row['transitions']
                    if code:
                        tail=(root/f'{algorithm}_{seed}.log').read_text().splitlines()[-8:]
                        print('\n'+'\n'.join(tail),file=sys.stderr)
                progress.update(f'{len(completed)}/{len(jobs)} learners finished',advance=done_steps-progress.done)
                if active:time.sleep(.2)
        except KeyboardInterrupt:
            print('\nRequesting rollout-boundary checkpoints',file=sys.stderr,flush=True)
            for process,_,_,_,_ in active.values():process.send_signal(signal.SIGINT)
            while any(process.poll() is None for process,_,_,_,_ in active.values()):
                progress.detail='Saving checkpoints';progress.render();time.sleep(.2)
            for _,log,_,_,_ in active.values():log.close()
            c.write_json(root/'batch.json',dict(status='interrupted',completed=completed));return 130
    c.write_json(root/'batch.json',dict(status='complete',completed=completed))
    return 2 if any(x['exit_code'] for x in completed) else 0


if __name__=='__main__':
    from scripts.learn_parameters import main
    raise SystemExit(main(['train-many',*sys.argv[1:]]))
