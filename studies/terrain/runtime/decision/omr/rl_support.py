"""Consistent rollout-boundary checkpoints and streamed training evidence."""
from pathlib import Path
import json
import os
import random
import shutil
import signal
import sys
import time
import uuid
from . import calibration as c
from .progress import BatchProgress


class TrainingStopped(Exception):pass


def random_state():
    """Save optimizer/exploration RNGs without importing optional torch."""
    import numpy as np
    name,keys,pos,has_gauss,cached=np.random.get_state()
    state=dict(schema=1,python=random.getstate(),numpy=[name,keys.tolist(),pos,has_gauss,cached])
    torch=sys.modules.get('torch')
    if torch is not None:
        state['torch_cpu']=torch.get_rng_state().tolist()
        if torch.cuda.is_available() and torch.cuda.is_initialized():
            state['torch_cuda']=[x.tolist() for x in torch.cuda.get_rng_state_all()]
    return state


def restore_random_state(state):
    """Resume stochastic streams; the physical episode still starts anew."""
    if state is None:return False  # Older checkpoints did not save RNG state.
    if state.get('schema')!=1:raise ValueError('Unsupported checkpoint RNG schema')
    import numpy as np
    version,keys,gaussian=state['python']
    random.setstate((version,tuple(keys),gaussian))
    name,keys,pos,has_gauss,cached=state['numpy']
    np.random.set_state((name,np.asarray(keys,dtype=np.uint32),pos,has_gauss,cached))
    if 'torch_cpu' in state:
        import torch
        torch.set_rng_state(torch.tensor(state['torch_cpu'],dtype=torch.uint8))
        if state.get('torch_cuda') and torch.cuda.is_available():
            if len(state['torch_cuda'])!=torch.cuda.device_count():
                raise ValueError('Checkpoint CUDA RNG device count differs; resume on the saved device layout')
            torch.cuda.set_rng_state_all([torch.tensor(x,dtype=torch.uint8) for x in state['torch_cuda']])
    return True


def checkpoint(model, task, directory):
    """Publish a complete weights/optimizer/replay bundle before moving latest."""
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    temporary=directory/('.pending_'+uuid.uuid4().hex)
    temporary.mkdir()
    final=directory/f'step_{model.num_timesteps:010d}'
    try:
        model.save(temporary/'policy.zip')
        replay=hasattr(model,'save_replay_buffer')
        if replay:model.save_replay_buffer(temporary/'replay.pkl')
        metadata=directory.parent/'metadata.json'
        if metadata.is_file():shutil.copyfile(metadata,temporary/'metadata.json')
        state=dict(transitions=model.num_timesteps,next_case_index=task.index,
                   training_seed=task.training_seed,replay_buffer=replay,
                   gradient_updates=getattr(model,'_n_updates',None),
                   rng=random_state(),
                   restart='New episode; RNG streams restored, but simulator state and in-progress episode are not restored; not bitwise trajectory continuation')
        c.write_json(temporary/'state.json',state)
        # Checkpoints are infrequent and must survive an abrupt restart.
        for file in temporary.iterdir():
            with file.open('rb') as stream:os.fsync(stream.fileno())
        fd=os.open(temporary,os.O_RDONLY)
        try:os.fsync(fd)
        finally:os.close(fd)
        if final.exists():
            # A completed bundle at this step is already consistent.
            shutil.rmtree(temporary)
        else:temporary.replace(final)
        c.write_json(directory/'latest.json',dict(directory=final.name,**state))
        with (directory/'latest.json').open('rb') as stream:os.fsync(stream.fileno())
        fd=os.open(directory,os.O_RDONLY)
        try:os.fsync(fd)
        finally:os.close(fd)
        for old in sorted(directory.glob('step_*'))[:-2]:shutil.rmtree(old)
        return final
    except BaseException:
        if temporary.exists():shutil.rmtree(temporary)
        raise


def latest(directory):
    root=Path(directory)/'checkpoints'
    # The pointer is a convenience. A power loss during its publication must
    # not make already complete, atomically renamed bundles inaccessible.
    for bundle in sorted(root.glob('step_*'),reverse=True):
        if not bundle.is_dir():continue
        try:
            state=c.read_json(bundle/'state.json')
            if bundle.name!=f"step_{int(state['transitions']):010d}":continue
            if (bundle/'policy.zip').is_file() and (not state['replay_buffer'] or (bundle/'replay.pkl').is_file()):
                return bundle,state
        except (OSError,ValueError,KeyError,TypeError):continue
    raise ValueError('No complete checkpoint bundle is available')


def align_training_records(directory, transitions):
    """Keep a resumed learning curve on its saved branch; retain lost work separately."""
    from .runtime import record_stream,output_file
    directory=Path(directory);path=directory/'training_episodes.jsonl'
    if not path.exists():return None
    with record_stream(path):pass  # Preserve and repair a torn last write first.
    rows=c.read_attempts(path)
    retained=[r for r in rows if r['training_step']<=transitions]
    interrupted=[r for r in rows if r['training_step']>transitions]
    if not interrupted:return None
    archived=output_file(directory/f'interrupted_after_step_{transitions:010d}.jsonl')
    def write(stream,records):
        for row in records:stream.write(json.dumps(row,allow_nan=False)+'\n')
        stream.flush();os.fsync(stream.fileno())
    with archived.open('w') as stream:write(stream,interrupted)
    temporary=path.with_name(path.name+'.resume.tmp')
    with temporary.open('w') as stream:write(stream,retained)
    temporary.replace(path)
    fd=os.open(directory,os.O_RDONLY)
    try:os.fsync(fd)
    finally:os.close(fd)
    return archived


def train_with_evidence(args, model, task, target, base_callback):
    """Save between rollouts, after the previous optimizer update completed."""
    target=Path(target);requested=[False];previous={};start=time.perf_counter()
    status='trained';last_saved=model.num_timesteps;last_report=0.;completed=0
    def stop(signum,frame):
        if requested[0]:raise KeyboardInterrupt
        requested[0]=True
    for sig in (signal.SIGINT,signal.SIGTERM):
        previous[sig]=signal.getsignal(sig);signal.signal(sig,stop)
    class EvidenceCallback(base_callback):
        def _on_rollout_start(self):
            nonlocal last_saved
            if self.model.num_timesteps-last_saved>=args.checkpoint_every or requested[0]:
                episodes.flush();os.fsync(episodes.fileno())
                checkpoint(self.model,task,target/'checkpoints');last_saved=self.model.num_timesteps
            if requested[0]:raise TrainingStopped()
        def _on_step(self):
            nonlocal last_report,completed
            now=time.perf_counter();outcome=None
            for info in self.locals.get('infos',[]):
                if 'result' not in info:continue
                completed+=1;r=info['result'];outcome='goal' if r['safe_success'] else 'failed'
                episodes.write(json.dumps(c.clean(dict(training_step=self.model.num_timesteps,
                    case=info['case'],result=r,training_return=info.get('episode_return'),
                    parameter_decisions=info.get('episode_decisions'))),allow_nan=False)+'\n');episodes.flush()
            progress.update(f'{args.algorithm} episodes {completed}',outcome,
                            advance=self.model.num_timesteps-progress.done)
            if now-last_report>=2.:
                c.write_json(target/'progress.json',dict(transitions=self.model.num_timesteps,
                    target=args.transitions,episodes=completed,elapsed_s=now-start,status='training'))
                last_report=now
            return True
    try:
        from .runtime import record_stream
        with record_stream(target/'training_episodes.jsonl') as episodes,BatchProgress(
                args.algorithm.upper(),args.transitions,done=model.num_timesteps,workers=1,
                quiet=getattr(args,'batch_child',False)) as progress:
            try:
                remaining=args.transitions-model.num_timesteps
                if remaining>0:model.learn(total_timesteps=remaining,reset_num_timesteps=False,
                                           callback=EvidenceCallback(),log_interval=None)
            except TrainingStopped:status='interrupted'
            if status=='trained':
                episodes.flush();os.fsync(episodes.fileno())
                bundle=checkpoint(model,task,target/'checkpoints')
                shutil.copyfile(bundle/'policy.zip',target/'policy.zip.tmp')
                (target/'policy.zip.tmp').replace(target/'policy.zip')
            progress.detail=status
    finally:
        for sig,handler in previous.items():signal.signal(sig,handler)
    state=dict(transitions=model.num_timesteps,status=status,elapsed_s=time.perf_counter()-start,
               gradient_updates=getattr(model,'_n_updates',None),
               learning_started=bool(getattr(model,'_n_updates',0)),
               checkpoint='checkpoints/latest.json',qualification='Training evidence; frozen evaluation required')
    c.write_json(target/'training.json',state);c.write_json(target/'progress.json',state)
    return 130 if status=='interrupted' else 0
