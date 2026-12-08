#!/usr/bin/env python3
"""Exercise a saved/restarted SAC learner with 320 total transitions."""
import argparse
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from omr.runtime import destination, native_logs
from omr.progress import BatchProgress, aggregate_progress
from omr import calibration as c
from omr.rl_support import latest
from scripts.learn_parameters import main as learn

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',default='results/learning_restart_check')
    p.add_argument('--device',choices=('cpu','cuda'),default='cpu')
    p.add_argument('--worlds',type=int,default=2)
    p.add_argument('--seed0',type=int,default=1500000)
    p.add_argument('--cfg-file',default=str(ROOT/'configs/repaired_default.json'))
    p.add_argument('--torch-threads',type=int,default=1)
    a=p.parse_args(argv);root=destination(a.out);target=root/'learner'
    shared=['--out',str(target),'--worlds',str(a.worlds),'--seed0',str(a.seed0),'--device',a.device,
            '--cfg-file',a.cfg_file,'--torch-threads',str(a.torch_threads),'--checkpoint-every','128']
    with native_logs(root),BatchProgress('Restart check',320,workers=1) as progress:
        with aggregate_progress(progress):
            if learn(['train','--transitions','160',*shared]):return 2
        # The resumed learner reports 160 saved transitions. They already
        # advanced this command's bar during the first phase.
        with aggregate_progress(progress,include_saved=False):
            if learn(['train','--transitions','320','--resume',*shared]):return 2
    bundle,state=latest(target)
    passed=state['transitions']==320 and (state['gradient_updates'] or 0)>0 and (bundle/'replay.pkl').exists()
    c.write_json(root/'restart_check.json',dict(passed=passed,transitions=state['transitions'],gradient_updates=state['gradient_updates'],
        interpretation='Native API and restart plumbing check; no learning-performance claim'))
    print(f"{'Passed' if passed else 'Failed'}; {root/'restart_check.json'}")
    return 0 if passed else 1
if __name__=='__main__':raise SystemExit(main())
