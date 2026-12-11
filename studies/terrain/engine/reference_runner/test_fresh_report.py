"""Synthetic verification of fresh paired reports without PyBullet."""
from pathlib import Path
import json, tempfile
import fresh_pp_hybrid as m

def go():
    with tempfile.TemporaryDirectory() as tmp:
        out=Path(tmp);(out/'episodes').mkdir()
        cases=[dict(label='stress:mild_shortcut',seed=i,id=f'id{i}',physical_sha256=f'phys{i}',hidden_sha256=f'hidden{i}') for i in (1981000,1981001)]
        jobs=[dict(arm=a,case=c) for c in cases for a in m.ARMS]
        design=dict(protocol='test',worlds=2,seed0=1981000,selected_conditions=['stress:mild_shortcut'],\
          cases=cases,jobs=jobs,contact='wheels',horizon_s=160.,source_hashes={'mock':'1'},simulator_sha256='sim',old_root='old',new_root='new')
        design['id']=m.stable(design)[:20]
        (out/'design.json').write_text(json.dumps(design))
        for i,j in enumerate(jobs):
            orig=j['arm']=='original_pp';seed=j['case']['seed']
            # case 0 rescued by hybrid, case 1 successful for both
            successful=(seed==1981001 or not orig)
            stats={} if orig else dict(rescue_windows_started=int(seed==1981000),rescue_commands=2 if seed==1981000 else 0,
               rescue_forwarded_exact=2 if seed==1981000 else 0)
            result=dict(success=successful,violations=0, failure=None if successful else 'controller_blocked',time=35,
                hazard_time=0,n_replans=2,n_reverts=0)
            row=dict(status='complete',job_id=i,arm=j['arm'],case=j['case'],simulator_sha256='sim',common_contact='wheels',
                     source_hashes={'mock':'1'},physical_sha256=j['case']['physical_sha256'],hidden_sha256=j['case']['hidden_sha256'],
                     safe=successful,controller_stats=stats,result=result,wall_s=3.,rescue_events=[])
            (out/'episodes'/f'{i:05}.json').write_text(json.dumps(row))
        class Args:pass
        a=Args();a.out=str(out)
        m.report(a)
        summary=json.loads((out/'report'/'summary.json').read_text())['paired_outcomes']
        assert summary['hybrid_only_safe']==1
        assert summary['fallback_activated_cases']==1
        assert summary['commands_forwarded_unchanged_to_simulator']==2
        assert summary['original_terminal_controller_blocked_cases']==1
        assert (out/'report'/'rescue_cases.csv').is_file()
        assert (out/'report'/'paired_effect.csv').is_file()
        print('PASS synthetic fresh-seed paired report and rescue-dispatch accounting')

if __name__=='__main__':go()
