"""Frozen reference selection and a predeclared 495-episode design."""
import csv,copy,json,math
from study_runtime import recorded
from pathlib import Path
HERE=Path(__file__).resolve().parent
E=HERE/'protocols'
BASES=('selected_omr','omr_matched_to_selected_reactive','omr_on_omr_contact_only')
SCREEN_LABELS={'nominal:visible','large_patch:hidden','large_patch:visible','stress:heterogeneous','stress:mild_shortcut','stress:offset_core','stress:severe_hidden','stress:u_turn','ladder:mild_hidden','ladder:mild_narrow','ladder:mild_wide','ladder:severe_visible'}
SCREEN_SEED=14081000
FINAL_SEED=15081000
SCREEN_WORLDS=2
FINAL_WORLDS=3
# Both failed and unsafe cases contribute to the completion loss. The separate
# penalty intentionally makes a critical violation more expensive than a clean failure.
def loss(s,safety_weight=3.,exposure_weight=10.):
    n=int(s['n']); work=s.get('work_per_safe_goal_j')
    if work in (None,''):return math.inf
    return (100*(1-float(s['safe_rate'])) + 100*safety_weight*int(s['safety_bad_cases'])/n
            + .20*float(s['mean_capped_time_s']) + .50*float(work)/1000
            + exposure_weight*float(s['mean_critical_exposure_s']))

def qualify(s):
    return int(s['safety_bad_cases'])==0 and int(s['critical_violation_ticks'])==0 and float(s['safe_rate'])>=.90

def old_rank():
    status=json.loads(recorded('frozen_status.json').read_text())
    assert status['completed']==4250 and status['bank_complete'] and status['errors']==0 and status['fairness_ok'] and status['evaluator_consistency_ok']
    rr=[r for r in csv.DictReader(recorded('frozen_ranking.csv').open()) if r['policy']=='omr']
    assert len(rr)==5 and all(int(r['n'])==425 and r['complete']=='True' for r in rr)
    for r in rr:
        r['balanced_loss']=loss(r)
        r['safety_weight_1_loss']=loss(r,1.)
        r['safety_weight_10_loss']=loss(r,10.)
    rr.sort(key=lambda r:(r['balanced_loss'],r['profile']))
    assert tuple(r['profile'] for r in rr[:3])==BASES
    return rr

def screen_bank():
    p=json.loads((E/'frozen_manifest.json').read_text())['profiles']
    bank={n:copy.deepcopy(p[n]) for n in (*BASES,'compact','selected_reactive','reactive_matched_to_selected_omr')}
    experiments={
        'history_on_best':(BASES[0],True,False),
        'reserve_gate_on_best':(BASES[0],False,True),
        'integrated_on_best':(BASES[0],True,True),
        'integrated_on_second':(BASES[1],True,True),
    }
    for n,(base,h,g) in experiments.items():
        bank[n]=copy.deepcopy(p[base]);bank[n]['directed_trial']=dict(history=h,reserve_gate=g)
    return bank,{n:b for n,(b,h,g) in experiments.items()}

def match_name(base):
    return 'selected_reactive' if base==BASES[1] else 'reactive_matched_to_selected_omr'

def final_bank(bank,candidate,parents):
    return {n:copy.deepcopy(bank[n]) for n in (*BASES,match_name(parents[candidate]),candidate)}

def budget():
    bank,parents=screen_bank();return len(bank)*len(SCREEN_LABELS)*SCREEN_WORLDS + 5*17*FINAL_WORLDS

if __name__=='__main__':
    print('Maximum scheduled profile–mission pairs:',budget())
    for r in old_rank():print(r['profile'],r['safe'],r['safety_bad_cases'],round(r['balanced_loss'],3))
