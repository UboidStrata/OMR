"""Retrospective held-command scoring; forecasts come from actual online audit."""
from collections import Counter
import numpy as np
from transition_study import features, consistent, label, H, probabilities, metrics
from run_study import csvout, require

def analyze(tr,row,folder,profile):
    ev=tr['audit'].get('transition_events',[]);forecasts=tr['audit'].get('transition_forecasts',[])
    c=Counter(q['event'] for q in ev)
    row.update(transition_decisions=c['prediction_deliberation']+c['native_prediction_scoring'],transition_probe_starts=c['probe_start'],transition_probe_recoveries=c['probe_checked_recovery'],transition_probe_supported=sum(q['event']=='probe_end' and q.get('reason')=='measured_progress_supported' for q in ev),efficient_speed_starts=c['efficient_speed_start'],speed_cap_ticks=c['speed_cap_applied'])
    csvout(folder/'transition_events.csv',ev)
    if not profile.get('transition_navigation'):return
    bundle=profile['transition_navigation']['bundle'];names=(bundle['selected'],'current_only','trend_only','persistence');ticks=tr['log']['diagnostics'];rows=[];previous=(0.,0.)
    for q in ticks:
        rows.append(dict(t=float(q['pre_t']),p=q['proprio'],previous=list(previous)));previous=q['final_command']
    by={round(r['t'],6):i for i,r in enumerate(rows)};counts=Counter();out=[]
    for q in forecasts:
        i=by[round(q['t'],6)];x=features(rows[i-4:i+1]);require(x is not None and np.allclose(x,q['x'],rtol=1e-8,atol=1e-8),'Online/retrospective feature mismatch');require(abs(float(probabilities(bundle,x[None,:],q['predictor'])[0])-q['probability'])<1e-8,'Online/retrospective probability mismatch')
        f=rows[i+1:i+1+H];record=dict(t=q['t'],online_probability=q['probability'],online_predictor=q['predictor'],alarm=q['alarm'],contextual=q['contextual'],stable_context=q['stable_context'],body_recent=float(x[2]),body_slope=float(x[3]),command_v=float(x[0]),slip_recent=float(x[7]),status=None,state=None,y=None,onset=None)
        for n in names:record[n]=float(probabilities(bundle,x[None,:],n)[0])
        if not consistent(rows[i:i+1]+f,x[0]):record['status']='command_changed'
        elif len(f)!=H:record['status']='censored'
        elif any(not np.isfinite(r['p']['v']) for r in f):record['status']='invalid_future'
        else:
            z=label(x,[r['p']['v'] for r in f]);record.update(status='labeled',state=z,y=int(z=='loss'),onset=int(z=='loss' and x[2]>=.30))
        counts[record['status']]+=1;out.append(record)
    csvout(folder/'transition_forecast.csv',out)
    soft=row.get('first_soft_sample_s');critical=row.get('first_critical_s');post=[q['t'] for q in forecasts if q['alarm'] and soft is not None and q['t']>=soft-1e-8];context=[q['t'] for q in forecasts if q['contextual'] and soft is not None and q['t']>=soft-1e-8]
    row.update(transition_windows=len(out),transition_labeled=counts['labeled'],transition_command_changed=counts['command_changed'],transition_censored=counts['censored'],transition_invalid_future=counts['invalid_future'],transition_alarms=sum(q['alarm'] for q in forecasts),transition_contextual=sum(q['contextual'] for q in forecasts),transition_precontact_alarms=sum(q['alarm'] and (soft is None or q['t']<soft-1e-8) for q in forecasts),transition_postcontact_lead_s=None if critical is None or not post else critical-min(post),transition_context_lead_s=None if critical is None or not context else critical-min(context))

def score(rows,bundle):
    # Metrics from actual causally available windows with unchanged future command.
    rows=[q for q in rows if q['status']=='labeled'];out=[]
    if not rows:return out
    y=np.array([int(q['y']) for q in rows],bool);slow=np.array([q['state']=='stable_slow' for q in rows]);onset=np.array([int(q['onset']) for q in rows],bool)
    mean=lambda a:float(a.mean()) if len(a) else None
    for name in (bundle['selected'],'current_only','trend_only','persistence','contextual'):
        p=np.array([float(q[name]) if name!='contextual' else float(q['contextual']=='True') for q in rows]);h=p>=(.5 if name=='contextual' else bundle['thresholds'][name]);out.append(dict(predictor=name,n=len(rows),loss_windows=int(y.sum()),stable_slow_windows=int(slow.sum()),onset_windows=int(onset.sum()),recall=mean(h[y]),onset_recall=mean(h[onset]),stable_slow_fpr=mean(h[slow]),fpr=mean(h[~y]),precision=mean(y[h]),brier=None if name=='contextual' else float(np.mean((p-y)**2))))
    return out
