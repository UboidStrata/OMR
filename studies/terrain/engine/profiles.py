"""Immutable development profile bank. Nothing reads terrain truth here."""
from copy import deepcopy
from itertools import product
from selective import PROFILES as GUARD
from legacy_selective import PROFILES as LEGACY


def profile(guard='compact', direct=False, local=False, propagation='native', strategy='omr', **kw):
    p=deepcopy(GUARD[guard]); p.update(strategy=strategy,controller='hybrid_pp',legacy=None,local_contact=local,propagation=propagation,share_map=False,drop_alarm=None)
    if direct:p['overrides'].update(lam_plan=.35,lam=.35)
    if propagation=='off':p['overrides'].update(patch_update='none',alarm_propagation=False)
    if propagation=='common':p['overrides'].update(patch_update='common',alarm_propagation=False);p['share_map']=True
    p.update(kw)
    return p

def change(p, overrides=None, **kwargs):
    q=deepcopy(p);q['overrides'].update(overrides or {});q.update(kwargs);return q

BANK={}; FACTORIAL=[]; REACTIVE_FACTORIAL=[]
for guard,direct,local,off in product(('compact','guard_balanced'),(False,True),(False,True),(False,True)):
    name=guard+('_direct' if direct else '')+('_localmap' if local else '')+('_noprop' if off else '')
    BANK[name]=profile(guard,direct,local,'off' if off else 'native');FACTORIAL.append(name)
    if not off:
        rn='reactive_'+name;BANK[rn]=profile(guard,direct,local,strategy='reactive');REACTIVE_FACTORIAL.append(rn)
for name in ('local_direct','local_direct_narrow'):
    BANK[name]=profile(legacy=name);BANK[name]['overrides']=deepcopy(LEGACY[name]['overrides'])
for guard in ('compact','guard_balanced'):
    base=BANK[guard]
    BANK[guard+'_no_monitor']=change(base,{'monitor_actions_enabled':False})
    BANK[guard+'_no_revert']=change(base,{'allow_revert':False})
    BANK[guard+'_no_map_alarm']=change(base,drop_alarm='map')
    BANK[guard+'_common']=profile(guard,propagation='common')
    BANK['reactive_'+guard+'_common']=profile(guard,propagation='common',strategy='reactive')
    BANK[guard+'_contact_only']=change(base,{'patch_update':'none','alarm_propagation':False},propagation='off',share_map=True)
    BANK['reactive_'+guard+'_contact_only']=change(BANK[guard+'_contact_only'],strategy='reactive')
BANK['compact_no_slip_alarm']=change(BANK['compact'],drop_alarm='slip')
BANK['compact_margin5']=change(BANK['compact'],{'switch_margin_s':5.})
BANK['compact_map_threshold12']=change(BANK['compact'],{'h_map':12.})
BANK['compact_anchor_fallback']=change(BANK['compact'],{'mobility_anchor_fallback_m':1.5})
BANK['compact_long_backtrack']=change(BANK['compact'],{'mobility_max_backtrack_m':12.})
BANK['compact_returns5']=change(BANK['compact'],{'mobility_max_returns':5})
BANK['compact_original_pp']=change(BANK['compact'],controller='original_pp')
BANK['reactive_compact_original_pp']=change(BANK['reactive_compact'],controller='original_pp')
BANK['guard_balanced_extended']=change(BANK['guard_balanced']);BANK['guard_balanced_extended']['guard']['max_defer_m']=12.
BANK['guard_balanced_selective']=change(BANK['guard_balanced'],propagation='selective')
BANK['guard_balanced_direct_local_selective']=change(BANK['guard_balanced_direct_localmap'],propagation='selective')
# Exact reproduction of the previous failed prior experiment, for diagnosis only.
for g in ('compact','guard_balanced'):
    for m in ('prior','local'):
        BANK[g+'_mixture_'+m]=change(BANK[g],belief=m)
CORE=['compact','guard_balanced','local_direct','local_direct_narrow','reactive_compact','reactive_guard_balanced']
PILOT_CASES=[5,9,11,12,19,22,24,30]
# Prior experiment deliberately retained but not eligible as a base for combinations unless it actually improves.
# These are standalone hypotheses, not claims of optimality.


def shared_contact(p,strategy):
    """Same observation-driven map writers, including removal of OMR-only slope inference."""
    if p['legacy']:
        raise ValueError('Exact legacy profile has coupled guard/propagation; use factorial equivalent for shared-map controls')
    return change(p,{'patch_update':'none','alarm_propagation':False},strategy=strategy,propagation='off',share_map=True)


def matched_reactive(p):
    if p['legacy']:raise ValueError('Legacy exact profiles are diagnostic only for matched-policy tests')
    return change(p,strategy='reactive')
