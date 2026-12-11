"""Observation-only policy patches + passive audit. Installed per subprocess."""
import copy, math, sys
import numpy as np
from selective import install as guard_install
import legacy_selective as legacy


def install_profile(profile,audit,cfg):
    from omr import mapping, planner, monitor, strategies, mobility
    raw_plan_for_probes=planner.plan_path
    audit['resolved_config']=copy.deepcopy(cfg)
    audit['policy']=profile['strategy'];audit['controller']=profile['controller'];audit['policy_variant']='legacy:'+profile['legacy'] if profile['legacy'] else 'factorial_or_native'
    audit['commit_diagnostics']=[];audit['plan_requests']=[];audit['propagation_events']=[];audit['suppressed_alarms']=[];audit['replan_requests']=[];audit['policy_checks']=[];audit['policy_steps']=[]
    if profile['legacy']:
        legacy.install(legacy.PROFILES[profile['legacy']],audit)
    else:
        guard_install(profile,audit)
        if profile.get('local_contact'):
            if profile.get('belief'):raise ValueError('Do not stack two local models')
            original_mobility_update=mobility.MobilityRecovery.update
            def local_update(self,t,pose,p,cmd):
                if self.enabled and self.state=='driving' and legacy.ProgressGate.valid(p,cmd):
                    legacy.local_observe(self.belief,t,pose,p,cmd)
                return original_mobility_update(self,t,pose,p,cmd)
            mobility.MobilityRecovery.update=local_update
            legacy.install_local(mapping,planner,monitor)
        if profile['propagation']=='selective':
            orig=monitor.inject_configured_evidence
            def selective(belief,plan,idx,slip,heading,cfg):
                last=audit['gate_ticks'][-1] if audit['gate_ticks'] else {}
                if last.get('deferred') and last.get('mode')=='stable':
                    audit['propagation_suppressed'].append(dict(t=last['t'],slip=float(slip),mode=last['mode']))
                    return None
                return orig(belief,plan,idx,slip,heading,cfg)
            monitor.inject_configured_evidence=selective
    if profile.get('share_map'):
        # In the native source, only the OMR attitude-alarm branch invokes this method.
        def no_alarm_floor(self,*args,**kwargs):return None
        mapping.BeliefMap.inject_slope_floor=no_alarm_floor
    if profile.get('drop_alarm'):
        orig_monitor=monitor.AssumptionMonitor.update
        def monitor_update(self,belief,plan,idx,proprio,map_updated,t_now=None):
            alarms=orig_monitor(self,belief,plan,idx,proprio,map_updated,t_now)
            channel=profile['drop_alarm']
            if channel in alarms:
                audit['suppressed_alarms'].append(dict(t=t_now,channel=channel,score=float(self.last['S_'+channel])))
            # Keep native raw_alarms for analysis, change only delivered alarm set.
            return alarms-{channel}
        monitor.AssumptionMonitor.update=monitor_update
    # Read-only action-level records of actual map propagation, including common updates.
    def wrap_propagation(name):
        orig=getattr(monitor,name)
        def wrapped(belief,*args,**kw):
            before=belief.a_soft.copy();ret=orig(belief,*args,**kw);delta=belief.a_soft-before
            audit['propagation_events'].append(dict(kind=name,t=audit['gate_ticks'][-1].get('t') if audit['gate_ticks'] else None,time_basis='latest guard tick; common injection can occur before current tick guard',changed_cells=int(np.count_nonzero(delta)),soft_evidence_added=float(delta.sum())))
            return ret
        setattr(monitor,name,wrapped)
    wrap_propagation('inject_configured_evidence');wrap_propagation('inject_patch_evidence')
    # Record native plan requests and their returned routes without changing costs or search.
    original_plan=planner.plan_path
    def plan_path(belief,start_xy,goal_xy,*args,**kwargs):
        caller=sys._getframe(1);purpose=caller.f_code.co_name
        p=original_plan(belief,start_xy,goal_xy,*args,**kwargs)
        audit['plan_requests'].append(dict(t=float(kwargs.get('t_now',0.)),purpose=purpose,start=list(map(float,start_xy)),goal=list(map(float,goal_xy)),lam=float(kwargs.get('lam',args[0] if args else 0.)),found=p is not None,points=0 if p is None else len(p.path_xy),native_plan_cost=None if p is None else float(p.cost),native_plan_std=None if p is None else float(p.std),avoidance_cells=int(belief.mobility_exclusion.sum()),start_excluded=bool(belief.mobility_exclusion[belief.xy_to_ij(*start_xy)]),goal_excluded=bool(belief.mobility_exclusion[belief.xy_to_ij(*goal_xy)])))
        return p
    # Native planner uses caller lookup only for telemetry. This wrapper does not alter behavior.
    planner.plan_path=plan_path
    orig_replan=strategies.Strategy.replan
    def replan(self,pose,t,reason='replan',lam=None):
        result=orig_replan(self,pose,t,reason,lam)
        audit['replan_requests'].append(dict(t=float(t),reason=reason,success=bool(result),plan_version=self.plan_version,pose=list(map(float,pose[:3]))));return result
    strategies.Strategy.replan=replan
    orig_commit=strategies.Strategy._commit
    def commit(self,plan,t,reason):
        result=orig_commit(self,plan,t,reason)
        if not result:return result
        # Copy avoids touching live read caches or path-screen state. No candidate is fed back.
        b=copy.deepcopy(self.belief);b._read_cache=None
        route=np.asarray(plan.path_xy,float);start=route[0];goal=np.asarray(self.goal,float);length=float(np.linalg.norm(np.diff(route,axis=0),axis=1).sum());L=float(np.linalg.norm(goal-start));direct=np.linspace(start,goal,max(2,int(math.ceil(L/b.res))+1))
        def score(path):
            mean,std,risk,blocked=planner.evaluate_path(b,path,skip_block_m=1.6)
            iy,ix,steps,dist=planner._path_projection(b,path);tm,ts,mask,ps=b.cost_maps();weighted=lambda a:float((.5*(a[:-1]+a[1:])*steps[1:]).sum());grid_time=weighted(tm[iy,ix]);grid_unc=weighted(self.lam_plan*ts[iy,ix]);grid_risk=weighted(.1*planner.C_FAIL*ps[iy,ix]);return dict(mean_s=float(mean),std_s=float(std),risk=float(risk),blocked=bool(blocked),failure_charge_s=float(planner.C_FAIL*risk),travel_s=float(mean-planner.C_FAIL*risk),score_s=float(mean+getattr(self,'lam',self.lam_plan)*std),base_grid_time_s=grid_time,base_grid_uncertainty_s=grid_unc,base_grid_risk_s=grid_risk,base_grid_total_s=grid_time+grid_unc+grid_risk)
        audit['commit_diagnostics'].append(dict(t=float(t),reason=reason,version=self.plan_version,kind=plan.kind,path=route.tolist(),length_m=length,straight_m=L,committed=score(route),straight_counterfactual=score(direct),shared_severity=float(b.soft_level),shared_tail=float(b.p_level_above(.85)),exclusion_cells=int(b.mobility_exclusion.sum())))
        return result
    strategies.Strategy._commit=commit

    # Observe actual checks without repeating them or changing policy inputs.
    for cls in (strategies.Reactive,strategies.OMR):
        original=cls.step
        def wrap_step(original):
            def step(self,t,pose,proprio,map_updated,traversed_xy):
                audit['_policy_t']=float(t);version=self.plan_version
                ret=original(self,t,pose,proprio,map_updated,traversed_xy)
                if ret is not None or self.plan_version!=version:
                    audit['policy_steps'].append(dict(t=float(t),event=ret,version_before=version,version_after=self.plan_version,hold=bool(self.hold)))
                return ret
            return step
        cls.step=wrap_step(original)
    for name in ('blocked','off_path'):
        original=getattr(strategies.Strategy,name)
        def wrap_check(name,original):
            def check(self,*args,**kwargs):
                ret=original(self,*args,**kwargs)
                if ret:audit['policy_checks'].append(dict(t=audit.get('_policy_t'),check=name,plan_version=self.plan_version,tracker_index=self.tracker.idx,screen=copy.deepcopy(getattr(self.belief,'last_path_screen',None)) if name=='blocked' else None))
                return ret
            return check
        setattr(strategies.Strategy,name,wrap_check(name,original))

    # Focused comparison: native checked controls plus isolated hypotheses.
    from directed_trial import install as install_directed
    install_directed(profile,audit,raw_plan_for_probes)
    from escape_mechanisms import install as install_escape
    install_escape(profile,audit)
    from graded_goal import install as install_graded_goal
    install_graded_goal(profile,audit)
    from severe_mechanisms import install as install_prevention
    from mobility_prediction import install as install_prediction
    from transition_navigation import install as install_transition
    install_prevention(profile, audit)
    install_prediction(profile, audit)
    install_transition(profile, audit)
