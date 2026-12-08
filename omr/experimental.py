"""Explicit research policies; importing this module does not register them.

The matched policies vary only the alarm criterion. Both retain native OMR
response selection, geometric stops, spacing, physical recovery and contact
fusion. Both suppress alarm-conditioned terrain writes, including attitude
injection; common patch inference is controlled outside the trigger.
"""
import math
from . import strategies as st,planner as pl


class MatchedRelative(st.OMR):
    name='matched_relative'
    absolute=False
    slip_threshold=.25
    attitude_threshold_deg=18.

    def _policy_step(self,t,pose,proprio,map_updated,traversed_xy):
        self.monitor.begin_tick()
        response=self.retry_controller_stop(t,pose)
        if response is not None:return response
        self.cooldown=max(0.,self.cooldown-self.control_dt)
        if self.plan is None:
            self.hold=True
            if self.can_replan(t):
                self.replan(pose,t,'retry_initial')
                self.t_last_replan=t
            if self.plan is None:return 'hold'
            self.hold=False
        idx=self.tracker.idx
        transition=self.resume_return(t,pose)
        if transition is not None:return transition
        since=t-self.t_last_decision
        if (self.blocked(idx) or self.off_path(pose,idx)) and since>=self.cfg['decision_interval_s']:
            return self.decide(t,pose,traversed_xy,'blocked')
        # Compute identical diagnostic residuals in both arms, even when an
        # absolute criterion, rather than the sequential score, chooses alarms.
        sequential=self.monitor.update(self.belief,self.plan,idx,proprio,map_updated,t)
        if self.absolute:
            tilt=math.degrees(max(abs(proprio['roll']),abs(proprio['pitch'])))
            alarms=set()
            if proprio['slip_ema']>self.slip_threshold:alarms.add('slip')
            if tilt>self.attitude_threshold_deg:alarms.add('att')
            if t-self.monitor.assump.t_commit<self.cfg['monitor_arming_s']:alarms.clear()
        else:alarms=sequential
        if not self.cfg['monitor_actions_enabled']:return None
        strong=getattr(self,"allow_strong",True) and any(self.monitor.last['z_'+channel]>self.cfg['strong_z'] for channel in alarms)
        new_type=bool(alarms-self.last_alarms)
        if alarms:self.last_alarms=set(alarms)
        if alarms and since>=self.cfg['decision_interval_s'] and (self.cooldown<=0 or strong or new_type):
            self.n_alarms+=1
            # No alarm-specific evidence write in either matched policy.
            return self.decide(t,pose,traversed_xy,'matched_'+('absolute' if self.absolute else 'relative'))
        return None


class MatchedAbsolute(MatchedRelative):
    name='matched_absolute'
    absolute=True


class MatchedSlip(MatchedRelative):
    name='slip_relative'
    allow_strong=False
    absolute_reference=None

    def __init__(self,belief,goal_xy,cfg=None):
        super().__init__(belief,goal_xy,cfg)
        from .slip_monitor import SlipOnlyMonitor
        self.monitor=SlipOnlyMonitor({**self.cfg,"res":belief.res},self.absolute_reference)


class MatchedSlipAbsolute(MatchedSlip):
    name='slip_absolute'
    absolute_reference=.25


def register(absolute_slip_threshold=.25,absolute_attitude_threshold_deg=18.):
    """Register research policies with the declared absolute thresholds."""
    if not 0<absolute_slip_threshold<1 or not 0<absolute_attitude_threshold_deg<90:
        raise ValueError('Absolute trigger thresholds outside declared bounds')
    absolute=type('ConfiguredMatchedAbsolute',(MatchedAbsolute,),dict(slip_threshold=absolute_slip_threshold,
                  attitude_threshold_deg=absolute_attitude_threshold_deg))
    st.REGISTRY[MatchedRelative.name]=MatchedRelative
    st.REGISTRY[MatchedAbsolute.name]=absolute
    st.REGISTRY[MatchedSlip.name]=MatchedSlip
    st.REGISTRY[MatchedSlipAbsolute.name]=(MatchedSlipAbsolute if absolute_slip_threshold==.25
        else type('ConfiguredSlipAbsolute',(MatchedSlipAbsolute,),dict(absolute_reference=absolute_slip_threshold)))


def arms(question):
    if question=='trigger_propagation':
        return [dict(name=trigger+'_'+evidence,strategy='matched_'+trigger,
                     overrides=dict(patch_update='common' if evidence=='common' else 'none',alarm_propagation=False),
                     interpretation='Matched response and contact fusion; no alarm-conditioned soft or slope writes')
                for trigger in ('relative','absolute') for evidence in ('local','common')]
    if question=='slip_reference':
        return [dict(name=name,strategy=name,overrides=dict(patch_update='none',alarm_propagation=False),
                     interpretation='Single eligible slip CUSUM; only forecast reference differs; no strong bypass')
                for name in ('slip_relative','slip_absolute')]
    if question=='components':
        return [dict(name=name,strategy='omr',overrides=overrides,interpretation=meaning)
                for name,overrides,meaning in (
                    ('full',{},'Unchanged repaired defaults'),
                    ('no_strategic_return',dict(allow_revert=False),'Strategic action removal; independent mobility return retained'),
                    ('no_alarm_response',dict(monitor_actions_enabled=False),'Coupled alarm response and alarm evidence removal'),
                    ('local_evidence',dict(patch_update='none',alarm_propagation=False),'Remove broad soft inference; attitude and measured contact retained'),
                    ('no_mobility',dict(mobility_guard=False),'Physical recovery removal; structural ablation, not a deployable recommendation'))]
    raise ValueError('Unknown experiment question')
