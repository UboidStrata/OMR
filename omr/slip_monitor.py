"""Single-channel forecast-reference contrast with shared eligibility and CUSUM."""
import math
from .monitor import AssumptionMonitor
from . import telemetry


class SlipOnlyMonitor(AssumptionMonitor):
    def __init__(self, cfg, absolute_reference=None):
        super().__init__(res=cfg.get("res",.5),k=cfg.get("k",1.),
            h_slip=cfg.get("h_slip",5.),slip_sigma=cfg.get("slip_sigma",.15),
            arming_s=cfg.get("monitor_arming_s",1.))
        self.absolute_reference=absolute_reference

    def update(self, belief, plan, idx, proprio, map_updated, t_now=None):
        self.begin_tick()
        eligible=(self.assump is not None and plan is not None and t_now is not None
            and t_now-self.assump.t_commit>=self.arming_s
            and proprio.get("slip_valid",False) and abs(proprio.get("v_wheel",0.))>.3
            and abs(proprio.get("yaw_rate",0.))<=.35
            and math.degrees(max(abs(proprio.get("roll",0.)),abs(proprio.get("pitch",0.))))<=12.)
        alarms=set()
        if eligible:
            j=min(idx,len(self.assump.cell_slip)-1)
            reference=(self.assump.cell_slip[j] if self.absolute_reference is None
                       else self.absolute_reference)
            z=(proprio["slip_ema"]-reference)/self.slip_sigma
            self.updated_this_tick["slip"]=True
            self.last["z_slip"]=z
            if self.c_slip.update(z):alarms.add("slip")
        self.last["S_slip"]=self.c_slip.S
        self.raw_alarms=alarms
        telemetry.monitor_sample(self,t_now,bool(eligible))
        return alarms

