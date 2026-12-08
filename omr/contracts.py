"""Versioned identities and bounded live parameter requests shared with PPO/SAC."""
from dataclasses import dataclass, asdict
import math

STACK_VERSION = "omr-unified-repaired-20261116"
METRIC_VERSION = "episode-repaired-v1"
PARAMETER_NAMES = ("risk_weight", "switch_margin_s")
PARAMETER_BOUNDS = ((0.0, 1.4), (1.5, 6.0))


@dataclass(frozen=True)
class ParameterRequest:
    risk_weight: float
    switch_margin_s: float

    def __post_init__(self):
        for value, (lo, hi) in zip(asdict(self).values(), PARAMETER_BOUNDS):
            if not math.isfinite(value) or not lo <= value <= hi:
                raise ValueError("Parameter request outside declared bounds")

    def apply(self, strategy, recovery_state="driving"):
        if recovery_state != "driving":
            return False
        # Preference changes do not reset accumulated detector evidence or force
        # additional planner calls. Physical assumptions and evaluator limits stay fixed.
        strategy.lam_plan = self.risk_weight
        if hasattr(strategy, "lam"):
            strategy.lam = self.risk_weight
        strategy.cfg.update(lam=self.risk_weight, lam_plan=self.risk_weight,
                            switch_margin_s=self.switch_margin_s)
        return True


def qualified_slip(proprio, max_yaw=.35, max_tilt_deg=12.):
    """Valid longitudinal proxy; wheel speed is signed, not a speed magnitude."""
    fields=("v_wheel","yaw_rate","roll","pitch","slip_ema")
    if not proprio.get("slip_valid",False):return False
    if any(not math.isfinite(float(proprio.get(k,float("nan")))) for k in fields):return False
    return (abs(proprio["v_wheel"])>.3 and abs(proprio["yaw_rate"])<=max_yaw
            and math.degrees(max(abs(proprio["roll"]),abs(proprio["pitch"])))<=max_tilt_deg)


@dataclass(frozen=True)
class TractionEvidence:
    qualified: bool
    firm: bool
    soft: bool
    progress: bool


def traction_evidence(proprio,cfg,command=0.):
    qualified=qualified_slip(proprio,cfg.get("contact_max_yaw_rate",.35),cfg.get("contact_max_tilt_deg",12.))
    speed=float(proprio.get("v",0.));slip=float(proprio.get("slip_ema",1.))
    return TractionEvidence(qualified,
        qualified and speed>=.3 and slip<=cfg.get("mobility_firm_slip",.15),
        qualified and slip>cfg.get("slip_label_threshold",.25),
        command>=.4 and speed>=max(.3,.75*command))
