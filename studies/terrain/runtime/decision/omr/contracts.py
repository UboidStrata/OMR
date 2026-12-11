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
