"""The repaired controller profile, with explicit optional overrides.

Registry defaults remain available through parameters.resolve({}) for labelled
historical controls. Operational entry points use this module instead.
"""
import json
from pathlib import Path
from .parameters import resolve

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def load(path=None, overrides=None):
    cfg = json.loads((CONFIGS / "repaired_default.json").read_text())
    if path is not None:
        cfg.update(json.loads(Path(path).read_text()))
    cfg.update(overrides or {})
    return resolve(cfg)


def preset(name="repaired_default"):
    if name not in ("default", "repaired_default"):
        raise ValueError("Unknown controller preset; use repaired_default")
    return load()


def enabled(cfg, key):
    """Resolve an orthogonal on/off switch without changing old profile behavior."""
    value = cfg.get(key, "inherit")
    return cfg.get("route_contract") == "layered" if value == "inherit" else value == "on"


CONSOLIDATED_KEYS=frozenset(("geometry_contract","bounded_execution","failed_attempt_memory",
    "progress_qualification","firm_history_consistent","omr_contradiction_handoff",
    "omr_reserve_monitor","omr_local_revision_cost","controller_corridor_avoidance",
    "execution_hold_limit_s","body_conflict_observe_s","connector_radius_m",
    "local_revision_radius_m","reserve_fraction"))

STAGE2A_KEYS=frozenset(("checked_turns","near_field_obs","monitor_corrected_writes",
                        "derived_layer_cache","dp_bound_pruning"))
MOBILITY_EXPERIMENT_KEYS = frozenset(("mobility_anchor_policy", "mobility_reverse_checkpoint", "mobility_forecast",
                                     "mobility_forecast_model"))


def compatible_resolved(cfg):
    """Accept archived resolved configurations missing only additive 2A defaults.

    Never rewrite their saved configuration or evidence identity.
    """
    resolved=resolve(cfg)
    added = STAGE2A_KEYS | CONSOLIDATED_KEYS | MOBILITY_EXPERIMENT_KEYS
    return all(resolved[k] == v for k, v in cfg.items()) and set(resolved) - set(cfg) <= added
