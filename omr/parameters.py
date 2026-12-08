"""Validated policy settings for calibration; physics and truth labels are not optimizers.

The historic cfg dictionary remains usable by the demo. The calibration CLI calls
resolve() so a misspelled or unused key cannot silently become a search dimension.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any


@dataclass(frozen=True)
class Parameter:
    default: Any
    group: str
    unit: str
    stage: str
    minimum: float | None = None
    maximum: float | None = None
    choices: tuple = ()
    note: str = ""


def P(default, group, unit="1", stage="hold", minimum=None, maximum=None, choices=(), note=""):
    return Parameter(default, group, unit, stage, minimum, maximum, choices, note)


PARAMETERS = {
    "information_mode": P("normal", "evaluation", choices=("normal", "initial_truth", "readonly_terrain"), note="Explicit information-control experiment; never a tuning dimension. normal preserves repaired perception."),
    "energy_model": P(None, "energy", note="Optional identified electrical-loss model; passive, never a tuning dimension."),
    "v_max": P(2.0, "controller", "m/s", minimum=0.1, maximum=4.0, note="Shared cost-model and tracker speed; a later dynamics sensitivity, not a first search dimension."),
    "lam_plan": P(0.7, "objective", stage="search", minimum=0, maximum=5, note="Global additive search uncertainty weight."),
    "lam": P(None, "objective", stage="search", minimum=0, maximum=5, note="Response weight; omitted value follows lam_plan. Record the resolved value."),
    "k": P(1.0, "detector", stage="later", minimum=0.01, maximum=5, note="OMR multiplier recurrence, not every textbook's k convention."),
    "h": P(5.0, "detector", stage="search", minimum=0.01, maximum=100, note="Legacy joint slip and attitude threshold; explicit channel thresholds override it."),
    "h_map": P(8.0, "detector", stage="search", minimum=0.01, maximum=100),
    "h_slip": P(None, "detector", stage="later", minimum=0.01, maximum=100, note="Omitted value follows h."),
    "h_att": P(None, "detector", stage="later", minimum=0.01, maximum=100, note="Omitted value follows h."),
    "monitor_lookahead_m": P(20.0, "detector", "m", "later", 1, 60, note="Implemented as route-entry count divided by resolution; diagonals span farther."),
    "monitor_arming_s": P(1.0, "detector", "s", minimum=0, maximum=10),
    "monitor_actions_enabled": P(True, "mechanism", stage="ablation", note="Logging control: compute raw residuals/alarms but suppress alarm-driven decisions when false. Geometric replans and mobility recovery are independent interventions."),
    "slip_sigma": P(0.15, "detector", minimum=0.001, maximum=1, note="Residual normalization, not a measured sensor standard deviation."),
    "att_sigma_deg": P(6.0, "detector", "deg", minimum=0.01, maximum=90),
    "decision_interval_s": P(1.0, "supervisor", "s", minimum=0.1, maximum=20),
    "cooldown_s": P(2.0, "supervisor", "s", "later", 0, 20),
    "strong_z": P(3.0, "supervisor", minimum=0, maximum=20),
    "allow_revert": P(True, "mechanism", stage="ablation", note="Mechanism choice; do not optimize it and then call its comparison an isolated ablation."),
    "period": P(2.0, "baseline", "s", "baseline", 0.1, 30),
    "tau": P(0.25, "baseline", stage="baseline", minimum=0, maximum=5),
    "patch_update": P("monitor", "mechanism", stage="ablation", choices=("monitor", "common", "none"), note="none removes additional broad soft inference, retaining ordinary contact fusion."),
    "alarm_propagation": P(True, "mechanism", stage="ablation", note="With common updates, set false to give every strategy only the same common broad inference."),
    "propagation_gain": P(1.0, "revision", stage="search", minimum=0, maximum=4, note="Multiplies both corridor and patch weights; zero is a local-only control."),
    "corridor_length_m": P(10.0, "revision", "m", "search", 0, 40),
    "corridor_weight": P(4.0, "revision", minimum=0, maximum=20),
    "corridor_decay_m": P(6.0, "revision", "m", minimum=0.1, maximum=40),
    "patch_radius_m": P(14.0, "revision", "m", "search", 0, 40),
    "patch_weight": P(4.0, "revision", minimum=0, maximum=20),
    "patch_decay_m": P(7.0, "revision", "m", minimum=0.1, maximum=40),
    "patch_rear_allowance_m": P(1.0, "revision", "m", minimum=0, maximum=5),
    "slip_label_threshold": P(0.25, "observation", minimum=0, maximum=1, note="Shared contact label and alarm-injection gate; hold while tuning propagation."),
    "contact_radius_m": P(1.5, "observation", "m", minimum=0.1, maximum=5),
    "contact_weight": P(4.0, "observation", minimum=0, maximum=20, note="Per sample at 10 Hz; changing rate changes accumulated support."),
    "common_patch_min_move_m": P(2.0, "revision", "m", minimum=0.1, maximum=20),
    "common_patch_slip_threshold": P(0.3, "revision", minimum=0, maximum=1),
    "dp_spacing_m": P(8.0, "memory", "m", "later", 1, 40),
    "dp_max_ratio": P(2.5, "memory", stage="later", minimum=1, maximum=10),
    "switch_margin_s": P(3.0, "supervisor", "s", "later", 0, 60),
    "switch_margin_fraction": P(0.05, "supervisor", stage="later", minimum=0, maximum=1),
    "return_margin_s": P(4.0, "supervisor", "s", "later", 0, 60),
    "return_margin_fraction": P(0.08, "supervisor", stage="later", minimum=0, maximum=1),
    "turn_cost_s": P(6.0, "objective", "s", "later", 0, 60),
    "tracker_lookahead_m": P(2.2, "controller", "m", "later", 0.3, 10),
    "tracker_w_max": P(1.3, "controller", "rad/s", "later", 0.1, 3),
    "tracker_a_brake": P(1.2, "controller", "m/s2", "later", 0.1, 5),
    "prior_soft": P(0.15, "belief", minimum=0.001, maximum=0.999),
    "prior_strength": P(2.0, "belief", minimum=0.01, maximum=100),
    "soft_prior_level": P(0.75, "belief", minimum=0.001, maximum=0.999),
    "prior_slope_deg": P(6.0, "belief", "deg", minimum=0, maximum=40),
    "prior_slope_std": P(12.0, "belief", "deg", minimum=0.01, maximum=40),
    "feasibility_mode": P("legacy", "contract", choices=("legacy", "checked"), note="Calibration fixes this to checked for every candidate and baseline; not a tunable safety preference."),
    "max_candidate_stuck": P(1.0, "contract", minimum=0, maximum=1, note="Common optional empirical rejection threshold in checked mode. Default only restores symmetric risk scoring; no probability guarantee."),
    "obstacle_height_m": P(None, "geometry", "m", "hold", .05, 1.0, note="Optional measured positive relief above a local median surface. No evaluator rock labels are read."),
    "obstacle_neighborhood_m": P(3.0, "geometry", "m", "hold", 1, 8, note="Width of median height neighborhood; freeze across comparison arms."),
    "mobility_guard": P(False, "mechanism", stage="ablation", note="Optional shared measured-mobility recovery. Enabled explicitly by the revised configurations."),
    "mobility_slip_threshold": P(.30, "mobility", stage="later", minimum=.05, maximum=.8),
    "mobility_warning_s": P(.3, "mobility", "s", "later", .1, 3),
    "mobility_forward_settle_s": P(.8, "mobility", "s", "hold", 0, 3, note="Continuous forward intent required after stopping, turning in place or reversing. Ordinary replans do not reset it."),
    "mobility_firm_slip": P(.15, "mobility", minimum=0, maximum=.5),
    "mobility_backoff_m": P(3.0, "mobility", "m", "hold", 1, 8),
    "mobility_max_backtrack_m": P(8.0, "mobility", "m", "hold", 2, 15),
    "mobility_reverse_speed": P(.6, "mobility", "m/s", "hold", .2, .8),
    "mobility_return_timeout_s": P(20.0, "mobility", "s", "hold", 2, 45),
    "mobility_max_returns": P(3, "mobility", stage="hold", minimum=1, maximum=8),
    "mobility_avoid_forward_m": P(24.0, "mobility", "m", "hold", 2, 40, note="Conservative avoidance prior from measured contact, not a known boundary."),
    "mobility_avoid_lateral_m": P(14.0, "mobility", "m", "hold", 2, 30),
    "mobility_avoid_rear_m": P(.5, "mobility", "m", "hold", 0, 2),
    "mobility_return_scope": P("independent", "contract", choices=("independent", "legacy_shared"), note="Physical recovery is independent of OMR meta-reversion. legacy_shared reproduces the previous ablation coupling."),
    "mobility_return_controller": P("legacy", "contract", choices=("legacy", "checked_alignment"), note="Experimental bounded alignment on a measured-clear rotation disc; requires native validation."),
    "mobility_anchor_fallback_m": P(0.0, "mobility", "m", "hold", 0, 3, note="Opt-in shorter firm anchor fallback. Zero retains the preferred minimum."),
    "mobility_rotation_radius_m": P(2.0, "mobility", "m", "hold", 1, 3, note="Conservative swept-disc screen, not a dynamics certificate."),
    "mobility_alignment_timeout_s": P(8.0, "mobility", "s", "hold", 1, 15),
    "hold_watchdog_s": P(0.0, "contract", "s", "hold", 0, 60, note="Zero preserves reference. Positive bounds persistent zero-command supervisor holds, including turns but excluding commanded alignment."),
    # Repairs from the repaired default package (formerly installed by run_repaired.py wrappers).
    "goal_region_fallback": P(False, "repair", stage="hold", note="When the direct goal route fails, replan to nonlethal cells near the goal and keep the cheapest unblocked one."),
    "goal_region_radius_m": P(1.5, "repair", "m", "hold", 0.1, 5, note="Strict radius of the goal-region endpoint search."),
    "goal_region_skip_block_m": P(1.6, "repair", "m", "hold", 0, 5, note="Blocked-path screen for goal-region candidates; lethal cells closer than this to the start are ignored."),
    "goal_region_search": P("shared", "repair", stage="hold", choices=("shared", "per_endpoint"), note="shared answers every goal-region endpoint from one search, with identical plans; per_endpoint repeats the original loop of searches."),
    "mobility_reverse_speed_mode": P("cosine", "repair", stage="hold", choices=("cosine", "constant"), note="constant restores the original reverse speed and its matching yaw rate in the checked-alignment reverse phase."),
    "hold_reassessment": P(False, "repair", stage="hold", note="After normal OMR checks produce no action, re-decide an active hold once per decision interval."),

}


PARAMETERS.update({
    "geometry_contract": P(False,"repair",note="Exact raw-rock lattice mask, swept body and real-pose connectors."),
    "bounded_execution": P(False,"repair",note="Shared bounded stop/re-observe/escape lifecycle."),
    "failed_attempt_memory": P(False,"repair",note="Timestamped failed motions are distinct from soil labels."),
    "progress_qualification": P(False,"repair",note="Suppress unreliable-yaw slip warnings only while adequate progress is measured."),
    "firm_history_consistent": P(False,"repair"),
    "omr_contradiction_handoff": P(False,"mechanism"),
    "omr_reserve_monitor": P(False,"mechanism"),
    "omr_local_revision_cost": P(False,"mechanism"),
    "controller_corridor_avoidance": P("inherit","repair",choices=("inherit","on","off")),
    "execution_hold_limit_s": P(15.,"repair","s",minimum=2.,maximum=30.),
    "body_conflict_observe_s": P(2.,"repair","s",minimum=.5,maximum=3.),
    "connector_radius_m": P(1.,"repair","m",minimum=.5,maximum=1.5),
    "local_revision_radius_m": P(3.,"mechanism","m",minimum=1.,maximum=5.),
    "reserve_fraction": P(.75,"mechanism",minimum=.5,maximum=.9),
    "checked_turns": P("inherit","experiment",choices=("inherit","on","off"),note="Checked zero-creep legacy turns; inherit follows route_contract."),
    "near_field_obs": P("inherit","experiment",choices=("inherit","on","off"),note="Retain measured near-field hazards; inherit follows route_contract."),
    "monitor_corrected_writes": P("inherit","experiment",choices=("inherit","on","off"),note="Telescoping monitor ledger; independent of route geometry."),
    "derived_layer_cache": P(False,"experiment",note="Conservative generation-keyed layer reuse; enable only after native parity."),
    "dp_bound_pruning": P(False,"experiment",note="Prune only candidates unable to improve the already evaluated best return score."),
    "route_contract": P("reference","experiment",choices=("reference","layered"),note="Layered candidate: measured geometry is never exempt; occupied-cell planning exit only."),
    "mobility_core_radius_m": P(1.5,"experiment","m",minimum=.5,maximum=3.),
    "mobility_extent_penalty_s_m": P(60.,"experiment","s/m",minimum=0.,maximum=120.,note="Finite decision-memory penalty per metre; experimental, not calibrated."),
    "mobility_return_extension_min_rate": P(.25,"experiment","m/s",minimum=.1,maximum=.6),
    "shared_admissibility": P(False,"experiment",note="Same raw-hazard, departure and goal-region screen for legacy tracker policies."),
    "departure_radius_m": P(1.5,"experiment","m",minimum=0.,maximum=2.),
    "goal_acceptance_margin_m": P(.1,"experiment","m",minimum=0.,maximum=.5),
    "alarm_write_hygiene": P(False,"experiment"),
    "monitor_validity_gate": P(False,"experiment"),
    "contact_validity_gate": P(False,"experiment"),
    "controller_retry_progress_m": P(0.,"experiment","m",minimum=0.,maximum=2.),
    "retain_return_alternative": P(False,"experiment"),
    "checked_route_dispatch": P(False,"experiment"),
    "circular_start_relaxation": P(False,"experiment"),
    "mobility_exclusion_inflation_cells": P(2,"experiment",minimum=0,maximum=4),
    "return_avoid_horizon_m": P(0.,"experiment","m",minimum=0.,maximum=40.),
    "mobility_progress_mode": P("legacy","experiment",choices=("legacy","windowed")),
    "mobility_return_extension_s": P(0.,"experiment","s",minimum=0.,maximum=10.),
    "mobility_severity_cue": P(False,"experiment"),
    "contact_model": P("raw_slip","experiment",choices=("raw_slip","command_aware")),
    "semantic_negative_cap": P(0.,"experiment",minimum=0.,maximum=10.),
    "hypothesis_severity": P(False,"experiment"),
    "evidence_mode": P("legacy", "experiment", choices=("legacy", "discounted_beta", "log_odds", "histogram")),
    "evidence_memory": P(20., "experiment", minimum=2., maximum=200., note="Effective independent support, not a geographic exclusion."),
    "evidence_correlation_s": P(1., "experiment", "s", minimum=.1, maximum=10.),
    "evidence_log_odds_bound": P(5., "experiment", minimum=1., maximum=12.),
    "traction_bins": P(31, "experiment", minimum=11, maximum=101),
    "traction_sigma": P(.12, "experiment", minimum=.03, maximum=.4),
    "contact_max_yaw_rate": P(.35, "experiment", "rad/s", minimum=.05, maximum=2.),
    "contact_max_tilt_deg": P(12., "experiment", "deg", minimum=3., maximum=30.),
    "hypothesis_mode": P("legacy", "experiment", choices=("legacy", "revisable")),
    "hypothesis_half_life_s": P(20., "experiment", "s", minimum=1., maximum=120.),
    "hypothesis_strength": P(2., "experiment", minimum=.1, maximum=5.),
    "mobility_avoidance_mode": P("legacy", "experiment", choices=("legacy", "hypothesis", "core_plus_soft")),
    "mobility_response": P("legacy", "experiment", choices=("legacy", "graded")),
    "mobility_anchor_policy": P("nearest", "experiment", choices=("nearest", "time_reserve")),
    "mobility_reverse_checkpoint": P(False, "experiment"),
    "mobility_forecast": P("off", "experiment", choices=("off", "observe", "deliberate", "speed_cap", "probe", "matched_cap", "combined")),
    "mobility_forecast_model": P("full_interactions", "experiment", choices=("full_interactions", "current_only")),
    "mobility_caution_speed": P(.6, "experiment", "m/s", minimum=.2, maximum=2.),
    "mobility_retreat_slip": P(.75, "experiment", minimum=.4, maximum=.9),
    "mobility_no_progress_s": P(1.2, "experiment", "s", minimum=.3, maximum=5.),
    "tracker": P("legacy", "experiment", choices=("legacy", "hybrid", "regulated", "mppi")),
    "turn_unknown_policy": P("observed", "experiment", choices=("observed", "nearfield_prior"),note="Explicit stationary-turn observability assumption; recovery remains observed-only."),
    "footprint_length_m": P(1.2, "experiment", "m", minimum=.6, maximum=3.),
    "footprint_width_m": P(.85, "experiment", "m", minimum=.5, maximum=2.),
    "footprint_margin_m": P(.08, "experiment", "m", minimum=0., maximum=.5),
    "controller_accel": P(.8, "experiment", "m/s2", minimum=.1, maximum=3.),
    "controller_angular_accel": P(1.5, "experiment", "rad/s2", minimum=.2, maximum=5.),
    "controller_horizon_s": P(2., "experiment", "s", minimum=.5, maximum=5.),
    "mppi_samples": P(96, "experiment", minimum=16, maximum=1024),
    "mppi_temperature": P(1., "experiment", minimum=.05, maximum=20.),
    "controller_seed": P(0, "experiment", minimum=0, maximum=2147483647),
    "objective_mode": P("legacy", "experiment", choices=("legacy", "integrated")),
    "failure_cost_s": P(90., "experiment", "s", minimum=1., maximum=300.),
    "risk_correlation_m": P(3., "experiment", "m", minimum=.5, maximum=10.),
    "terrain_contact_mode": P("center", "experiment", choices=("center", "wheels")),
    "attitude_inference_mode": P("legacy", "experiment", choices=("legacy", "local")),
    "hold_observation_turns": P(0, "experiment", minimum=0, maximum=3, note="Bounded footprint-checked observation turns per metre of progress."),
})


def resolve(cfg=None, *, strict=True):
    given = dict(cfg or {})
    unknown = sorted(set(given) - set(PARAMETERS))
    if strict and unknown:
        raise ValueError("Unknown or unsupported cfg keys: " + ", ".join(unknown))
    result = {k: v.default for k, v in PARAMETERS.items()}
    result.update(given)
    for key, spec in PARAMETERS.items():
        value = result[key]
        if value is None:
            if spec.default is not None:
                raise ValueError(f"{key} cannot be null")
            continue
        if key == "energy_model":
            from .energy import ElectricalModel
            result[key] = asdict(ElectricalModel.from_config(value))
        elif isinstance(spec.default, bool):
            if not isinstance(value, bool):
                raise ValueError(f"{key} must be a boolean")
        elif spec.choices:
            if value not in spec.choices:
                raise ValueError(f"{key} must be one of {spec.choices}")
        else:
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"{key} must be a finite number")
            if spec.minimum is not None and value < spec.minimum:
                raise ValueError(f"{key} must be >= {spec.minimum}")
            if spec.maximum is not None and value > spec.maximum:
                raise ValueError(f"{key} must be <= {spec.maximum}")
    for key, parent in (("lam", "lam_plan"), ("h_slip", "h"), ("h_att", "h")):
        if result[key] is None:
            result[key] = result[parent]
    if result["shared_admissibility"] and (result["tracker"]!="legacy" or result["feasibility_mode"]!="checked"):
        raise ValueError("Shared admissibility currently requires checked feasibility and the legacy tracker")
    if result["route_contract"]=="layered" and not result["shared_admissibility"]:
        raise ValueError("Layered contract requires shared_admissibility=true")
    if result["geometry_contract"] and result["route_contract"]!="layered":
        raise ValueError("geometry_contract requires the layered shared contract")
    if result["body_conflict_observe_s"]>result["execution_hold_limit_s"]:
        raise ValueError("Body re-observation cannot exceed the execution hold limit")
    if result["contact_model"]=="command_aware" and result["v_max"]!=2.:
        raise ValueError("Command-aware contact uses the native 2 m/s drag calibration")
    if result["hypothesis_severity"] and result["evidence_mode"]!="histogram":
        raise ValueError("Severity hypotheses require histogram evidence")
    if result["semantic_negative_cap"] and result["evidence_mode"]=="legacy":
        raise ValueError("Semantic cap requires adaptive evidence")
    if type(result["mobility_exclusion_inflation_cells"]) is not int:
        raise ValueError("mobility_exclusion_inflation_cells must be an integer")
    if type(result["mobility_max_returns"]) is not int:
        raise ValueError("mobility_max_returns must be an integer")
    if result["mobility_firm_slip"] >= result["mobility_slip_threshold"]:
        raise ValueError("mobility_firm_slip must be below mobility_slip_threshold")
    if result["mobility_backoff_m"] > result["mobility_max_backtrack_m"]:
        raise ValueError("mobility_backoff_m exceeds the maximum checked backtrack")
    if result["mobility_anchor_fallback_m"] > result["mobility_backoff_m"]:
        raise ValueError("Fallback anchor minimum exceeds preferred distance")
    if result["mobility_guard"] and result["feasibility_mode"] != "checked":
        raise ValueError("mobility_guard requires feasibility_mode=checked")
    for key in ("traction_bins", "mppi_samples", "controller_seed", "hold_observation_turns"):
        if type(result[key]) is not int:
            raise ValueError(f"{key} must be an integer")
    if result["hypothesis_mode"] == "revisable" and result["evidence_mode"] == "legacy":
        raise ValueError("Revisable hypotheses require adaptive evidence")
    if result["evidence_mode"]!="legacy" and result["hypothesis_mode"]!="revisable" and result["patch_update"]!="none":
        raise ValueError("Adaptive evidence requires revisable hypotheses or patch_update=none")
    if result["mobility_avoidance_mode"] == "hypothesis" and result["hypothesis_mode"] != "revisable":
        raise ValueError("Hypothesis avoidance requires revisable hypotheses")
    if result["mobility_response"] == "graded" and result["mobility_avoidance_mode"] != "hypothesis":
        raise ValueError("Graded recovery requires hypothesis avoidance")
    if result["tracker"] != "legacy" and result["feasibility_mode"] != "checked":
        raise ValueError("Experimental trackers require checked feasibility")
    if (result["mobility_anchor_policy"] != "nearest" or result["mobility_reverse_checkpoint"]
            or result["mobility_forecast"] not in ("off", "observe")):
        if not result["mobility_guard"] or result["information_mode"] != "normal":
            raise ValueError("Active mobility experiments require measured recovery and normal observations")
    return result


def catalogue():
    constructed = {"v_max", "lam_plan", "lam", "k", "h", "h_map", "h_slip", "h_att",
                   "monitor_lookahead_m", "monitor_arming_s", "slip_sigma", "att_sigma_deg",
                   "allow_revert", "period", "tau", "tracker_lookahead_m", "tracker_w_max", "tracker_a_brake",
                   "monitor_validity_gate", "contact_max_yaw_rate", "contact_max_tilt_deg",
                   "prior_soft", "prior_strength", "soft_prior_level", "prior_slope_deg", "prior_slope_std"}
    constructed |= {k for k,p in PARAMETERS.items() if p.group == "mobility"} | {"mobility_guard"}
    return [{"key": key, **asdict(spec),
             "binding": "construction or reset of component" if key in constructed else "read during a call or commitment"}
            for key, spec in PARAMETERS.items()]
