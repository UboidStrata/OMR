"""Passive, timestamp-aligned terrain observations and bounded contact memory.

No simulator, plotting or truth-query imports. Confidence in the existing Beta
map is evidence mass, not calibrated physical safety. Memory reuses the native
contact update with one mean observation per cell and scouting traverse.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import tempfile
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .contracts import qualified_slip

SCHEMA = "terrain-profile-v1"
EVALUATOR = "episode-repaired-v1"


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                      allow_nan=False).encode()).hexdigest()


def world_identity(terrain):
    """Opaque provenance only; exclude endpoints so traverses share a fixed world."""
    h = hashlib.sha256(json.dumps([terrain.N, terrain.res]).encode())
    for name in ("H", "soft", "rock", "hidden"):
        a = np.ascontiguousarray(getattr(terrain, name))
        h.update(name.encode()); h.update(a.dtype.str.encode()); h.update(a.tobytes())
    return h.hexdigest()


def grid_cell(x, y, n, res):
    if n < 2 or not math.isfinite(res) or res <= 0:
        raise ValueError("Invalid profile grid")
    half = (n - 1) * res / 2
    if not all(math.isfinite(v) and -half <= v <= half for v in (x, y)):
        raise ValueError("Profile coordinate is nonfinite or outside the map")
    return int(np.rint((y + half) / res)), int(np.rint((x + half) / res))


def eligibility(prop, cfg):
    required = ("v", "v_wheel", "yaw_rate", "roll", "pitch", "slip_ema", "slip_valid")
    if any(k not in prop or prop[k] is None for k in required):
        return False, "unknown_missing_measurement"
    try:
        if prop["slip_valid"] not in (True, False, 0, 1):
            return False, "invalid_validity_flag"
        if not all(math.isfinite(float(prop[k])) for k in required[:-1]):
            return False, "nonfinite_measurement"
        if not 0 <= float(prop["slip_ema"]) <= 1:
            return False, "invalid_slip_range"
        if float(prop["v_wheel"]) <= .3:
            return False, "reverse_or_slow_wheels"
        ok = qualified_slip(prop, cfg.get("contact_max_yaw_rate", .35),
                            cfg.get("contact_max_tilt_deg", 12.))
        return bool(ok), "qualified" if ok else "invalid_slip_turn_or_tilt"
    except (ValueError, TypeError, OverflowError):
        return False, "invalid_measurement"


def precontact_sample(belief, pose, prop, now, contact_gate):
    """Read existing values at the pre-step pose, before the contact write.

    Never refresh geometry, acquire a sensor sample or consume random numbers.
    Values from a dirty geometry cache are labeled stale rather than recomputed.
    """
    iy, ix = grid_cell(float(pose[0]), float(pose[1]), belief.N, belief.res)
    ok, reason = eligibility(prop, belief.cfg)
    p_soft = float(belief.a_soft[iy, ix] / (belief.a_soft[iy, ix] + belief.a_firm[iy, ix]))
    fields = dict(t_s=float(now), x_m=float(pose[0]), y_m=float(pose[1]),
                  yaw_rad=float(pose[2]), iy=iy, ix=ix,
                  eligible=int(ok), eligibility_status=reason,
                  native_contact_selected=int(contact_gate),
                  p_soft_before=p_soft, slip_prediction_before=p_soft * belief.soft_level,
                  slope_deg=float(belief.slope[iy, ix]),
                  roughness_m=float(belief.rough[iy, ix]),
                  geometry_observed=int(belief.n_obs[iy, ix] > 0),
                  geometry_fresh=int(not belief._dirty))
    for target, source in (("body_v_mps", "v"), ("wheel_v_mps", "v_wheel"),
                           ("yaw_rate_rps", "yaw_rate"), ("roll_rad", "roll"),
                           ("pitch_rad", "pitch"), ("slip_ema", "slip_ema"),
                           ("slip_valid", "slip_valid")):
        fields[target] = prop.get(source)
    return fields


SAMPLE_FIELDS = (
    "world_id", "stack_id", "config_hash", "evaluator_id", "traverse_id", "phase",
    "memory_condition", "sensor_seed", "travel_direction", "t_s", "x_m", "y_m",
    "yaw_rad", "iy", "ix", "body_v_mps", "wheel_v_mps", "yaw_rate_rps", "roll_rad",
    "pitch_rad", "slip_ema", "slip_valid", "eligible", "eligibility_status",
    "native_contact_selected", "native_contact_applied", "p_soft_before",
    "slip_prediction_before", "slope_deg", "roughness_m", "geometry_observed", "geometry_fresh",
    "heading_bin", "speed_bin", "arc_m", "station_m")


def write_csv(path, rows, fields=None):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    rows = list(rows)
    fields = list(fields or dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)


def _json_value(value):
    """Native telemetry as strict JSON; preserve nonfinite score meaning."""
    if isinstance(value, np.ndarray):
        return _json_value(value.tolist())
    if isinstance(value, np.generic):
        return _json_value(value.item())
    if isinstance(value, dict):
        return {str(k): _json_value(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_value(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return "nan" if math.isnan(value) else "inf" if value > 0 else "-inf"
    return value


def write_json(path, data):
    # Serialize before opening anything; errors cannot truncate an existing file.
    payload = json.dumps(_json_value(data), indent=2, sort_keys=True, allow_nan=False) + "\n"
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         prefix="." + path.name + ".", suffix=".tmp", delete=False) as f:
            temporary = Path(f.name)
            f.write(payload)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


class ObservationRecorder:
    """Stream raw observations; aggregate only eligible samples within a traverse."""
    def __init__(self, path, *, context, start, goal):
        self.path = Path(path); self.context = dict(context)
        self.start = np.asarray(start[:2], float); self.goal = np.asarray(goal[:2], float)
        delta = self.goal - self.start
        if not np.isfinite(delta).all() or np.linalg.norm(delta) <= 0:
            raise ValueError("Profiling requires distinct finite start and goal")
        self.axis = delta / np.linalg.norm(delta)
        self.previous = None; self.arc = 0.; self.last_t = -math.inf
        self.groups = defaultdict(list); self.cells = defaultdict(list)
        self.counts = defaultdict(int)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.file = self.path.open("x", newline="", encoding="utf-8")
        self.writer = csv.DictWriter(self.file, fieldnames=SAMPLE_FIELDS)
        self.writer.writeheader()

    def __call__(self, sample):
        row = {**self.context, **sample}
        t = float(row["t_s"])
        if not math.isfinite(t) or t <= self.last_t:
            raise ValueError("Profile times must be finite and strictly increasing")
        xy = np.array([row["x_m"], row["y_m"]], float)
        if not np.isfinite(xy).all():
            raise ValueError("Nonfinite observation pose")
        if self.previous is not None:
            self.arc += float(np.linalg.norm(xy - self.previous))
        self.previous = xy; self.last_t = t
        try: speed = abs(float(row["body_v_mps"]))
        except (TypeError, ValueError): speed = math.nan
        row["speed_bin"] = ("unknown" if not math.isfinite(speed) else
                            "below_0.3" if speed < .3 else "0.3_to_1.0" if speed < 1 else "1.0_and_above")
        row["heading_bin"] = int(((float(row["yaw_rad"]) + math.pi / 8) % (2 * math.pi)) // (math.pi / 4))
        row["arc_m"] = self.arc
        row["station_m"] = float(np.dot(xy - self.start, self.axis))
        self.writer.writerow(row)
        self.counts["samples"] += 1
        self.counts[row["eligibility_status"]] += 1
        if row["eligible"]:
            key = (int(row["iy"]), int(row["ix"]), row["heading_bin"], row["speed_bin"])
            self.groups[key].append(dict(row))
            self.cells[key[:2]].append(dict(row))

    def close(self):
        self.file.close()

    def profiles(self):
        result = []
        for (iy, ix, heading, speed), rows in sorted(self.groups.items()):
            slips = np.array([r["slip_ema"] for r in rows], float)
            fresh = [r for r in rows if r["geometry_fresh"] and r["geometry_observed"]]
            result.append(dict(**self.context, iy=iy, ix=ix, heading_bin=heading,
                speed_bin=speed, x_m=float(np.mean([r["x_m"] for r in rows])),
                y_m=float(np.mean([r["y_m"] for r in rows])), eligible_count=len(rows),
                distinct_traverse_count=1, slip_mean=float(slips.mean()),
                slip_median=float(np.median(slips)),
                within_traverse_slip_sd=float(slips.std(ddof=1)) if len(slips) > 1 else None,
                station_m=float(np.mean([r["station_m"] for r in rows])),
                slope_deg=float(np.mean([r["slope_deg"] for r in fresh])) if fresh else None,
                roughness_m=float(np.mean([r["roughness_m"] for r in fresh])) if fresh else None,
                fresh_geometry_count=len(fresh),
                evidence_provenance="qualified_forward_contact_location",
                uncertainty_kind="empirical_within_traverse_dispersion_not_independent_samples"))
        return result

    def contacts(self):
        """One vote per cell per traverse, regardless of dwell or control rate."""
        result = []
        for (iy, ix), rows in sorted(self.cells.items()):
            used = [r for r in rows if r["native_contact_applied"]]
            if not used:
                continue
            result.append(dict(traverse_id=self.context["traverse_id"], iy=iy, ix=ix,
                x_m=float(np.mean([r["x_m"] for r in used])),
                y_m=float(np.mean([r["y_m"] for r in used])),
                slip_mean=float(np.mean([r["slip_ema"] for r in used])),
                eligible_count=len(used), qualified=True,
                evidence_provenance="qualified_forward_contact_mean_per_traverse_cell"))
        return result


@dataclass
class ContactMemory:
    world_id: str
    config_hash: str
    n: int
    res: float
    contacts: list

    def validate(self, belief, world_id):
        if (world_id != self.world_id or digest(belief.cfg) != self.config_hash
                or belief.N != self.n or belief.res != self.res):
            raise ValueError("Contact memory world, configuration or grid does not match")
        if belief.cfg.get("evidence_mode", "legacy") != "legacy":
            raise ValueError("Contact memory currently supports legacy contact inference only")
        if belief.cfg.get("information_mode", "normal") != "normal":
            raise ValueError("Contact memory requires ordinary sensor observations")
        seen = set()
        for r in self.contacts:
            key = (r["traverse_id"], r["iy"], r["ix"])
            if key in seen or r.get("qualified") is not True:
                raise ValueError("Memory contains duplicate or unqualified contacts")
            seen.add(key)
            if grid_cell(r["x_m"], r["y_m"], self.n, self.res) != (r["iy"], r["ix"]):
                raise ValueError("Memory contact coordinates do not match its cell")
            if not math.isfinite(r["slip_mean"]) or not 0 <= r["slip_mean"] <= 1:
                raise ValueError("Memory has invalid slip")
            if type(r["eligible_count"]) is not int or r["eligible_count"] <= 0:
                raise ValueError("Memory must retain a positive eligible count")

    def apply(self, belief, world_id):
        # Validate the entire batch before writing any evidence.
        self.validate(belief, world_id)
        for r in self.contacts:
            belief.update_proprio(r["x_m"], r["y_m"], r["slip_mean"])

    def save(self, path):
        write_json(path, dict(schema=SCHEMA, world_id=self.world_id,
            config_hash=self.config_hash, n=self.n, res=self.res, contacts=self.contacts,
            scope="contact-only summaries; no geometry, semantics, detector or recovery state"))

    @classmethod
    def load(cls, path):
        d = json.loads(Path(path).read_text())
        if d.get("schema") != SCHEMA:
            raise ValueError("Unsupported contact memory schema")
        return cls(**{k: d[k] for k in ("world_id", "config_hash", "n", "res", "contacts")})


def repeatability(profiles):
    """Equal weight per scouting traverse, with direction/speed/heading separate."""
    groups = defaultdict(list)
    for r in profiles:
        if r["phase"] == "scout":
            key = tuple(r[k] for k in ("world_id", "iy", "ix", "travel_direction", "heading_bin", "speed_bin"))
            groups[key].append(r)
    result = []
    for key, rows in sorted(groups.items()):
        ids = [r["traverse_id"] for r in rows]
        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate profile strata for a scouting traverse")
        a = np.array([r["slip_mean"] for r in rows], float)
        result.append(dict(zip(("world_id", "iy", "ix", "travel_direction", "heading_bin", "speed_bin"), key),
            distinct_traverse_count=len(rows), eligible_count=sum(r["eligible_count"] for r in rows),
            mean_of_traverse_means=float(a.mean()),
            between_traverse_sd=float(a.std(ddof=1)) if len(rows) > 1 else None,
            repeatability_status="repeated_stratum" if len(rows) > 1 else "single_traverse_only",
            uncertainty_kind="descriptive_between_traverse_sd_not_calibrated_probability"))
    return result


def paired_outcomes(records):
    groups = defaultdict(dict)
    for r in records:
        if r["phase"] != "deliver":
            continue
        key = (r["world_id"], r["delivery_id"])
        arm = r["memory_condition"]
        if arm not in ("retained", "cleared") or arm in groups[key]:
            raise ValueError("Unexpected or duplicate delivery arm")
        groups[key][arm] = r
    result = []
    for (world, delivery), arms in sorted(groups.items()):
        if set(arms) != {"retained", "cleared"}:
            result.append(dict(world_id=world, delivery_id=delivery, pair_status="incomplete",
                               safe_goal_delta=None, penalized_time_delta_s=None))
            continue
        a, b = arms["retained"], arms["cleared"]
        for k in ("sensor_seed", "config_hash", "evaluator_id", "scouting_id", "start", "goal", "horizon_s"):
            if a[k] != b[k]:
                raise ValueError("Unmatched delivery contract: " + k)
        result.append(dict(world_id=world, delivery_id=delivery, pair_status="complete",
            safe_goal_delta=int(a["safe_success"]) - int(b["safe_success"]),
            penalized_time_delta_s=a["penalized_time_s"] - b["penalized_time_s"]))
    return result


def fixed_query_scores(memory, belief_factory, samples, cfg):
    """Both frozen maps predict the same held-out contact labels; no query writes."""
    learned = belief_factory(); prior = belief_factory()
    memory.apply(learned, memory.world_id)
    rows = []; scout_ids = {c["traverse_id"] for c in memory.contacts}
    for r in samples:
        if str(r["eligible"]) not in ("1", "True"):
            continue
        if r["world_id"] != memory.world_id or r["phase"] != "deliver" or r["memory_condition"] != "cleared":
            raise ValueError("Prediction query must be held-out cleared-arm delivery in this world")
        if r["traverse_id"] in scout_ids:
            raise ValueError("Scouting data cannot also be a held-out query")
        if not math.isfinite(float(r["slip_ema"])) or not 0 <= float(r["slip_ema"]) <= 1:
            raise ValueError("Invalid held-out slip target")
        iy, ix = grid_cell(float(r["x_m"]), float(r["y_m"]), memory.n, memory.res)
        label = float(float(r["slip_ema"]) > cfg.get("slip_label_threshold", .25))
        for arm, b in (("retained", learned), ("cleared", prior)):
            p = float(b.a_soft[iy, ix] / (b.a_soft[iy, ix] + b.a_firm[iy, ix]))
            rows.append(dict(world_id=memory.world_id, query_traverse_id=r["traverse_id"],
                iy=iy, ix=ix, t_s=float(r["t_s"]), arm=arm,
                slip_label=label, p_soft=p, brier=(p - label)**2,
                scope="same_recorded_query_frozen_contact_only_map_no_query_updates"))
    return rows
