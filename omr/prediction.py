"""Causal 0.6 s mobility-deterioration forecast from five observed control ticks."""
from collections import deque
from functools import lru_cache
import json
import math
from pathlib import Path

import numpy as np


FEATURES = (
    "command", "body_mean", "body_recent", "body_slope", "wheel_mean", "wheel_slope",
    "slip_mean", "slip_recent", "slip_slope", "slip_ema", "yaw_abs", "pitch_abs",
    "body_std", "body_ratio",
)
MODEL_PATH = Path(__file__).resolve().parents[1] / "configs" / "transition_model.json"


def eligible(proprio, command):
    keys = ("v", "v_wheel", "slip", "slip_ema", "slip_age_s", "yaw_rate", "pitch", "roll")
    return (
        all(k in proprio and math.isfinite(proprio[k]) for k in keys)
        and bool(proprio.get("slip_valid"))
        and 0 <= proprio["slip_age_s"] <= .21
        and .4 <= command[0] <= 2.001
        and abs(command[1]) <= .1
        and proprio["v_wheel"] >= .4
        and abs(proprio["yaw_rate"]) <= .5
        and max(abs(proprio["roll"]), abs(proprio["pitch"])) <= math.radians(8)
    )


def features(history):
    """Use the original feature order and the previously dispatched command."""
    if len(history) != 5 or not all(eligible(r["p"], r["previous"]) for r in history):
        return None
    command = history[-1]["previous"][0]
    if any(abs(r["previous"][0] - command) > .05 for r in history):
        return None
    if any(not .05 <= b["t"] - a["t"] <= .16 for a, b in zip(history, list(history)[1:])):
        return None

    def series(key):
        return np.array([r["p"][key] for r in history], dtype=float)

    elapsed = history[-1]["t"] - history[0]["t"]

    def slope(values):
        return (values[-2:].mean() - values[:2].mean()) / elapsed

    body, wheel, slip = series("v"), series("v_wheel"), series("slip")
    return np.array([
        command, body.mean(), body[-2:].mean(), slope(body), wheel.mean(), slope(wheel),
        slip.mean(), slip[-2:].mean(), slope(slip), series("slip_ema").mean(),
        np.abs(series("yaw_rate")).mean(), np.abs(series("pitch")).mean(),
        body.std(), body.mean() / command,
    ])


def design(features, model):
    x = np.atleast_2d(np.asarray(features, float))
    command, _, recent, change, _, _, slip, tail, slip_change, *_ = x.T
    ratio = x[:, -1]
    if model == "current_only":
        return np.column_stack([command, recent, ratio, slip])
    if model == "trend_only":
        return np.column_stack([recent, recent + .6 * change, change, slip_change])
    if model == "full_linear":
        return x
    if model == "full_interactions":
        return np.column_stack([
            x, recent + .6 * change, recent * tail, command * tail, ratio * change,
            tail * slip_change, np.maximum(-change, 0), np.maximum(slip_change, 0),
        ])
    raise ValueError(f"Unknown mobility forecast model {model!r}")


@lru_cache(maxsize=1)
def frozen_model():
    bundle = json.loads(MODEL_PATH.read_text())
    if tuple(bundle["features"]) != FEATURES or bundle["horizon_s"] != .6:
        raise ValueError("Unexpected frozen mobility model format")
    return bundle


def probabilities(bundle, samples, model):
    samples = np.atleast_2d(samples)
    if model == "persistence":
        return (samples[:, 2] <= .25).astype(float)
    if model == "hybrid":
        weight = np.clip(np.maximum(np.maximum(-samples[:, 3], 0) / .5,
                                    np.maximum(samples[:, 8], 0) / .5), 0, 1)
        return (weight * probabilities(bundle, samples, "full_interactions")
                + (1 - weight) * probabilities(bundle, samples, "current_only"))
    fit = bundle["models"][model]
    scaled = (design(samples, model) - fit["mean"]) / fit["scale"]
    logits = np.clip(scaled @ np.asarray(fit["coef"]) + fit["intercept"], -35, 35)
    return 1 / (1 + np.exp(-logits))


class MobilityForecast:
    """Per-episode forecast with an optional local decision cost."""
    def __init__(self, mode, model):
        self.mode = mode
        self.model = model
        self.bundle = frozen_model()
        self.threshold = self.bundle["thresholds"][self.model]
        self.window = deque(maxlen=5)
        self.probe_locations = []
        self.reset()

    def reset(self):
        self.window.clear()
        self.sample = self.probability = None
        self.consecutive_alarms = 0
        self.probe = None

    def observe(self, time, proprio, command):
        if not eligible(proprio, command):
            self.reset()
            return
        self.window.append(dict(t=time, p=dict(proprio), previous=tuple(command)))
        self.sample = features(self.window)
        self.probability = (float(probabilities(self.bundle, self.sample, self.model)[0])
                            if self.sample is not None else None)
        alarm = self.probability is not None and self.probability >= self.threshold
        self.consecutive_alarms = self.consecutive_alarms + 1 if alarm else 0

    @property
    def deteriorating(self):
        if self.consecutive_alarms < 3:
            return False
        recent, slope = self.sample[2:4]
        return recent <= .25 or (recent <= .85 and slope <= -.2)

    def local_penalty(self, path, pose):
        """Charge aligned departure only, with all native feasibility vetoes intact."""
        if not self.deteriorating or len(path) < 2:
            return 0.
        xy = np.asarray(pose[:2])
        direction = np.array([math.cos(pose[2]), math.sin(pose[2])])
        offsets = np.asarray(path) - xy
        candidates = offsets[np.linalg.norm(offsets, axis=1) >= .5]
        if len(candidates) and np.dot(candidates[0], direction) >= .866 * np.linalg.norm(candidates[0]):
            return 12 * self.probability
        return 0.

    def speed_limit(self, command, *, now, pose, strategy, recovery):
        """Bounded forward observation with the same admission for both controls."""
        v, w = command
        if v < .4 or abs(w) > .1:
            self.probe = None
            return command
        if self.mode in ("probe", "matched_cap", "combined"):
            result = self.probe_limit(now, pose, strategy, recovery)
            if result == "yield":
                return 0., 0.
            if result == "cap" and v > .8:
                return .8, w * .8 / v
        if (self.mode in ("speed_cap", "combined") and v > .8 and self.stable_progress
                and self.sample[7] >= .25):
            return .8, w * .8 / v
        return command

    @property
    def stable_progress(self):
        if self.sample is None:
            return False
        recent, slope = self.sample[2:4]
        return .3 <= recent <= .85 and abs(slope) <= .2 and self.sample[12] <= .15

    def probe_limit(self, now, pose, strategy, recovery):
        managed = self.mode != "matched_cap"
        xy = np.asarray(pose[:2], float)
        if self.probe is not None:
            started, last, distance, version = self.probe
            distance += float(np.linalg.norm(xy - last))
            self.probe = None
            if version != strategy.plan_version or now - started >= 1.5 or distance >= 1.:
                return None
            if (managed and now - started >= .6 and self.probability is not None
                    and self.probability < self.threshold and self.stable_progress):
                return None
            slack = self.probe_reserve(recovery, pose, now)
            if slack is None or slack < 1.5 or (managed and self.deteriorating):
                return "yield"
            self.probe = started, xy, distance, version
            return "cap"
        if (self.probability is not None and self.probability >= .5 * self.threshold
                and not self.deteriorating and self.sample[7] >= .25
                and len(self.probe_locations) < 2
                and all(np.linalg.norm(xy - last) >= 3. for last in self.probe_locations)):
            slack = self.probe_reserve(recovery, pose, now)
            if slack is not None and slack >= 4.:
                self.probe_locations.append(xy)
                self.probe = now, xy, 0., strategy.plan_version
                return "cap"
        return None

    @staticmethod
    def probe_reserve(recovery, pose, now):
        path = recovery.choose_backtrack(pose)
        return recovery.return_slack(pose, path, now) if path is not None else None

    def snapshot(self):
        return dict(model=self.model, probability=self.probability, threshold=self.threshold,
                    deterioration_alarm=self.deteriorating, probe_active=self.probe is not None,
                    probe_attempts=len(self.probe_locations))
