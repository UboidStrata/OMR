"""Regression tests for the integrated mobility profiles."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from omr.configuration import load
from omr.control import HybridTracker, RegulatedTracker
from omr.mapping import BeliefMap
from omr.mobility import MobilityRecovery
from omr.prediction import FEATURES, MobilityForecast, features, frozen_model, probabilities


def proprio(speed):
    return dict(v=speed, v_wheel=1., slip=1. - speed, slip_ema=.5,
                slip_valid=True, slip_age_s=0., yaw_rate=0., pitch=0., roll=0.)


class ForecastTests(unittest.TestCase):
    def test_five_causal_ticks_and_stale_reset(self):
        model = MobilityForecast("observe", "full_interactions")
        history = [dict(t=i / 10, p=proprio(.7 - i / 10), previous=(1., 0.))
                   for i in range(5)]
        sample = features(history)
        self.assertEqual(len(sample), len(FEATURES))
        self.assertAlmostEqual(sample[2], .35)
        self.assertAlmostEqual(sample[3], -.75)
        for row in history:
            model.observe(row["t"], row["p"], row["previous"])
        expected = probabilities(frozen_model(), sample, "full_interactions")[0]
        self.assertAlmostEqual(model.probability, expected)
        model.observe(.5, {**proprio(.3), "slip_age_s": .3}, (1., 0.))
        self.assertIsNone(model.probability)
        self.assertFalse(model.deteriorating)

    def test_matched_probe_admission_and_active_exit(self):
        model, control = [MobilityForecast(mode, "full_interactions")
                          for mode in ("probe", "matched_cap")]
        strategy = SimpleNamespace(plan_version=0)
        for arm in (model, control):
            arm.probability = arm.threshold
            arm.sample = np.zeros(len(FEATURES))
            arm.sample[7] = .3
        with patch.object(MobilityForecast, "probe_reserve", return_value=5.):
            for arm in (model, control):
                self.assertEqual(arm.speed_limit((1., .1), now=0., pose=(0., 0., 0.),
                                                strategy=strategy, recovery=None), (.8, .1 * .8))
                arm.consecutive_alarms = 3
            self.assertEqual(model.speed_limit((1., 0.), now=.3, pose=(.2, 0., 0.),
                                               strategy=strategy, recovery=None), (0., 0.))
            self.assertEqual(control.speed_limit((1., 0.), now=.3, pose=(.2, 0., 0.),
                                                 strategy=strategy, recovery=None), (.8, 0.))


class RecoveryTests(unittest.TestCase):
    def test_timed_anchor_respects_horizon_and_path_checks(self):
        cfg = load(overrides={"mobility_anchor_policy": "time_reserve",
                              "mobility_anchor_fallback_m": 1.5})
        recovery = MobilityRecovery(BeliefMap(31, .5, cfg=cfg), cfg)
        recovery.history = [dict(t=float(i), xy=np.array([i, 0.]), firm=True, yaw=0.)
                            for i in range(4)]
        recovery.last_time = 4.
        recovery.mission_horizon = 10.
        with patch.object(recovery, "geometry_clear", return_value=True):
            route = recovery.choose_backtrack((4., 0., 0.))
            np.testing.assert_array_equal(route[-1], [2., 0.])
            recovery.mission_horizon = 6.
            self.assertIsNone(recovery.choose_backtrack((4., 0., 0.)))

    def test_hybrid_keeps_hard_stop_and_limits_fallback(self):
        cfg = load(overrides={"tracker": "hybrid"})
        tracker = HybridTracker(BeliefMap(31, .5, cfg=cfg), cfg)
        path = np.array([[0., 0.], [2., 0.]])
        pose = (0., 0., 0.)
        with patch.object(tracker.pursuit, "step", return_value=(0., 0., 0)):
            with patch.object(RegulatedTracker, "step", return_value=(.2, 0., 0)) as fallback:
                tracker.pursuit.last_stop_reason = "lethal_horizon"
                self.assertEqual(tracker.step(pose, path), (0., 0., 0))
                fallback.assert_not_called()
                tracker.pursuit.last_stop_reason = "obstacle_chord"
                self.assertEqual(tracker.step(pose, path), (.2, 0., 0))
                tracker.observe(proprio(0.), (0., 0.), .1, time_s=3.3)
                self.assertEqual(tracker.step(pose, path), (0., 0., 0))
                self.assertEqual(fallback.call_count, 1)
