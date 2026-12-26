"""v0.7.1: tests for the v1.4 evaluation code (second audit, G6) and for the G1 fix."""
from __future__ import annotations

import inspect
import unittest

import numpy as np
import pandas as pd

from src import evaluation as ev
from src.cognitive_metrics import slope_p_block_permutation
from src.io_schema import Parameters

PARAMS = Parameters.load()


class TestSelectionRules(unittest.TestCase):
    def table(self, rates):
        return pd.DataFrame({"method": list(rates), "fpr": list(rates.values()), "n": 300})

    def test_slope_closest_to_five_within_six(self):
        t = self.table({"prais_winsten": 0.064, "hac": 0.10, "block_permutation": 0.042, "ols": 0.05})
        self.assertEqual(ev.choose_slope_method(t), ("block_permutation", True))  # ols is not a candidate

    def test_slope_tie_goes_to_preregistered_order(self):
        t = self.table({"prais_winsten": 0.055, "hac": 0.045, "block_permutation": 0.055})
        self.assertEqual(ev.choose_slope_method(t), ("prais_winsten", True))

    def test_slope_none_within_target(self):
        t = self.table({"prais_winsten": 0.09, "hac": 0.07, "block_permutation": 0.08})
        self.assertEqual(ev.choose_slope_method(t), ("hac", False))

    def test_rubber_stamp_ties_go_to_larger(self):
        m = pd.DataFrame({"value": [0.5, 1.0, 1.25, 1.5], "tpr": [0.2, 0.2, 0.2, 0.18],
                          "fpr_calibrated": [0, 0, 0, 0], "misattribution": [0.01, 0.01, 0.01, 0.0]})
        self.assertEqual(ev.choose_rubber_stamp_z(m), (1.25, True))

    def test_rubber_stamp_infeasible(self):
        m = pd.DataFrame({"value": [0.5, 1.0], "tpr": [0.3, 0.2], "fpr_calibrated": [0.2, 0.1],
                          "misattribution": [0.0, 0.0]})
        self.assertEqual(ev.choose_rubber_stamp_z(m), (2.0, False))


class TestSeedHygiene(unittest.TestCase):
    def test_quick_mode_never_touches_protected_seeds(self):
        src = inspect.getsource(ev.run_evaluation_v14)
        protected = set(ev.V14_HOLDOUT_SEEDS) | {ev.V14_SENSITIVITY_SEED, ev.V14_CONTOUR_SEED}
        quick_line = [l for l in src.splitlines() if "if quick else" in l]
        quick_seeds = {int(x) for l in quick_line for x in __import__("re").findall(r"\b9\d\d\b", l)}
        self.assertTrue(quick_seeds)
        self.assertFalse(quick_seeds & protected)
        self.assertFalse(quick_seeds & set(ev.CALIBRATION_SEEDS))

    def test_full_mode_requires_300_sessions(self):
        with self.assertRaises(ValueError):
            ev.run_evaluation_v14("/tmp/never", n_sessions=60, quick=False)

    def test_v12_profile(self):
        p = PARAMS.v12_profile()
        self.assertEqual(p["metrics.slope_method"], "ols")
        self.assertEqual(p["metrics.entropy_test"], "chi_square")
        self.assertEqual(p["metrics.unresolved_errors"], "count")
        self.assertEqual(p["detection.plausible_floor_basis"], "weighted_lnorm")
        self.assertEqual(p["detection.rubber_stamp_z"], 1.0)


class TestDeliveredAndSensitivity(unittest.TestCase):
    def test_delivered_keeps_two_turn_alerts_only(self):
        a = pd.DataFrame({"session_id": ["a", "b", "c"], "alert": ["X"] * 3, "evidence": [
            [{"turn_index": 1}, {"turn_index": 2}],
            [{"turn_index": 1}, {"turn_index": 1}, {"turn_index": None}],
            [{"turn_index": None}]]})
        self.assertEqual(list(ev.delivered_alerts(a).session_id), ["a"])

    def test_sensitivity_covers_every_numeric_analysis_parameter(self):
        keys = {k for k, _ in ev.sensitivity_keys_v14(PARAMS)}
        view = PARAMS.analysis_view()
        def is_numeric(v):
            if isinstance(v, bool) or isinstance(v, str):
                return False
            if isinstance(v, dict):
                return any(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v.values())
            return isinstance(v, (int, float))
        numeric = [k for k in view.keys() if is_numeric(view[k])]
        self.assertEqual(set(numeric), keys)
        self.assertNotIn("simulator", " ".join(keys))


class TestBlockPermutationTies(unittest.TestCase):
    """Second audit, G1: the identity order must count as <= observed."""

    def test_constant_series_gives_p_one(self):
        x = np.arange(15, dtype=float)
        _, p = slope_p_block_permutation(x, np.full(15, 0.3), np.random.default_rng(0), 199, 3)
        self.assertEqual(p, 1.0)

    def test_p_never_below_number_of_distinct_orders(self):
        """10 points in blocks of 3 = 4 blocks = 24 orders, so p >= about 1/24 (here at least 3/200)."""
        rng = np.random.default_rng(1)
        x = np.arange(10, dtype=float)
        for _ in range(200):
            y = rng.normal(size=10) - 0.5 * x
            _, p = slope_p_block_permutation(x, y, np.random.default_rng(2), 199, 3)
            self.assertGreaterEqual(p, 1 / 24 - 0.03)


if __name__ == "__main__":
    unittest.main()
