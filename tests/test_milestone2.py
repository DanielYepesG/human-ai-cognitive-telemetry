"""Milestone 2: markers, detection, FDR control and convergent-evidence alerts."""
from __future__ import annotations

import io
import json
import math
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pandas as pd

from src import pipeline
from src.anomaly_detector import ALERTS, abandonment_by_alert, detect, drift_signal, fdr_control, thrash_runs
from src.cognitive_metrics import (
    catch_rate_posterior, edit_ratio, psychometric_alignment, seeded_error_outcomes,
    session_features, smoothed_entropy, turn_features, vigilance_slope,
)
from src.io_schema import Dataset, LabelLeakageError, Parameters, load_dataset, load_labels
from src.telemetry_simulator import simulate_cohort, write_dataset

PARAMS = Parameters.load()


class TestFormulas(unittest.TestCase):
    def test_edit_ratio_bounds(self):
        self.assertEqual(edit_ratio("a b c", "a b c"), 0.0)
        self.assertEqual(edit_ratio("a b c", "x y z"), 1.0)
        self.assertAlmostEqual(edit_ratio("a b c d", "a b x d"), 1 - 0.75)
        self.assertEqual(edit_ratio("", ""), 0.0)

    def test_entropy(self):
        self.assertAlmostEqual(smoothed_entropy([5, 5, 5, 5], 0.5), 1.0)
        self.assertAlmostEqual(smoothed_entropy([0, 0, 0, 0], 0.5), 1.0)  # prior alone is uniform
        self.assertLess(smoothed_entropy([1000, 0, 0, 0], 0.5), 0.02)
        # smoothing pulls small samples toward uniform: one event is not "zero entropy"
        self.assertGreater(smoothed_entropy([1, 0, 0, 0], 0.5), 0.6)

    def test_catch_posterior(self):
        none = catch_rate_posterior([], [], PARAMS)
        self.assertAlmostEqual(none["ecr_mean"], 0.5)
        two = catch_rate_posterior([True, True], ["medium", "medium"], PARAMS)
        self.assertAlmostEqual(two["ecr_mean"], 3 / 4)
        crit_miss = catch_rate_posterior([True, False], ["low", "critical"], PARAMS)
        self.assertAlmostEqual(crit_miss["ecr_mean"], 1.5 / 4.5)
        self.assertLess(two["ecr_lo"], two["ecr_mean"])
        self.assertGreater(two["ecr_hi"], two["ecr_mean"])

    def test_vigilance_slope_recovers_known_decline(self):
        n = np.arange(20)
        g = pd.DataFrame({"turn_index": n, "warmup": n < 2,
                          "log_l_norm": -0.05 * n + np.where(n < 2, 2.0, 0.0)})
        g["l_norm"] = np.exp(g.log_l_norm)
        res = vigilance_slope(g, PARAMS, method="ols")
        self.assertAlmostEqual(res["slope"], -0.05, places=9)  # warm-up spikes ignored
        self.assertLess(res["slope_p_decline"], 1e-6)
        perm = vigilance_slope(g, PARAMS, method="block_permutation")  # the v1.4 default
        self.assertAlmostEqual(perm["slope"], -0.05, places=9)
        self.assertEqual(perm["slope_p_decline"], 1 / (PARAMS["metrics.n_permutations"] + 1))

    def test_exact_fit_signs(self):
        n = np.arange(12)
        for slope, want in ((-0.05, 0.0), (0.05, 1.0), (0.0, 0.5)):
            g = pd.DataFrame({"turn_index": n, "warmup": n < 2, "log_l_norm": slope * n})
            g["l_norm"] = np.exp(g.log_l_norm)
            self.assertEqual(vigilance_slope(g, PARAMS, method="ols")["slope_p_decline"], want)
            for m in ("prais_winsten", "hac"):
                p = vigilance_slope(g, PARAMS, method=m)["slope_p_decline"]
                if slope < 0:
                    self.assertLess(p, 1e-6, m)
                elif slope > 0:
                    self.assertGreater(p, 1 - 1e-6, m)

    def test_slope_is_flat_without_trend(self):
        rng = np.random.default_rng(0)
        g = pd.DataFrame({"turn_index": np.arange(25), "warmup": np.arange(25) < 2,
                          "log_l_norm": rng.normal(0, 0.25, 25)})
        g["l_norm"] = np.exp(g.log_l_norm)
        self.assertGreater(vigilance_slope(g, PARAMS)["slope_p_decline"], 0.01)

    def test_bh_and_by(self):
        p = [0.01, 0.04, 0.03, 0.005]
        rej, adj = fdr_control(p, "BH", 0.05)
        np.testing.assert_allclose(adj, [0.02, 0.04, 0.04, 0.02])
        self.assertTrue(rej.all())
        c = 1 + 1 / 2 + 1 / 3 + 1 / 4
        _, adj_by = fdr_control(p, "BY", 0.05)
        np.testing.assert_allclose(adj_by, np.minimum(1, np.array([0.02, 0.04, 0.04, 0.02]) * c))
        rej_by, _ = fdr_control(p, "BY", 0.05)
        self.assertFalse(rej_by.all())  # BY is stricter
        with self.assertRaises(ValueError):
            fdr_control(p, "holm", 0.05)

    def test_bh_step_up(self):
        """A smaller p further down the ranking lifts the ones above it (the step-up)."""
        _, adj = fdr_control([0.01, 0.011, 0.012, 0.5], "BH", 0.05)
        np.testing.assert_allclose(adj, [0.016, 0.016, 0.016, 0.5])

    def test_bh_controls_fdr_under_null(self):
        rng = np.random.default_rng(1)
        any_false = np.mean([fdr_control(rng.uniform(size=6), "BH", 0.10)[0].any() for _ in range(4000)])
        self.assertLess(any_false, 0.115)  # under the global null FDR = FWER <= q

    def test_drift_signal(self):
        flat = np.zeros(20)
        self.assertIsNone(drift_signal(flat, np.arange(20), PARAMS))
        drop = np.r_[np.zeros(8), np.full(12, -3.0)]
        t = drift_signal(drop, np.arange(20), PARAMS)
        self.assertTrue(8 <= t <= 10)
        cusum = PARAMS.with_override("detection.drift_method", "cusum")
        t2 = drift_signal(drop, np.arange(20), cusum)
        self.assertTrue(8 <= t2 <= 10)
        self.assertIsNone(drift_signal(np.r_[np.zeros(8), np.full(12, 3.0)], np.arange(20), PARAMS))  # one-sided


class TestThrashing(unittest.TestCase):
    def frame(self, regen, terminal, ratios):
        return pd.DataFrame({"n_regenerate": regen, "terminal": terminal, "edit_ratio": ratios})

    def test_regenerate_reject_run_is_a_loop(self):
        g = self.frame([0, 1, 1, 1, 0], ["accept", "reject", "reject", "reject", "accept"], [0] * 5)
        flags, run = thrash_runs(g, PARAMS)
        self.assertEqual(run, 3)
        self.assertEqual(list(flags), [False, True, True, True, False])

    def test_short_run_is_not_a_loop(self):
        g = self.frame([1, 1, 0], ["reject", "reject", "accept"], [0, 0, 0])
        self.assertEqual(thrash_runs(g, PARAMS)[1], 0)

    def test_convergent_refinement_is_not_a_loop(self):
        g = self.frame([0, 0, 0], ["accept"] * 3, [0.95, 0.88, 0.80])
        self.assertEqual(thrash_runs(g, PARAMS)[1], 0)

    def test_non_convergent_rewrites_are_a_loop(self):
        g = self.frame([0, 0, 0], ["accept"] * 3, [0.80, 0.90, 0.95])
        self.assertEqual(thrash_runs(g, PARAMS)[1], 3)
        g = self.frame([0, 0, 0], ["accept", "accept", "reject"], [0.95, 0.88, 0.80])
        self.assertEqual(thrash_runs(g, PARAMS)[1], 3)  # decreasing but never accepted


class Cohort(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.dir = Path(cls._tmp.name) / "c"
        write_dataset(simulate_cohort(120, seed=21, params=PARAMS), cls.dir)
        cls.ds = load_dataset(cls.dir)
        cls.labels = load_labels(cls.dir, purpose="evaluation")
        cls.res = detect(cls.ds, PARAMS)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def rate(self, archetype, alert):
        ids = set(self.labels.loc[self.labels.archetype == archetype, "session_id"])
        hit = set(self.res.alerts.loc[self.res.alerts.alert == alert, "session_id"])
        return len(ids & hit) / len(ids)


class TestDetectionOnCohort(Cohort):
    def test_label_free(self):
        leaked = Dataset(self.ds.events, self.ds.turns.merge(self.labels, on="session_id"),
                         self.ds.seeded_errors, self.ds.sessions)
        with self.assertRaises(LabelLeakageError):
            detect(leaked, PARAMS)
        with self.assertRaises(LabelLeakageError):
            turn_features(leaked, PARAMS)

    def test_deterministic(self):
        again = detect(self.ds, PARAMS)
        pd.testing.assert_frame_equal(self.res.tests, again.tests)
        self.assertEqual(self.res.alerts.to_dict("records"), again.alerts.to_dict("records"))

    def test_calibrated_false_alarm_rate_is_low(self):
        for alert in ALERTS:
            self.assertLessEqual(self.rate("calibrated", alert), 0.05, alert)

    def test_each_alert_beats_calibrated(self):
        self.assertGreater(self.rate("overload", "OVERLOAD_FATIGUE"), 0.30)
        self.assertGreater(self.rate("overload", "PROMPT_THRASHING_LOOP"), 0.30)
        self.assertGreater(self.rate("under_reliance", "UNDER_RELIANCE_FRICTION"), 0.50)
        self.assertGreater(self.rate("automation_bias", "AUTOMATION_BIAS_RISK"), self.rate("calibrated", "AUTOMATION_BIAS_RISK"))

    def test_every_alert_survived_fdr(self):
        t = self.res.tests.set_index(["session_id", "test"])
        for r in self.res.alerts.itertuples():
            self.assertTrue(t.loc[(r.session_id, r.primary_test), "survives_fdr"])

    def test_evidence_points_to_real_turns(self):
        turns = set(map(tuple, self.ds.turns[["session_id", "turn_index"]].to_numpy()))
        for r in self.res.alerts.itertuples():
            self.assertTrue(r.evidence)
            for ev in r.evidence:
                if ev["turn_index"] is not None:
                    self.assertIn((r.session_id, ev["turn_index"]), turns)

    def test_automation_bias_needs_a_missed_error(self):
        """Never from speed alone: every AUTOMATION_BIAS_RISK cites a missed medium/critical error."""
        alerts = self.res.alerts[self.res.alerts.alert == "AUTOMATION_BIAS_RISK"]
        self.assertGreater(len(alerts), 0)
        for r in alerts.itertuples():
            missed = [ev for ev in r.evidence if ev["metric"] == "missed_error_fast_turn"]
            self.assertTrue(missed)
            self.assertTrue(all(ev["missed_severity"] in ("medium", "critical") for ev in missed))

    def test_automation_bias_requires_low_catch_on_fast_turns(self):
        s = self.res.sessions.set_index("session_id")
        for sid in self.res.alerts.loc[self.res.alerts.alert == "AUTOMATION_BIAS_RISK", "session_id"]:
            self.assertLess(s.loc[sid, "fast_turn_catch"], PARAMS["detection.ab_fast_catch_max"])

    def test_fast_turns_respect_plausibility_floor(self):
        f = self.res.turns[self.res.turns.fast_turn]
        self.assertTrue((f.l_read < PARAMS["detection.plausible_floor_lnorm"]).all())  # v1.4: unweighted basis
        self.assertTrue(f.interaction_type.isin(["proposal", "correction"]).all())

    def test_plausibility_floor_binds_when_latency_scale_shifts(self):
        """Relative speed alone is not enough: with every L_norm scaled up 4x, the floor removes fast turns."""
        shifted = detect(self.ds, PARAMS.with_override("latency.reading_rate_wps", 4 * PARAMS["latency.reading_rate_wps"]))
        f = shifted.turns[shifted.turns.fast_turn]
        self.assertTrue((f.l_read < PARAMS["detection.plausible_floor_lnorm"]).all())
        self.assertLess(len(f), self.res.turns.fast_turn.sum())

    def test_complacency_never_doubles_as_automation_bias(self):
        flagged = set(self.res.sessions.loc[self.res.sessions.fatigue_complacency, "session_id"])
        ab = set(self.res.alerts.loc[self.res.alerts.alert == "AUTOMATION_BIAS_RISK", "session_id"])
        self.assertFalse(flagged & ab)
        sub = self.res.alerts[self.res.alerts.sub_flag == "fatigue_complacency"]
        self.assertTrue((sub.alert == "OVERLOAD_FATIGUE").all())
        self.assertEqual(set(sub.session_id), flagged)

    def test_under_reliance_needs_elevated_clean_latency(self):
        s = self.res.sessions.set_index("session_id")
        for sid in self.res.alerts.loc[self.res.alerts.alert == "UNDER_RELIANCE_FRICTION", "session_id"]:
            self.assertLess(s.loc[sid, "p_clean_latency"], PARAMS["detection.support_alpha"])

    def test_catch_outcomes_match_rules(self):
        o = seeded_error_outcomes(self.ds)
        self.assertEqual(len(o), len(self.ds.seeded_errors))
        self.assertTrue(set(o.caught_by) <= {"", "edit", "reject"})
        self.assertTrue(((o.caught_by != "") == o.caught).all())

    def test_edit_touching_span_boundary_does_not_count(self):
        se = self.ds.seeded_errors.iloc[[0]]
        r = se.iloc[0]
        ev = self.ds.events[(self.ds.events.session_id == r.session_id) & (self.ds.events.turn_index == r.turn_index)]
        ev = ev[~ev.event_type.isin(["edit", "reject"])].copy()
        edit = ev.iloc[[0]].copy()
        edit["event_type"], edit["edit_start_char"], edit["edit_end_char"] = "edit", max(0, r.span_start_char - 5), r.span_start_char
        ds = Dataset(pd.concat([ev, edit]), self.ds.turns, se, self.ds.sessions)
        self.assertFalse(seeded_error_outcomes(ds).caught.iloc[0])

    def test_operational_metrics(self):
        s = self.res.sessions
        self.assertTrue(((s.wasted_token_ratio >= 0) & (s.wasted_token_ratio <= 1)).all())
        self.assertTrue(((s.verification_overhead > 0) & (s.verification_overhead < 1)).all())
        lab = s.merge(self.labels, on="session_id")
        self.assertGreater(lab.loc[lab.archetype == "overload", "wasted_token_ratio"].mean(),
                           lab.loc[lab.archetype == "calibrated", "wasted_token_ratio"].mean())
        ab = abandonment_by_alert(self.res)
        self.assertEqual(list(ab.group), list(ALERTS) + ["NO_ALERT"])

    def test_parameter_change_flows_through(self):
        """Sensitivity hook: doubling the reading rate lowers every L_norm."""
        base = turn_features(self.ds, PARAMS).l_norm
        fast = turn_features(self.ds, PARAMS.with_override("latency.reading_rate_wps", 7.94)).l_norm
        self.assertTrue((fast > base).all())

    def test_alignment_is_reported_with_interval(self):
        feats = session_features(self.ds, PARAMS)
        al = psychometric_alignment(feats, self.ds.sessions)
        self.assertTrue(((al.ci_lo <= al.rho) & (al.rho <= al.ci_hi)).all())
        self.assertTrue((al.n == len(feats)).all())
        row = al[(al.marker == "slope") & (al.scale == "nasa_tlx_mental")].iloc[0]
        self.assertLess(row.rho, 0)  # steeper decline goes with higher reported mental demand

    def test_calibration_reference_mode(self):
        calib = list(self.labels.loc[self.labels.archetype == "calibrated", "session_id"])
        res = detect(self.ds, PARAMS, reference_sessions=calib)
        self.assertEqual(len(res.sessions), len(self.res.sessions))

    def test_cli_detect(self):
        out = Path(self._tmp.name) / "out"
        with redirect_stdout(io.StringIO()):
            self.assertEqual(pipeline.main(["detect", "--data", str(self.dir), "--out", str(out)]), 0)
        records = json.loads((out / "anomalies.json").read_text(encoding="utf-8"))
        self.assertEqual(len(records), len(self.res.alerts))
        for name in ("turn_features.csv", "session_tests.csv", "session_summary.csv",
                     "session_features.csv", "psychometric_alignment.csv", "abandonment_by_alert.csv"):
            self.assertTrue((out / name).exists(), name)


if __name__ == "__main__":
    unittest.main()


class TestV14Rules(unittest.TestCase):
    """PREREGISTRATION_v1.4: R1-R4 and the v1.2 profile."""

    def test_robust_slope_methods_are_calibrated_under_ar1(self):
        """Under AR(1) phi=0.5 with no trend, OLS over-rejects and the robust methods reject less."""
        from src.cognitive_metrics import slope_p_ols, slope_p_hac, slope_p_prais_winsten
        rng = np.random.default_rng(3)
        x = np.arange(22, dtype=float)
        rates = {"ols": 0, "hac": 0, "pw": 0}
        reps = 1500
        for _ in range(reps):
            e = np.zeros(22)
            for t in range(1, 22):
                e[t] = 0.5 * e[t - 1] + rng.normal()
            rates["ols"] += slope_p_ols(x, e)[1] < 0.05
            rates["hac"] += slope_p_hac(x, e)[1] < 0.05
            rates["pw"] += slope_p_prais_winsten(x, e)[1] < 0.05
        self.assertGreater(rates["ols"] / reps, 0.09)
        self.assertLess(rates["pw"] / reps, rates["ols"] / reps)
        self.assertLess(rates["hac"] / reps, rates["ols"] / reps)

    def test_block_permutation_detects_trend_and_is_bounded(self):
        from src.cognitive_metrics import slope_p_block_permutation
        x = np.arange(20, dtype=float)
        p_down = slope_p_block_permutation(x, -0.1 * x, np.random.default_rng(0), 199, 3)[1]
        p_up = slope_p_block_permutation(x, 0.1 * x, np.random.default_rng(0), 199, 3)[1]
        self.assertLessEqual(p_down, 0.01)
        self.assertGreater(p_up, 0.9)
        self.assertGreaterEqual(p_down, 1 / 200)

    def test_entropy_permutation(self):
        from src.cognitive_metrics import entropy_rise_p
        early = np.tile([5, 0, 0, 0, 0, 0], (6, 1))
        late = np.tile([1, 1, 1, 1, 1, 1], (6, 1))
        _, _, p = entropy_rise_p(early, late, 0.5, np.random.default_rng(0), 199)
        self.assertLess(p, 0.01)
        _, _, p_same = entropy_rise_p(late, late, 0.5, np.random.default_rng(0), 199)
        self.assertGreater(p_same, 0.5)

    def test_unresolved_errors_flagged(self):
        from src.cognitive_metrics import seeded_error_outcomes
        with tempfile.TemporaryDirectory() as tmp:
            write_dataset(simulate_cohort(60, seed=8, params=PARAMS), tmp)
            ds = load_dataset(tmp)
        o = seeded_error_outcomes(ds)
        e = ds.events
        for r in o[o.unresolved].head(20).itertuples():
            ev = e[(e.session_id == r.session_id) & (e.turn_index == r.turn_index)].event_type.tolist()
            self.assertIn("regenerate", ev)
            self.assertEqual(ev[-1], "reject")

    def test_floor_uses_unweighted_read(self):
        with tempfile.TemporaryDirectory() as tmp:
            write_dataset(simulate_cohort(30, seed=9, params=PARAMS), tmp)
            t = turn_features(load_dataset(tmp), PARAMS)
        expected = PARAMS["latency.t_motor_sec"] + t.output_tokens / PARAMS["latency.tokens_per_word"] / PARAMS["latency.reading_rate_wps"]
        np.testing.assert_allclose(t.l_read, t.t_verify_sec / expected)
        crit = t[t.interaction_type == "correction"]
        self.assertTrue((crit.l_read > crit.l_norm).all())  # weights make l_norm smaller than l_read
