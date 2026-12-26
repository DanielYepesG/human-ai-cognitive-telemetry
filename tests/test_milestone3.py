"""Milestone 3: offline advisor with guardrails, and the evaluation module."""
from __future__ import annotations

import copy
import io
import json
import socket
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pandas as pd

from src import pipeline
from src.anomaly_detector import ALERTS, detect
from src.evaluation import (
    _recovery_cell, alert_rates, choose, operating_point, ppv, recovery_grid, roc_by_alert, run_evaluation,
    select_rubber_stamp_z, sensitivity, strategy_a, strategy_b, verdicts, wilson,
)
from src.io_schema import Parameters, load_dataset, load_labels
from src.telemetry_simulator import simulate_cohort, write_dataset
from src.ux_advisor_agent import (
    AdviceValidationError, advise, allowed_numbers, build_anomaly_dicts, validate_payload,
)

PARAMS = Parameters.load()


class Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.dir = Path(cls._tmp.name) / "c"
        write_dataset(simulate_cohort(80, seed=31, params=PARAMS), cls.dir)
        cls.ds = load_dataset(cls.dir)
        cls.labels = load_labels(cls.dir, purpose="evaluation")
        cls.res = detect(cls.ds, PARAMS)
        cls.anomalies = build_anomaly_dicts(cls.res.alerts, cls.res.sessions, cls.res.tests)
        cls.payloads = [advise(a) for a in cls.anomalies]

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def actionable(self):
        for a, p in zip(self.anomalies, self.payloads):
            if p["status"] == "ACTIONABLE":
                return a, p
        self.fail("no actionable session in the fixture")


class TestAdvisor(Base):
    def test_one_valid_payload_per_session(self):
        self.assertEqual(len(self.payloads), len(self.ds.sessions))
        for a, p in zip(self.anomalies, self.payloads):
            validate_payload(p, a)

    def test_both_statuses_occur(self):
        statuses = {p["status"] for p in self.payloads}
        self.assertEqual(statuses, {"ACTIONABLE", "NO_ACTIONABLE_ANOMALY"})

    def test_no_alert_means_no_actionable_anomaly(self):
        for a, p in zip(self.anomalies, self.payloads):
            if not a["alerts"]:
                self.assertEqual(p["status"], "NO_ACTIONABLE_ANOMALY")
                self.assertEqual(p["detected_alerts"], [])

    def test_anti_apophenia_drops_alerts_with_one_turn(self):
        a, _ = self.actionable()
        thin = copy.deepcopy(a)
        for al in thin["alerts"]:
            keep = [e for e in al["evidence"] if e.get("turn_index") is None]
            first = next(e for e in al["evidence"] if e.get("turn_index") is not None)
            al["evidence"] = keep + [first]
        self.assertEqual(advise(thin)["status"], "NO_ACTIONABLE_ANOMALY")

    def test_invented_number_is_rejected(self):
        a, p = self.actionable()
        bad = dict(p, root_cause_hypothesis=p["root_cause_hypothesis"] + " Users lost 4321.9 minutes.")
        with self.assertRaises(AdviceValidationError):
            validate_payload(bad, a)

    def test_invented_turn_citation_is_rejected(self):
        a, p = self.actionable()
        bad = copy.deepcopy(p)
        bad["evidence_citations"].append({"alert": p["detected_alerts"][0], "metric": "l_norm", "value": 0.1, "turn_index": 999})
        with self.assertRaises(AdviceValidationError):
            validate_payload(bad, a)

    def test_altered_citation_value_is_rejected(self):
        a, p = self.actionable()
        bad = copy.deepcopy(p)
        c = next(c for c in bad["evidence_citations"] if isinstance(c["value"], (int, float)) and not isinstance(c["value"], bool))
        c["value"] = c["value"] + 1
        with self.assertRaises(AdviceValidationError):
            validate_payload(bad, a)

    def test_unknown_alert_and_schema(self):
        a, p = self.actionable()
        with self.assertRaises(AdviceValidationError):
            validate_payload(dict(p, detected_alerts=p["detected_alerts"] + ["MADE_UP"]), a)
        with self.assertRaises(AdviceValidationError):
            validate_payload({k: v for k, v in p.items() if k != "confidence_level"}, a)
        with self.assertRaises(AdviceValidationError):
            validate_payload(dict(p, confidence_level="certain"), a)
        with self.assertRaises(AdviceValidationError):
            validate_payload(dict(p, extra="x"), a)
        with self.assertRaises(AdviceValidationError):
            validate_payload(dict(p, session_id="S9999"), a)

    def test_every_number_in_text_is_traceable(self):
        for a, p in zip(self.anomalies, self.payloads):
            allowed = allowed_numbers(a)
            import re
            for field in ("root_cause_hypothesis", "estimated_operational_impact"):
                for tok in re.findall(r"(?<![A-Za-z_])-?\d+(?:\.\d+)?%?", p[field]):
                    self.assertIn(tok, allowed)

    def test_llm_mode_needs_connector_and_passes_validator(self):
        a, p = self.actionable()
        with self.assertRaises(NotImplementedError):
            advise(a, mode="llm")
        self.assertEqual(advise(a, mode="llm", connector=lambda x: copy.deepcopy(p)), p)
        hallucinating = lambda x: dict(copy.deepcopy(p), estimated_operational_impact="Saves 37 hours a week.")
        with self.assertRaises(AdviceValidationError):
            advise(a, mode="llm", connector=hallucinating)

    def test_llm_payload_with_one_turn_alert_is_refused(self):
        """Audit F4: anti-apophenia is enforced by the validator, not only by the offline advisor."""
        a, p = self.actionable()
        alert = p["detected_alerts"][0]
        thin = copy.deepcopy(a)
        for al in thin["alerts"]:
            if al["alert"] == alert:
                first = next(e for e in al["evidence"] if e.get("turn_index") is not None)
                al["evidence"] = [e for e in al["evidence"] if e.get("turn_index") is None] + [first]
        self.assertEqual(advise(thin)["status"], "NO_ACTIONABLE_ANOMALY") if len(thin["alerts"]) == 1 else None
        forged = {"session_id": thin["session_id"], "status": "ACTIONABLE", "detected_alerts": [alert],
                  "evidence_citations": [{"alert": alert, "metric": first["metric"], "value": first["value"],
                                          "turn_index": first["turn_index"]}],
                  "root_cause_hypothesis": "x", "ui_ux_intervention": "x", "prompt_or_model_adjustment": "x",
                  "estimated_operational_impact": "x", "confidence_level": "low"}
        with self.assertRaises(AdviceValidationError):
            advise(thin, mode="llm", connector=lambda x: forged)

    def test_audit_f15_bypasses_are_refused(self):
        a, p = self.actionable()
        other = next((x for x in ALERTS if x not in p["detected_alerts"]), None)
        cases = [
            dict(p, root_cause_hypothesis=p["root_cause_hypothesis"] + " It cost forty-seven percent more."),
            dict(p, estimated_operational_impact="Costs 5e9 dollars."),
            dict(p, root_cause_hypothesis=p["root_cause_hypothesis"] + " See turn 999."),
            dict(p, evidence_citations=[]),
            dict(p, evidence_citations=p["evidence_citations"] + [{"alert": p["detected_alerts"][0], "metric": "x"}]),
            dict(p, evidence_citations=[dict(c, extra=1) for c in p["evidence_citations"]]),
            dict(p, evidence_citations=["not a dict"]),
            "not a payload",
        ]
        if other:
            cases.append(dict(p, ui_ux_intervention=p["ui_ux_intervention"] + f" Also {other}."))
        if p["confidence_level"] != "high":
            cases.append(dict(p, confidence_level="high"))
        for bad in cases:
            with self.assertRaises(AdviceValidationError, msg=str(bad)[:80]):
                validate_payload(bad, a)

    def test_offline_mode_uses_no_network(self):
        original = socket.socket
        socket.socket = lambda *a, **k: (_ for _ in ()).throw(AssertionError("network"))
        try:
            [advise(a) for a in self.anomalies]
        finally:
            socket.socket = original

    def test_advisor_never_sees_raw_logs(self):
        for a in self.anomalies:
            self.assertEqual(set(a) - {"session_id", "alerts", "operational", "tests"}, set())
            self.assertNotIn("output_text", json.dumps(a, default=str))

    def test_cli_advise(self):
        out = Path(self._tmp.name) / "det"
        with redirect_stdout(io.StringIO()):
            pipeline.main(["detect", "--data", str(self.dir), "--out", str(out)])
            self.assertEqual(pipeline.main(["advise", "--detections", str(out), "--out", str(out / "advice.jsonl")]), 0)
        lines = (out / "advice.jsonl").read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(lines), len(self.ds.sessions))
        from_file = [json.loads(x)["status"] for x in lines]
        self.assertEqual(from_file, [p["status"] for p in self.payloads])


class TestEvaluation(Base):
    def test_alert_rates_shape(self):
        r = alert_rates(self.res.alerts, self.labels)
        self.assertEqual(set(r.alert), set(ALERTS) | {"ANY_ALERT"})
        self.assertTrue(((r.ci_lo <= r.rate) & (r.rate <= r.ci_hi)).all())
        self.assertEqual(len(r), self.labels.archetype.nunique() * 5)

    def test_wilson(self):
        lo, hi = wilson(0, 20)
        self.assertEqual(lo, 0.0)
        self.assertAlmostEqual(hi, 0.1611, places=3)  # textbook value for 0/20
        lo, hi = wilson(10, 20)
        self.assertAlmostEqual(lo, 0.2993, places=3)
        self.assertAlmostEqual(hi, 0.7007, places=3)

    def test_ppv(self):
        self.assertAlmostEqual(ppv(0.4, 0.9, 0.07), 0.028 / (0.028 + 0.093))
        self.assertAlmostEqual(ppv(1.0, 1.0, 0.1), 1.0)

    def test_operating_point_matches_manual_count(self):
        op = operating_point(self.res.alerts, self.labels, "UNDER_RELIANCE_FRICTION")
        ids = set(self.res.alerts.loc[self.res.alerts.alert == "UNDER_RELIANCE_FRICTION", "session_id"])
        pos = self.labels[self.labels.archetype == "under_reliance"].session_id
        self.assertAlmostEqual(op["tpr"], np.mean([s in ids for s in pos]))

    def test_roc_and_auc(self):
        curves, aucs = roc_by_alert(self.res.tests, self.labels)
        self.assertEqual(set(aucs.alert), set(ALERTS))
        self.assertTrue(((aucs.auc >= 0) & (aucs.auc <= 1)).all())
        for alert, c in curves.groupby("alert"):
            self.assertTrue(c.tpr.is_monotonic_increasing)
            self.assertTrue(c.fpr.is_monotonic_increasing)
            self.assertEqual((c.fpr.iloc[0], c.tpr.iloc[0]), (0.0, 0.0))
            self.assertEqual((c.fpr.iloc[-1], c.tpr.iloc[-1]), (1.0, 1.0))

    def test_auc_equals_pairwise_probability(self):
        curves, aucs = roc_by_alert(self.res.tests, self.labels)
        t = self.res.tests[self.res.tests.test == "rewrite_excess"].merge(self.labels, on="session_id")
        s = -np.log10(t.p_adjusted.clip(lower=1e-300))
        pos, neg = s[t.archetype == "under_reliance"].to_numpy(), s[t.archetype == "calibrated"].to_numpy()
        neg = s[t.archetype != "under_reliance"].to_numpy()
        manual = np.mean([(p > n) + 0.5 * (p == n) for p in pos for n in neg])
        self.assertAlmostEqual(float(aucs.set_index("alert").auc["UNDER_RELIANCE_FRICTION"]), manual)

    def test_choose_rule(self):
        t = pd.DataFrame({"value": [1.0, 1.5, 2.0, 2.5], "tpr": [0.9, 0.7, 0.7, 0.5],
                          "fpr_calibrated": [0.2, 0.0, 0.0, 0.0], "misattribution": [0.1, 0.04, 0.02, 0.0]})
        self.assertEqual(choose(t), (2.0, True))  # 1.0 infeasible; tie at 0.7 goes to the larger value
        self.assertEqual(choose(t.assign(misattribution=0.5)), (2.5, False))  # nothing feasible

    def test_selection_runs_on_calibration_seeds(self):
        chosen, feasible, mean, per_seed = select_rubber_stamp_z(PARAMS, seeds=(101,), grid=(1.0, 2.5),
                                                                 n_sessions=40, workers=1)
        self.assertIn(chosen, (1.0, 2.5))
        self.assertEqual(set(per_seed.seed), {101})
        self.assertEqual(len(mean), 2)

    def test_strategies_and_verdicts(self):
        sa = strategy_a(self.res.alerts, self.labels)
        self.assertEqual(set(sa.alert), set(ALERTS))
        self.assertTrue(((sa.ppv_at_5pct <= sa.ppv_at_10pct + 1e-12) | sa.ppv_at_5pct.isna()).all())
        self.assertGreaterEqual(sa.attrs["alert_burden_per_100_no_affected"], 0)
        calib = list(self.labels.loc[self.labels.archetype == "calibrated", "session_id"])
        ceiling = detect(self.ds, PARAMS, reference_sessions=calib)
        sb = strategy_b(self.res.alerts, ceiling.alerts, self.res.tests, self.labels, boot=30)
        self.assertTrue(((sb.j_rule_lo <= sb.j_rule + 1e-12) & (sb.j_rule <= sb.j_rule_hi + 1e-12)).all())
        contour = pd.DataFrame({"effect_per_turn": [0.0, 0.1], "detection_rate": [0.0, 0.8]})
        v = verdicts(alert_rates(self.res.alerts, self.labels), sa, sb, contour)
        self.assertIn("fpr_any_calibrated", v)
        self.assertTrue(all("pass" in x for x in v.values()))

    def test_recovery_cell_zero_effect_is_false_alarm(self):
        row = _recovery_cell((15, 0.0, 6, 8, 1, PARAMS._registry, 4))
        self.assertEqual(row["effect_per_turn"], 0.0)
        self.assertTrue(0.0 <= row["detection_rate"] <= 1.0)

    def test_recovery_detects_strong_effect_in_long_sessions(self):
        g = recovery_grid(PARAMS, n_values=(30,), effects=(0.0, 0.10), n_target=12, n_background=16, workers=1)
        strong = g[g.effect_per_turn == 0.10].detection_rate.iloc[0]
        null = g[g.effect_per_turn == 0.0].detection_rate.iloc[0]
        self.assertGreater(strong, 0.6)
        self.assertLess(null, 0.2)

    def test_imitator_crossover(self):
        from src.evaluation import imitator_crossover
        rows = []
        for alert, target, decoy in (("OVERLOAD_FATIGUE", "overload", "learner"),):
            rows += [{"alert": alert, "archetype": target, "n": 40, "floor_rate": 0.8, "rule_rate": 0.5},
                     {"alert": alert, "archetype": decoy, "n": 20, "floor_rate": 0.9, "rule_rate": 0.1},
                     {"alert": alert, "archetype": "calibrated", "n": 60, "floor_rate": 0.0, "rule_rate": 0.0}]
        out = imitator_crossover(pd.DataFrame(rows)).iloc[0]
        # rule wins when 0.8 share-gain on the decoy exceeds the 0.3 sensitivity loss: share > 0.375
        self.assertAlmostEqual(out.crossover_share, 0.38, delta=0.006)

    def test_auc_has_interval(self):
        _, aucs = roc_by_alert(self.res.tests, self.labels, boot=50)
        self.assertTrue(((aucs.ci_lo <= aucs.auc + 1e-12) & (aucs.auc <= aucs.ci_hi + 1e-12)).all())

    def test_sensitivity_rows(self):
        s = sensitivity(self.dir, self.labels, PARAMS, keys=("detection.fdr_q",), workers=1)
        self.assertEqual(list(s.change), ["base", "-30%", "+30%"])
        base, strict, loose = s.fpr_any_calibrated
        self.assertLessEqual(strict, loose + 1e-12)  # a smaller q cannot raise false alarms

    def test_run_evaluation_quick(self):
        out = Path(self._tmp.name) / "eval"
        report = run_evaluation(out, n_sessions=40, quick=True, workers=1)
        for name in ("evaluation_report.json", "recovery_grid.csv", "recovery_contour.png", "roc_by_alert.png",
                     "baselines_youden_j.png", "auc.csv", "sensitivity.csv", "selection_mean.csv",
                     "selection_per_seed.csv", "operating_points.csv", "strategy_a_ppv.csv", "strategy_b_baselines.csv"):
            self.assertTrue((out / name).exists(), name)
        self.assertIn("Synthetic data only", report["note"])
        self.assertEqual(report["criteria_total"], len(report["criteria"]))


if __name__ == "__main__":
    unittest.main()
