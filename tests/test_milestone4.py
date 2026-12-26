"""Milestone 4: the shipped notebook ran cleanly, and the README agrees with the shipped evaluation."""
from __future__ import annotations

import json
import re
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
NOTEBOOK = ROOT / "notebooks" / "Cognitive_UX_Telemetry_Demo.ipynb"
REPORT = ROOT / "docs" / "evaluation" / "v14_evaluation_report.json"
README = ROOT / "README.md"


class TestNotebook(unittest.TestCase):
    def test_every_code_cell_ran_without_errors(self):
        nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
        code = [c for c in nb["cells"] if c["cell_type"] == "code"]
        self.assertGreater(len(code), 5)
        counts = [c.get("execution_count") for c in code]
        self.assertTrue(all(isinstance(n, int) for n in counts), "notebook was not executed end to end")
        self.assertEqual(counts, sorted(counts))
        errors = [o for c in code for o in c.get("outputs", []) if o.get("output_type") == "error"]
        self.assertEqual(errors, [])

    def test_notebook_shows_the_honest_scope(self):
        text = NOTEBOOK.read_text(encoding="utf-8")
        self.assertIn("Everything here is synthetic", text)


class TestReadmeMatchesReport(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = json.loads(REPORT.read_text(encoding="utf-8"))
        cls.readme = README.read_text(encoding="utf-8")

    def test_criteria_count(self):
        r = self.report
        self.assertIn(f"{r['passed']} of {r['total']} pre-registered criteria passed on point estimates, "
                      f"{r['robust_passed']} robustly", self.readme)

    def test_selected_values(self):
        cal = self.report["calibration"]
        self.assertIn(f"`rubber_stamp_z` = {cal['rubber_stamp_z']}", self.readme)
        reg = json.loads((ROOT / "config" / "parameters.json").read_text(encoding="utf-8"))
        self.assertEqual(reg["detection"]["rubber_stamp_z"]["value"], cal["rubber_stamp_z"])
        self.assertEqual(reg["metrics"]["slope_method"]["value"], cal["slope_method"])

    def test_delivered_rates_in_readme(self):
        d = pd.read_csv(ROOT / "docs" / "evaluation" / "v14_holdout_delivered_alert_rates.csv").set_index(["archetype", "alert"])
        for arch, alert in (("overload", "OVERLOAD_FATIGUE"), ("automation_bias", "AUTOMATION_BIAS_RISK"),
                            ("under_reliance", "UNDER_RELIANCE_FRICTION"), ("overload", "PROMPT_THRASHING_LOOP"),
                            ("style_editor", "UNDER_RELIANCE_FRICTION")):
            pct = f"{round(100 * d.loc[(arch, alert), 'rate'])}%"
            self.assertRegex(self.readme, re.escape(pct), f"{arch}/{alert}")

    def test_preregistration_is_shipped_and_unchanged(self):
        import hashlib
        digest = hashlib.sha256((ROOT / "PREREGISTRATION_v1.4.md").read_bytes()).hexdigest()
        self.assertEqual(digest, "8ea75e202a55008cf04616ad915db3d70c6cadaeb18b4636d67da4dd29d38f33")
        self.assertEqual(self.report["preregistration_commit"], "9b92a1c3a8792876c80b732b9ee996eb1e5b9543")

    def test_figures_exist(self):
        for name in ("roc_by_alert.png", "baselines_youden_j.png", "recovery_contour.png"):
            self.assertTrue((ROOT / "docs" / "figures" / name).exists(), name)
            self.assertIn(f"docs/figures/{name}", self.readme)


if __name__ == "__main__":
    unittest.main()
