"""Milestone 1: simulator, schema, parameter registry and the label barrier."""
from __future__ import annotations

import difflib
import hashlib
import io
import json
import re
import socket
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pandas as pd

from src import pipeline
from src.cognitive_metrics import expected_verification_time
from src.io_schema import (
    FILES, LABEL_COLUMNS, LABEL_ONLY_COLUMNS, Dataset, DatasetValidationError,
    LabelLeakageError, Parameters, assert_label_free, label_free, load_dataset,
    load_labels, validate_dataset,
)
from src.telemetry_simulator import (
    SessionSpec, fatigue_multiplier, simulate_cohort, simulate_session, simulate_specs,
    write_dataset,
)

ROOT = Path(__file__).resolve().parent.parent
PARAMS = Parameters.load()


def _hashes(directory: Path) -> dict[str, str]:
    return {n: hashlib.sha256((directory / f).read_bytes()).hexdigest() for n, f in FILES.items()}


def _edit_ratio(a: str, b: str) -> float:
    return 1.0 - difflib.SequenceMatcher(None, a.split(), b.split()).ratio()


class Fixture(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.dir = Path(cls._tmp.name) / "demo"
        write_dataset(simulate_cohort(40, seed=7, params=PARAMS), cls.dir)
        cls.ds = load_dataset(cls.dir)
        cls.labels = load_labels(cls.dir, purpose="evaluation")

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()


class TestDeterminism(Fixture):
    def test_same_seed_is_byte_identical(self):
        other = Path(self._tmp.name) / "again"
        write_dataset(simulate_cohort(40, seed=7, params=PARAMS), other)
        self.assertEqual(_hashes(self.dir), _hashes(other))

    def test_different_seed_differs(self):
        other = Path(self._tmp.name) / "seed8"
        write_dataset(simulate_cohort(40, seed=8, params=PARAMS), other)
        self.assertNotEqual(_hashes(self.dir)["events"], _hashes(other)["events"])

    def test_session_does_not_depend_on_cohort_size(self):
        """Child seeds are spawned per session, so session k is the same in a bigger cohort."""
        spec = [SessionSpec("S0000", "calibrated", 20), SessionSpec("S0001", "overload", 20, 6, 0.05)]
        small = simulate_specs(spec, seed=3, params=PARAMS)
        big = simulate_specs(spec + [SessionSpec("S0002", "calibrated", 20)], seed=3, params=PARAMS)
        self.assertEqual(small.turns, [t for t in big.turns if t["session_id"] != "S0002"])

    def test_no_network_needed(self):
        original = socket.socket

        def blocked(*args, **kwargs):
            raise AssertionError("network access attempted")

        socket.socket = blocked
        try:
            simulate_cohort(5, seed=1, params=PARAMS)
        finally:
            socket.socket = original


class TestSchema(Fixture):
    def test_generated_dataset_validates(self):
        self.assertEqual(validate_dataset(self.ds, self.labels), [])

    def test_labels_not_in_observable_files(self):
        for frame in self.ds.frames():
            self.assertFalse(LABEL_ONLY_COLUMNS & set(frame.columns))

    def test_labels_file_columns(self):
        self.assertEqual(list(self.labels.columns), LABEL_COLUMNS)

    def test_t_verify_matches_events(self):
        e = self.ds.events
        stream = e[e.event_type == "stream_end"].set_index(["session_id", "turn_index"]).timestamp_ms
        end = e[e.event_type.isin(["accept", "reject"])].set_index(["session_id", "turn_index"]).timestamp_ms
        tv = self.ds.turns.set_index(["session_id", "turn_index"]).t_verify_sec
        np.testing.assert_allclose(((end - stream) / 1000.0).loc[tv.index], tv, atol=1e-3)

    def test_corrupted_span_is_caught(self):
        se = self.ds.seeded_errors.copy()
        se.loc[se.index[0], "span_end_char"] = 10**7
        bad = Dataset(self.ds.events, self.ds.turns, se, self.ds.sessions)
        with self.assertRaises(DatasetValidationError):
            validate_dataset(bad)

    def test_missing_terminal_event_is_caught(self):
        e = self.ds.events
        drop = e[e.event_type.isin(["accept", "reject"])].index[0]
        bad = Dataset(e.drop(index=drop), self.ds.turns, self.ds.seeded_errors, self.ds.sessions)
        self.assertTrue(validate_dataset(bad, strict=False))

    def test_inconsistent_t_verify_is_caught(self):
        t = self.ds.turns.copy()
        t.loc[t.index[0], "t_verify_sec"] += 5.0
        bad = Dataset(self.ds.events, t, self.ds.seeded_errors, self.ds.sessions)
        issues = validate_dataset(bad, strict=False)
        self.assertTrue(any("t_verify_sec" in i for i in issues), issues)

    def test_edit_range_on_non_edit_event_is_caught(self):
        e = self.ds.events.copy()
        i = e[e.event_type == "scroll"].index[0]
        e.loc[i, ["edit_start_char", "edit_end_char"]] = [0, 3]
        bad = Dataset(e, self.ds.turns, self.ds.seeded_errors, self.ds.sessions)
        self.assertTrue(any("non-edit" in x for x in validate_dataset(bad, strict=False)))

    def test_wrong_turn_count_is_caught(self):
        s = self.ds.sessions.copy()
        s.loc[s.index[0], "total_turns"] += 1
        bad = Dataset(self.ds.events, self.ds.turns, self.ds.seeded_errors, s)
        self.assertTrue(validate_dataset(bad, strict=False))

    def test_cli_simulate_and_validate(self):
        out = Path(self._tmp.name) / "cli"
        with redirect_stdout(io.StringIO()):
            self.assertEqual(pipeline.main(["simulate", "--out", str(out), "--sessions", "6", "--seed", "2"]), 0)
            self.assertEqual(pipeline.main(["validate", "--data", str(out)]), 0)


class TestLabelBarrier(Fixture):
    def test_load_labels_requires_evaluation_purpose(self):
        with self.assertRaises(LabelLeakageError):
            load_labels(self.dir, purpose="metrics")

    def test_guard_rejects_label_columns(self):
        leaked = self.ds.turns.merge(self.labels, on="session_id")
        with self.assertRaises(LabelLeakageError):
            assert_label_free(leaked)

    def test_decorator_blocks_leaks(self):
        @label_free
        def metric(turns: pd.DataFrame) -> int:
            return len(turns)

        self.assertEqual(metric(self.ds.turns), len(self.ds.turns))
        with self.assertRaises(LabelLeakageError):
            metric(self.ds.turns.merge(self.labels, on="session_id"))
        with self.assertRaises(LabelLeakageError):
            metric(turns=self.ds.turns.merge(self.labels, on="session_id"))

    def test_loader_refuses_contaminated_files(self):
        bad = Path(self._tmp.name) / "contaminated"
        bad.mkdir()
        for name in ("events", "seeded_errors", "sessions"):
            (bad / FILES[name]).write_bytes((self.dir / FILES[name]).read_bytes())
        self.ds.turns.merge(self.labels[["session_id", "archetype"]], on="session_id").to_csv(bad / FILES["turns"], index=False)
        with self.assertRaises(LabelLeakageError):
            load_dataset(bad)

    def test_guard_catches_renamed_and_nested_labels(self):
        """Audit F13: case and punctuation variants, Series, nested containers and index names."""
        variants = [
            self.ds.turns.assign(Archetype=1),
            self.ds.turns.assign(**{"fatigue onset turn": 1}),
            pd.Series([1], name="ARCHETYPE"),
            {"inputs": [self.ds.turns.merge(self.labels, on="session_id")]},
            pd.DataFrame({"x": [1]}, index=pd.Index([0], name="bias_effect_size")),
        ]
        for v in variants:
            with self.assertRaises(LabelLeakageError):
                assert_label_free(v)
        renamed = self.ds.turns.merge(self.labels.rename(columns={"archetype": "group"}), on="session_id")
        with self.assertRaises(LabelLeakageError):  # allow-list catches a renamed label inside a Dataset
            assert_label_free(Dataset(self.ds.events, renamed, self.ds.seeded_errors, self.ds.sessions))

    def test_detection_never_sees_simulator_truth(self):
        """Audit F14: detect works on, and only on, the analysis view of the registry."""
        from src.anomaly_detector import detect
        a = detect(self.ds, PARAMS).alerts
        b = detect(self.ds, PARAMS.analysis_view()).alerts
        self.assertEqual(a.drop(columns=["evidence"]).to_dict("records"), b.drop(columns=["evidence"]).to_dict("records"))

    def test_only_evaluation_reads_labels(self):
        """Static check: no analysis module mentions labels.csv or load_labels."""
        allowed = {"io_schema.py", "evaluation.py", "telemetry_simulator.py", "pipeline.py"}
        for path in (ROOT / "src").glob("*.py"):
            if path.name in allowed:
                continue
            text = path.read_text(encoding="utf-8")
            self.assertNotRegex(text, r"load_labels|labels\.csv|\"labels\"", path.name)

    def test_analysis_view_hides_simulator_truth(self):
        view = PARAMS.analysis_view()
        self.assertFalse(any(k.startswith("simulator.") for k in view.keys()))


class TestHeterogeneityAndDecoys(unittest.TestCase):
    """v1.2: the simulator contains the confounds the decoys are meant to supply."""

    @staticmethod
    def sessions(arch, n=40, turns=25, seed=5):
        return simulate_specs([SessionSpec(f"S{i:03d}", arch, turns) for i in range(n)], seed=seed, params=PARAMS)

    @staticmethod
    def lnorm(data):
        t = pd.DataFrame(data.turns)
        t["L"] = [r.t_verify_sec / expected_verification_time(r.output_tokens, r.interaction_type, r.structure_flag, PARAMS)
                  for r in t.itertuples()]
        return t

    def test_users_differ(self):
        t = self.lnorm(self.sessions("calibrated"))
        per_user = t[t.turn_index >= 2].groupby("session_id").L.median()
        self.assertGreater(per_user.std(), 0.08)  # own reading rate and baseline

    def test_distraction_pauses_make_heavy_tail(self):
        t = self.lnorm(self.sessions("calibrated", n=80))
        self.assertGreater(t.L.quantile(0.99) / t.L.median(), 2.0)

    def test_learner_gets_faster_but_keeps_catching(self):
        t = self.lnorm(self.sessions("learner"))
        early, late = t[(t.turn_index >= 2) & (t.turn_index < 8)].L.median(), t[t.turn_index >= 18].L.median()
        self.assertLess(late, 0.75 * early)

    def test_fast_expert_is_fast_and_catches(self):
        data = self.sessions("fast_expert")
        t = self.lnorm(data)
        self.assertLess(t[t.turn_index >= 2].L.median(), 0.7)
        ev = pd.DataFrame(data.events)
        caught = 0
        for err in data.seeded_errors:
            e = ev[(ev.session_id == err["session_id"]) & (ev.turn_index == err["turn_index"])]
            caught += bool((e.event_type == "reject").any() or ((e.event_type == "edit") & (e.edit_start_char < err["span_end_char"]) & (e.edit_end_char > err["span_start_char"])).any())
        self.assertGreater(caught / len(data.seeded_errors), 0.85)

    def test_style_editor_edits_moderately(self):
        t = pd.DataFrame(self.sessions("style_editor").turns)
        er = np.array([_edit_ratio(a, b) for a, b in zip(t.output_text, t.final_text)])
        edited = er[er > 0.1]
        self.assertGreater(len(edited) / len(er), 0.3)
        self.assertLess(np.median(edited), 0.45)

    def test_explorer_regenerates_and_accepts(self):
        ev = pd.DataFrame(self.sessions("explorer").events)
        per_turn = ev.groupby(["session_id", "turn_index"]).event_type.apply(list)
        regen = per_turn[per_turn.apply(lambda x: x.count("regenerate") >= 2)]
        self.assertGreater(len(regen), 0)
        self.assertGreater(np.mean([x[-1] == "accept" for x in regen]), 0.7)


class TestParameterRegistry(unittest.TestCase):
    def test_every_entry_has_provenance(self):
        for key in PARAMS.keys():
            entry = PARAMS.entry(key)
            for field in ("value", "unit", "source", "date", "note"):
                self.assertIn(field, entry, key)
            src = entry["source"]
            self.assertTrue(src == "assumption" or re.search(r"doi:10\.\d{4,}/", src)
                            or src.startswith("calibrated on synthetic data"), f"{key}: {src}")

    def test_reading_rate_is_cited(self):
        self.assertIn("10.1016/j.jml.2019.104047", PARAMS.entry("latency.reading_rate_wps")["source"])
        self.assertAlmostEqual(PARAMS["latency.reading_rate_wps"], 238 / 60, places=2)

    def test_override_does_not_mutate_original(self):
        changed = PARAMS.with_override("latency.reading_rate_wps", 5.0)
        self.assertEqual(changed["latency.reading_rate_wps"], 5.0)
        self.assertAlmostEqual(PARAMS["latency.reading_rate_wps"], 3.97)

    def test_expected_time_formula(self):
        p = PARAMS
        got = expected_verification_time(266, "proposal", "code", p)
        want = 1.5 + (266 / 1.33) / 3.97 * 1.8 * 1.4 * 1.0
        self.assertAlmostEqual(got, want, places=9)


class TestInjectedEffects(Fixture):
    """The simulator must actually contain the effects that later milestones try to recover."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        t = cls.ds.turns.merge(cls.labels, on="session_id")
        t["L"] = [
            r.t_verify_sec / expected_verification_time(r.output_tokens, r.interaction_type, r.structure_flag, PARAMS)
            for r in t.itertuples()
        ]
        t["edit_ratio"] = [_edit_ratio(a, b) for a, b in zip(t.output_text, t.final_text)]
        cls.t = t

    def test_fatigue_multiplier_depends_only_on_turn(self):
        self.assertEqual(fatigue_multiplier(3, 5, 0.05), 1.0)
        self.assertEqual(fatigue_multiplier(5, 5, 0.05), 1.0)
        self.assertAlmostEqual(fatigue_multiplier(15, 5, 0.05), np.exp(-0.5))
        self.assertEqual(fatigue_multiplier(15, None, 0.05), 1.0)

    def test_fatigue_is_independent_of_session_length(self):
        """Same onset and effect, N=20 vs N=50: the turn-15 latency distribution matches."""
        def lat_at(n, turn=15, reps=300):
            vals = []
            for r in range(reps):
                rng = np.random.default_rng(r)
                s = simulate_session(SessionSpec("X", "overload", n, 5, 0.06), rng, PARAMS)
                row = s.turns[turn]
                vals.append(row["t_verify_sec"] / expected_verification_time(
                    row["output_tokens"], row["interaction_type"], row["structure_flag"], PARAMS))
            return np.median(vals)

        self.assertAlmostEqual(lat_at(20), lat_at(50), delta=0.05)

    def test_overload_latency_drops_after_onset(self):
        o = self.t[(self.t.archetype == "overload") & (self.t.turn_index >= 2)]
        before = o[o.turn_index < o.fatigue_onset_turn].L.median()
        late = o[o.turn_index >= o.fatigue_onset_turn + 8].L.median()
        self.assertLess(late, 0.75 * before)

    def test_automation_bias_misses_more_errors(self):
        rates = {}
        for arch in ("calibrated", "automation_bias"):
            data = simulate_specs([SessionSpec(f"S{i:03d}", arch, 30, None, 0.0, 0.7 if arch != "calibrated" else 0.0)
                                   for i in range(60)], seed=11, params=PARAMS)
            caught = []
            for err in data.seeded_errors:
                turn = data.turns[[t["session_id"] for t in data.turns].index(err["session_id"]) + err["turn_index"]]
                if turn["interaction_type"] not in ("proposal", "correction"):
                    continue
                evs = [e for e in data.events if e["session_id"] == err["session_id"] and e["turn_index"] == err["turn_index"]]
                hit = any(e["event_type"] == "reject" for e in evs) or any(
                    e["event_type"] == "edit" and e["edit_start_char"] < err["span_end_char"] and e["edit_end_char"] > err["span_start_char"]
                    for e in evs)
                caught.append(hit)
            rates[arch] = float(np.mean(caught))
        self.assertGreater(rates["calibrated"], 0.8)
        self.assertLess(rates["automation_bias"], 0.5)

    def test_under_reliance_rewrites_more(self):
        med = self.t.groupby("archetype").edit_ratio.median()
        self.assertGreater(med["under_reliance"], 0.25)
        self.assertLess(med["calibrated"], 0.05)

    def test_warmup_turns_are_slower(self):
        c = self.t[self.t.archetype == "calibrated"]
        self.assertGreater(c[c.turn_index < 2].L.median(), 1.1 * c[c.turn_index >= 2].L.median())

    def test_seeded_error_spans_are_word_aligned(self):
        texts = self.ds.turns.set_index(["session_id", "turn_index"]).output_text
        for r in self.ds.seeded_errors.itertuples():
            text = texts.loc[(r.session_id, r.turn_index)]
            self.assertTrue(r.span_start_char == 0 or text[r.span_start_char - 1] == " ")
            self.assertTrue(r.span_end_char == len(text) or text[r.span_end_char] == " ")

    def test_edits_change_text_inside_their_range(self):
        e = self.ds.events[self.ds.events.event_type == "edit"]
        turns = self.ds.turns.set_index(["session_id", "turn_index"])
        for r in e.head(200).itertuples():
            row = turns.loc[(r.session_id, r.turn_index)]
            self.assertNotEqual(row.output_text, row.final_text)


if __name__ == "__main__":
    unittest.main()
