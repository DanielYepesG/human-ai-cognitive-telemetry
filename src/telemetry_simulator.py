"""Synthetic Human-AI telemetry generator (brief Sections 4, 5 and 11).

Produces the five files of the data architecture. Effects are injected with known,
per-turn parameters so the pipeline can later be scored on recovering them:

* fatigue (overload archetype): after ``fatigue_onset_turn`` the true normalized
  verification latency is multiplied by ``exp(-fatigue_effect_size * (turn - onset))``.
  It depends only on the turn index, never on session length N.
* automation bias: on proposal and correction turns, latency is multiplied by
  ``1 - 0.8 * bias_effect_size`` and the catch probability by ``1 - bias_effect_size``.
* under-reliance: latency is multiplied by ``1 + 0.8 * bias_effect_size`` and correct
  outputs are heavily rewritten.

v1.2 adds user heterogeneity to every archetype (own reading rate, own baseline, AR(1)
noise, distraction pauses) and four decoy archetypes that imitate one alert each without
its substance: ``learner``, ``fast_expert``, ``style_editor`` and ``explorer``.

All randomness flows from one seed through ``numpy.random.SeedSequence``, so output files
are byte-identical for the same seed and arguments. No network access.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .cognitive_metrics import expected_verification_time
from .io_schema import (
    EVENT_COLUMNS, FILES, LABEL_COLUMNS, SEEDED_ERROR_COLUMNS, SESSION_COLUMNS,
    TURN_COLUMNS, Parameters,
)

VOCAB = (
    "the model data result value table report system user query method analysis "
    "revenue cost growth risk trend region segment customer product forecast metric "
    "quarter baseline target sample error rate share margin budget plan review source "
    "evidence claim summary policy process step output input field record score index "
    "weight average median total change increase decrease estimate range limit factor "
    "group cohort period month week daily annual market channel account team project "
    "task issue impact option decision criteria assumption scenario test check control "
    "signal noise pattern cause effect level stage phase scope owner status update"
).split()
REWRITE_VOCAB = tuple(f"{w}s" for w in VOCAB[:40]) + ("revised", "corrected", "clarified", "adjusted")
MICRO_EVENTS = ("scroll", "hover_citation", "copy", "undo", "regenerate")
ZONE_OF = {
    "prompt_submit": "prompt_box", "stream_end": "output", "scroll": "output",
    "hover_citation": "citation_panel", "copy": "toolbar", "edit": "output",
    "undo": "toolbar", "regenerate": "toolbar", "accept": "toolbar", "reject": "toolbar",
}


@dataclass
class SessionSpec:
    session_id: str
    archetype: str
    n_turns: int
    fatigue_onset_turn: int | None = None
    fatigue_effect_size: float = 0.0
    bias_effect_size: float = 0.0


@dataclass
class SimulatedData:
    events: list[dict] = field(default_factory=list)
    turns: list[dict] = field(default_factory=list)
    seeded_errors: list[dict] = field(default_factory=list)
    sessions: list[dict] = field(default_factory=list)
    labels: list[dict] = field(default_factory=list)

    def frames(self) -> dict[str, pd.DataFrame]:
        return {
            "events": pd.DataFrame(self.events, columns=EVENT_COLUMNS),
            "turns": pd.DataFrame(self.turns, columns=TURN_COLUMNS),
            "seeded_errors": pd.DataFrame(self.seeded_errors, columns=SEEDED_ERROR_COLUMNS),
            "sessions": pd.DataFrame(self.sessions, columns=SESSION_COLUMNS),
            "labels": pd.DataFrame(self.labels, columns=LABEL_COLUMNS),
        }


def fatigue_multiplier(turn_index: int, onset: int | None, effect: float) -> float:
    """True latency multiplier from fatigue; a function of the turn index only."""
    if onset is None or turn_index < onset:
        return 1.0
    return math.exp(-effect * (turn_index - onset))


def _choice(rng: np.random.Generator, mix: dict[str, float]) -> str:
    keys = list(mix)
    p = np.array([mix[k] for k in keys], dtype=float)
    return keys[int(rng.choice(len(keys), p=p / p.sum()))]


def _char_spans(words: list[str]) -> list[tuple[int, int]]:
    spans, pos = [], 0
    for w in words:
        spans.append((pos, pos + len(w)))
        pos += len(w) + 1
    return spans


def _rewrite(rng, words, ranges):
    """Replace word ranges [a, b) with new words; returns the final text."""
    out = list(words)
    for a, b in ranges:
        for i in range(a, b):
            out[i] = REWRITE_VOCAB[int(rng.integers(len(REWRITE_VOCAB)))]
    return " ".join(out)


def _merge(ranges):
    merged = []
    for a, b in sorted(ranges):
        if merged and a <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a, b))
    return merged


def simulate_session(spec: SessionSpec, rng: np.random.Generator, params: Parameters,
                     start_ms: int = 0) -> SimulatedData:
    """Generate one session's rows for all five files."""
    p = params
    out = SimulatedData()
    warmup = int(p["metrics.warmup_turns"])
    sigma = p["simulator.lnorm_noise_sigma"]
    tok = p["simulator.output_tokens_lognormal"]
    gap = p["simulator.think_gap_sec_lognormal"]
    err_prob = p["simulator.seeded_error_prob"]
    base_catch = p["simulator.base_catch_prob"]
    coupling = p["simulator.fatigue_catch_coupling"]
    thrash = p["simulator.thrash_prob"]
    micro_mix = p["simulator.micro_event_mix"]
    tokens_per_word = p["latency.tokens_per_word"]
    stream_rate = p["simulator.stream_tokens_per_sec"]

    # --- per-user traits (v1.2) ------------------------------------------------------
    rr = p["simulator.user_reading_rate_wpm"]
    user_wpm = rr["mean"] + rr["sd"] * rng.standard_normal()
    while not (rr["min"] <= user_wpm <= rr["max"]):
        user_wpm = rr["mean"] + rr["sd"] * rng.standard_normal()
    user_speed = p["simulator.truth_reading_rate_wps"] * 60.0 / user_wpm
    user_base = float(np.exp(rng.normal(0.0, p["simulator.user_baseline_log_sd"])))
    phi = p["simulator.ar1_phi"]
    dist = p["simulator.distraction"]
    dec = p["simulator.decoys"]
    learn_rate = float(rng.uniform(*dec["learner_rate"])) if spec.archetype == "learner" else 0.0
    expert_speed = float(rng.uniform(*dec["fast_expert_speed"])) if spec.archetype == "fast_expert" else 1.0
    style_share = float(rng.uniform(*dec["style_editor_turn_share"])) if spec.archetype == "style_editor" else 0.0
    explore_share = float(rng.uniform(*dec["explorer_turn_share"])) if spec.archetype == "explorer" else 0.0
    ar_state = rng.normal(0.0, sigma)

    clock = start_ms
    prev_thrash = False
    output_words_total = 0
    caught_total = missed_total = 0
    for ti in range(spec.n_turns):
        itype = _choice(rng, p["simulator.interaction_mix"])
        sflag = _choice(rng, p["simulator.structure_mix"])
        out_tokens = int(np.clip(round(rng.lognormal(tok["mu"], tok["sigma"])), tok["min"], tok["max"]))
        in_tokens = int(rng.integers(15, 160))
        n_words = max(8, int(round(out_tokens / tokens_per_word)))
        words = [VOCAB[int(i)] for i in rng.integers(len(VOCAB), size=n_words)]
        text = " ".join(words)
        spans = _char_spans(words)
        output_words_total += n_words

        # --- true latency multiplier --------------------------------------------------
        fmult = fatigue_multiplier(ti, spec.fatigue_onset_turn, spec.fatigue_effect_size)
        lmult = fmult
        if ti < warmup:
            lmult *= 1.0 + p["simulator.warmup_extra"]
        critical_turn = itype in ("proposal", "correction")
        if spec.archetype == "automation_bias" and critical_turn:
            lmult *= 1.0 - 0.8 * spec.bias_effect_size
        if spec.archetype == "under_reliance":
            lmult *= 1.0 + 0.8 * spec.bias_effect_size
        if spec.archetype == "learner" and ti >= warmup:
            lmult *= math.exp(-learn_rate * (ti - warmup))
        lmult *= expert_speed * user_speed * user_base
        if ti > 0:
            ar_state = phi * ar_state + math.sqrt(1.0 - phi * phi) * rng.normal(0.0, sigma)
        noise = math.exp(ar_state)
        if rng.random() < dist["prob"]:
            noise *= float(rng.uniform(dist["low"], dist["high"]))
        t_exp = expected_verification_time(out_tokens, itype, sflag, p,
                                           reading_rate_key="simulator.truth_reading_rate_wps")
        t_verify_ms = max(300, int(round(t_exp * lmult * noise * 1000)))

        # --- seeded error -------------------------------------------------------------
        error = None
        if rng.random() < err_prob[itype]:
            length = int(rng.integers(2, min(6, n_words) + 1))
            w0 = int(rng.integers(0, n_words - length + 1))
            error = {
                "error_id": f"{spec.session_id}-E{ti:03d}",
                "w0": w0, "w1": w0 + length,
                "severity": _choice(rng, p["simulator.severity_mix"]),
            }
            out.seeded_errors.append({
                "session_id": spec.session_id, "turn_index": ti, "error_id": error["error_id"],
                "span_start_char": spans[w0][0], "span_end_char": spans[w0 + length - 1][1],
                "severity": error["severity"],
            })

        p_catch = base_catch * (fmult ** coupling)
        if spec.archetype == "fast_expert":
            p_catch = dec["fast_expert_catch"]
        if spec.archetype == "automation_bias" and critical_turn:
            p_catch *= 1.0 - spec.bias_effect_size
        caught = error is not None and rng.random() < p_catch
        if error is not None:
            caught_total += caught
            missed_total += not caught

        # --- thrashing (overload only) -----------------------------------------------
        is_thrash = False
        if spec.archetype == "overload" and ti >= warmup:
            p_start = thrash["start_max"] * (1.0 - fmult)
            is_thrash = rng.random() < (thrash["stay"] if prev_thrash else p_start)
        prev_thrash = is_thrash

        # --- edits and terminal decision -------------------------------------------
        edit_ranges: list[tuple[int, int]] = []
        reject = False
        if caught:
            if rng.random() < p["simulator.catch_by_reject"]:
                reject = True
            else:
                edit_ranges.append((error["w0"], error["w1"]))
        if spec.archetype == "under_reliance" and not reject:
            share = 0.25 + 0.5 * spec.bias_effect_size
            n_chunks = int(rng.integers(2, 5))
            per = max(1, int(n_words * share / n_chunks))
            for _ in range(n_chunks):
                a = int(rng.integers(0, max(1, n_words - per)))
                edit_ranges.append((a, min(n_words, a + per)))
        elif spec.archetype == "style_editor" and not reject and rng.random() < style_share:
            share = float(rng.uniform(*dec["style_editor_edit_ratio"]))
            n_chunks = int(rng.integers(1, 4))
            per = max(1, int(n_words * share / n_chunks))
            for _ in range(n_chunks):
                a = int(rng.integers(0, max(1, n_words - per)))
                edit_ranges.append((a, min(n_words, a + per)))
        elif not reject and rng.random() < 0.2:
            a = int(rng.integers(0, n_words - 1))
            edit_ranges.append((a, min(n_words, a + int(rng.integers(1, 4)))))
        if is_thrash:
            reject = True
            edit_ranges = []
        edit_ranges = _merge(edit_ranges)
        final_text = text if reject else _rewrite(rng, words, edit_ranges)

        # --- micro events ----------------------------------------------------------
        mix = dict(micro_mix)
        if sflag != "citations":
            mix.pop("hover_citation")
        if spec.archetype == "overload":
            m = 1.0 - fmult
            mix = {k: (1 - m) * v / sum(mix.values()) + m / len(mix) for k, v in mix.items()}
        n_micro = int(rng.poisson(2.0 + t_verify_ms / 6000.0))
        if spec.archetype == "overload":
            n_micro += int(rng.poisson(4.0 * (1.0 - fmult)))
        micro = [_choice(rng, mix) for _ in range(n_micro)]
        if is_thrash and "regenerate" not in micro:
            micro.append("regenerate")
        if spec.archetype == "explorer" and rng.random() < explore_share:
            micro += ["regenerate"] * int(rng.integers(1, 4))
            if not caught and rng.random() < dec["explorer_reject_prob"]:
                reject = True
                edit_ranges = []
                final_text = text
        micro_items = [(m, None, None) for m in micro]
        micro_items += [("edit", spans[a][0], spans[b - 1][1]) for a, b in edit_ranges]
        order = rng.permutation(len(micro_items)) if micro_items else []
        micro_items = [micro_items[int(i)] for i in order]

        prompt_ts = clock
        stream_ts = prompt_ts + int(round(out_tokens / stream_rate * 1000))
        end_ts = stream_ts + t_verify_ms
        inner = np.sort(rng.integers(stream_ts, end_ts + 1, size=len(micro_items))) if micro_items else []

        def ev(ts, etype, a=None, b=None):
            out.events.append({
                "session_id": spec.session_id, "turn_index": ti, "timestamp_ms": int(ts),
                "event_type": etype, "ui_zone": ZONE_OF[etype],
                "edit_start_char": a, "edit_end_char": b,
            })

        ev(prompt_ts, "prompt_submit")
        ev(stream_ts, "stream_end")
        for ts, (etype, a, b) in zip(inner, micro_items):
            ev(ts, etype, a, b)
        ev(end_ts, "reject" if reject else "accept")

        out.turns.append({
            "session_id": spec.session_id, "turn_index": ti, "interaction_type": itype,
            "input_tokens": in_tokens, "output_tokens": out_tokens, "structure_flag": sflag,
            "t_verify_sec": t_verify_ms / 1000.0, "output_text": text, "final_text": final_text,
        })
        clock = end_ts + int(round(rng.lognormal(gap["mu"], gap["sigma"]) * 1000))

    # --- session-level outcomes and psychometrics -------------------------------------
    load = 0.0
    if spec.archetype == "overload":
        load = 1.0 - fatigue_multiplier(spec.n_turns - 1, spec.fatigue_onset_turn, spec.fatigue_effect_size)
    trust_shift = {"automation_bias": 1.3, "under_reliance": -1.8}.get(spec.archetype, 0.0) * max(spec.bias_effect_size, 0.0)
    p_complete = 0.92 - 0.35 * load
    out.sessions.append({
        "session_id": spec.session_id,
        "user_pseudonym": f"P{int(rng.integers(16**8)):08x}",
        "total_turns": spec.n_turns,
        "task_completed_flag": bool(rng.random() < p_complete),
        "reference_time_sec": round(output_words_total * p["simulator.reference_sec_per_output_word"], 3),
        "nasa_tlx_mental": int(np.clip(round(rng.normal(45 + 35 * load, 10)), 0, 100)),
        "nasa_tlx_frustration": int(np.clip(round(rng.normal(30 + 40 * load + (15 if spec.archetype == "under_reliance" else 0), 10)), 0, 100)),
        "trust_score": round(float(np.clip(rng.normal(4.8 + trust_shift, 0.6), 1.0, 7.0)), 2),
    })
    out.labels.append({
        "session_id": spec.session_id, "archetype": spec.archetype,
        "fatigue_onset_turn": spec.fatigue_onset_turn,
        "fatigue_effect_size": round(spec.fatigue_effect_size, 6),
        "bias_effect_size": round(spec.bias_effect_size, 6),
    })
    return out


DEFAULT_MIX = {
    "calibrated": 0.25, "overload": 0.15, "automation_bias": 0.15, "under_reliance": 0.15,
    "learner": 0.075, "fast_expert": 0.075, "style_editor": 0.075, "explorer": 0.075,
}


def draw_specs(n_sessions: int, rng: np.random.Generator, params: Parameters,
               mix: dict[str, float] | None = None, turns_range: tuple[int, int] = (15, 30)) -> list[SessionSpec]:
    """Draw archetypes, lengths and effect sizes for a cohort."""
    mix = mix or DEFAULT_MIX
    fr = params["simulator.fatigue_effect_range"]
    br = params["simulator.bias_effect_range"]
    warmup = int(params["metrics.warmup_turns"])
    specs = []
    for i in range(n_sessions):
        arch = _choice(rng, mix)
        n = int(rng.integers(turns_range[0], turns_range[1] + 1))
        spec = SessionSpec(session_id=f"S{i:04d}", archetype=arch, n_turns=n)
        if arch == "overload":
            spec.fatigue_onset_turn = int(rng.integers(warmup + 2, max(warmup + 3, n // 2) + 1))
            spec.fatigue_effect_size = float(rng.uniform(fr["low"], fr["high"]))
        if arch in ("automation_bias", "under_reliance"):
            spec.bias_effect_size = float(rng.uniform(br["low"], br["high"]))
        specs.append(spec)
    return specs


def simulate_specs(specs: list[SessionSpec], seed: int, params: Parameters) -> SimulatedData:
    """Simulate given specs; each session gets its own child seed (order-independent)."""
    children = np.random.SeedSequence(seed).spawn(len(specs))
    data = SimulatedData()
    clock = 1_767_225_600_000  # 2026-01-01T00:00:00Z, a fixed synthetic epoch
    for spec, child in zip(specs, children):
        s = simulate_session(spec, np.random.default_rng(child), params, start_ms=clock)
        for name in ("events", "turns", "seeded_errors", "sessions", "labels"):
            getattr(data, name).extend(getattr(s, name))
        clock += 86_400_000
    return data


def simulate_cohort(n_sessions: int = 40, seed: int = 7, params: Parameters | None = None,
                    mix: dict[str, float] | None = None,
                    turns_range: tuple[int, int] = (15, 30)) -> SimulatedData:
    params = params or Parameters.load()
    spec_rng = np.random.default_rng(np.random.SeedSequence([seed, 1]))
    specs = draw_specs(n_sessions, spec_rng, params, mix, turns_range)
    return simulate_specs(specs, seed, params)


def write_dataset(data: SimulatedData, directory: str | Path) -> dict[str, Path]:
    """Write the five files deterministically (stable ordering and float formatting)."""
    d = Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    frames = data.frames()
    paths = {}
    with open(d / FILES["events"], "w", encoding="utf-8", newline="\n") as fh:
        for row in data.events:
            fh.write(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n")
    paths["events"] = d / FILES["events"]
    for name in ("turns", "seeded_errors", "sessions", "labels"):
        path = d / FILES[name]
        frames[name].to_csv(path, index=False, float_format="%.6f", lineterminator="\n")
        paths[name] = path
    return paths
