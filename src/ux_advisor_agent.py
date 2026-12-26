"""Offline advisor with guardrails (brief Section 8).

The advisor never sees raw logs. It receives one pre-computed *anomaly dictionary* per
session (alerts, their evidence, test results and operational metrics) and returns an
``AdvicePayload``. Three guardrails apply to every payload, including any produced by an
optional Phase 2 LLM connector:

1. **Evidence locking.** Every number in the text must come from the anomaly dictionary,
   rendered by one of the allowed formats; numbers written as words or in scientific notation
   are refused; every turn mentioned in the text and every citation must exist in the evidence;
   only alerts the detector raised may be named, in the list or in the prose.
2. **Anti-apophenia.** Every reported alert needs at least two distinct cited turns. The offline
   advisor drops weaker alerts (and returns ``NO_ACTIONABLE_ANOMALY`` if none is left); the
   validator refuses any payload, offline or from an LLM connector, that reports one.
3. **Schema validation.** Required keys, types and enumerations; citations must have exactly the
   citation fields; confidence may not exceed what the alerts' adjusted p-values support.

Known limits: the lock checks that numbers and turns *come from* the input, not that the prose uses
them with the right meaning (a small integer that appears anywhere in the input passes), and it
cannot judge prose such as "this alert should be dismissed". The patterns are a guard, not a parser.
"""
from __future__ import annotations

import math
import re
from typing import Any, Callable, Protocol

import pandas as pd

from .io_schema import label_free

ADVICE_KEYS = {
    "session_id": str, "status": str, "detected_alerts": list, "evidence_citations": list,
    "root_cause_hypothesis": str, "ui_ux_intervention": str, "prompt_or_model_adjustment": str,
    "estimated_operational_impact": str, "confidence_level": str,
}
STATUSES = ("ACTIONABLE", "NO_ACTIONABLE_ANOMALY")
CONFIDENCE = ("low", "medium", "high")
MIN_COHERENT_TURNS = 2
NUMBER = re.compile(r"(?<![A-Za-z_])-?\d+(?:\.\d+)?%?")
SCI_NOTATION = re.compile(r"\d(?:\.\d+)?[eE][+-]?\d")
NUMBER_WORDS = re.compile(r"\b(zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|"
                          r"fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|"
                          r"sixty|seventy|eighty|ninety|hundred|thousand|million|billion|dozen|half|percent|"
                          r"twice|thrice|once|third|thirds|quarter|quarters|fifth|tenth|double|triple|single)\b",
                          re.IGNORECASE)
FRACTION_CHARS = re.compile("[\u00bc-\u00be\u2150-\u215e\u2189]")
UNIT_SUFFIX = re.compile(r"\d(?:[kKmMbB]|bn|mn)\b")
# Any integer within a phrase that starts with "turn"/"turns" and continues with numbers joined by
# commas, "and", "to", "through", "-", "#" or "no." (second audit, G8).
TURN_MENTION = re.compile(
    r"\bturns?(?:\(s\))?\s*[:#]?\s*(?:no\.?\s*|number\s*)?"
    r"(\d+(?:\s*(?:,|and|&|to|through|-|–|or)\s*(?:#|no\.?\s*)?\d+)*)", re.IGNORECASE)
CITATION_KEYS = {"alert", "metric", "value", "turn_index"}
TEXT_FIELDS = ("root_cause_hypothesis", "ui_ux_intervention", "prompt_or_model_adjustment", "estimated_operational_impact")
ALERT_NAMES = ("OVERLOAD_FATIGUE", "AUTOMATION_BIAS_RISK", "UNDER_RELIANCE_FRICTION", "PROMPT_THRASHING_LOOP")
CONF_RANK = {"low": 0, "medium": 1, "high": 2}


def _norm_name(text: str) -> str:
    return re.sub(r"[^a-z]", "", text.lower())


ALERT_NAME_PATTERNS = {a: re.compile(r"[\W_]*".join(re.escape(w) for w in a.lower().split("_")), re.IGNORECASE)
                       for a in ("OVERLOAD_FATIGUE", "AUTOMATION_BIAS_RISK", "UNDER_RELIANCE_FRICTION", "PROMPT_THRASHING_LOOP")}


class AdviceValidationError(ValueError):
    """A payload broke evidence locking or the schema."""


# --------------------------------------------------------------------------- input
@label_free
def build_anomaly_dicts(alerts: pd.DataFrame, session_summary: pd.DataFrame,
                        tests: pd.DataFrame | None = None) -> list[dict]:
    """One anomaly dictionary per session, from the detector's outputs only."""
    out = []
    by_session = {sid: g for sid, g in alerts.groupby("session_id")} if len(alerts) else {}
    tests_by = {sid: g for sid, g in tests.groupby("session_id")} if tests is not None and len(tests) else {}
    for r in session_summary.sort_values("session_id").itertuples():
        g = by_session.get(r.session_id)
        d = {
            "session_id": r.session_id,
            "alerts": [] if g is None else [
                {"alert": a.alert, "p_adjusted": float(a.p_adjusted),
                 "sub_flag": getattr(a, "sub_flag", "") or "", "evidence": list(a.evidence)}
                for a in g.itertuples()
            ],
            "operational": {
                "wasted_token_ratio": float(r.wasted_token_ratio),
                "verification_overhead": float(r.verification_overhead),
                "net_time_saved_sec": float(r.net_time_saved_sec),
                "n_turns": int(r.n_turns),
            },
        }
        if r.session_id in tests_by:
            d["tests"] = {t.test: {"p_adjusted": float(t.p_adjusted), "survives_fdr": bool(t.survives_fdr)}
                          for t in tests_by[r.session_id].itertuples()}
        out.append(d)
    return out


# --------------------------------------------------------------------------- number formats
def fmt_count(v) -> str:
    return str(int(v))


def fmt_ratio(v) -> str:
    return f"{float(v):.2f}"


def fmt_pct(v) -> str:
    return f"{100.0 * float(v):.1f}%"


def fmt_sec(v) -> str:
    return f"{float(v):.0f}"


FORMATS: tuple[Callable[[Any], str], ...] = (fmt_count, fmt_ratio, fmt_pct, fmt_sec)


def _numbers_in(obj) -> list[float]:
    if isinstance(obj, bool) or obj is None:
        return []
    if isinstance(obj, (int, float)):
        return [] if (isinstance(obj, float) and math.isnan(obj)) else [obj]
    if isinstance(obj, dict):
        return [x for v in obj.values() for x in _numbers_in(v)]
    if isinstance(obj, (list, tuple)):
        return [x for v in obj for x in _numbers_in(v)]
    return []


def allowed_numbers(anomaly: dict) -> set[str]:
    """Every string a number from the input may legitimately appear as."""
    allowed = set()
    for v in _numbers_in({"alerts": anomaly.get("alerts", []), "operational": anomaly.get("operational", {})}):
        for f in FORMATS:
            try:
                allowed.add(f(v))
            except (TypeError, ValueError, OverflowError):
                pass
            if f is fmt_count and float(v).is_integer():
                allowed.add(str(int(v)))
    return allowed


# --------------------------------------------------------------------------- guardrails
def cited_turns(alert: dict) -> set[int]:
    return {int(e["turn_index"]) for e in alert["evidence"] if e.get("turn_index") is not None}


def validate_payload(payload: dict, anomaly: dict) -> None:
    """Schema, evidence locking and anti-apophenia. Raises AdviceValidationError for malformed payloads."""
    if not isinstance(payload, dict):
        raise AdviceValidationError("payload must be a dict")
    for key, typ in ADVICE_KEYS.items():
        if key not in payload:
            raise AdviceValidationError(f"missing key {key}")
        if not isinstance(payload[key], typ):
            raise AdviceValidationError(f"{key} must be {typ.__name__}")
    extra = set(payload) - set(ADVICE_KEYS)
    if extra:
        raise AdviceValidationError(f"unexpected keys {sorted(extra)}")
    if payload["status"] not in STATUSES:
        raise AdviceValidationError("bad status")
    if payload["confidence_level"] not in CONFIDENCE:
        raise AdviceValidationError("bad confidence_level")
    if payload["session_id"] != anomaly.get("session_id"):
        raise AdviceValidationError("session_id does not match the input")

    raised = {a["alert"]: a for a in anomaly.get("alerts", [])}
    reported = payload["detected_alerts"]
    if not all(isinstance(a, str) for a in reported) or len(set(reported)) != len(reported):
        raise AdviceValidationError("detected_alerts must be distinct alert names")
    if not set(reported) <= set(raised):
        raise AdviceValidationError("payload names an alert the detector did not raise")
    if payload["status"] == "NO_ACTIONABLE_ANOMALY" and (reported or payload["evidence_citations"]):
        raise AdviceValidationError("NO_ACTIONABLE_ANOMALY cannot list alerts or citations")
    if payload["status"] == "NO_ACTIONABLE_ANOMALY" and payload["confidence_level"] != "low":
        raise AdviceValidationError("NO_ACTIONABLE_ANOMALY must have confidence 'low'")
    # every coherent alert the detector raised must be reported; none may be dropped silently (G10)
    coherent = {a["alert"] for a in anomaly.get("alerts", []) if len(cited_turns(a)) >= MIN_COHERENT_TURNS}
    missing = coherent - set(reported)
    if missing:
        raise AdviceValidationError(f"coherent alerts not reported: {sorted(missing)}")
    if payload["status"] == "ACTIONABLE" and not reported:
        raise AdviceValidationError("ACTIONABLE needs at least one alert")

    evidence = {(a["alert"], e["metric"], e.get("turn_index")): e["value"]
                for a in anomaly.get("alerts", []) for e in a["evidence"]}
    cited_by_alert: dict[str, set[int]] = {a: set() for a in reported}
    n_cites: dict[str, int] = {a: 0 for a in reported}
    for c in payload["evidence_citations"]:
        if not isinstance(c, dict) or set(c) != CITATION_KEYS:
            raise AdviceValidationError(f"citation must have exactly the fields {sorted(CITATION_KEYS)}")
        if not isinstance(c["alert"], str) or not isinstance(c["metric"], str):
            raise AdviceValidationError("citation alert and metric must be strings")
        if c["turn_index"] is not None and (isinstance(c["turn_index"], bool) or not isinstance(c["turn_index"], int)):
            raise AdviceValidationError("citation turn_index must be an integer or None")
        if not _plain_value(c["value"]):
            raise AdviceValidationError("citation value must be a number, string, None or a list of those")
        if c["alert"] not in cited_by_alert:
            raise AdviceValidationError(f"citation for an alert not reported: {c['alert']}")
        key = (c["alert"], c["metric"], c["turn_index"])
        if key not in evidence:
            raise AdviceValidationError(f"citation not in evidence: {key}")
        if evidence[key] != c["value"]:
            raise AdviceValidationError(f"citation value differs from evidence: {key}")
        n_cites[c["alert"]] += 1
        if c["turn_index"] is not None:
            cited_by_alert[c["alert"]].add(int(c["turn_index"]))
    for alert in reported:
        if n_cites[alert] == 0:
            raise AdviceValidationError(f"{alert} is reported without citations")
        if len(cited_by_alert[alert]) < MIN_COHERENT_TURNS:
            raise AdviceValidationError(f"{alert} cites fewer than {MIN_COHERENT_TURNS} distinct turns (anti-apophenia)")

    if reported:
        ceiling = confidence_from_p([raised[a]["p_adjusted"] for a in reported])
        if CONF_RANK[payload["confidence_level"]] > CONF_RANK[ceiling]:
            raise AdviceValidationError(f"confidence_level exceeds what the evidence supports ({ceiling})")

    allowed = allowed_numbers(anomaly)
    all_cited = set().union(*cited_by_alert.values()) if cited_by_alert else set()
    for field in TEXT_FIELDS:
        text = payload[field]
        if SCI_NOTATION.search(text):
            raise AdviceValidationError(f"scientific notation in {field}")
        if FRACTION_CHARS.search(text) or UNIT_SUFFIX.search(text):
            raise AdviceValidationError(f"fraction character or unit suffix on a number in {field}")
        word = NUMBER_WORDS.search(text)
        if word:
            raise AdviceValidationError(f"number written as a word ('{word.group(0)}') in {field}")
        for token in NUMBER.findall(text):
            if token not in allowed:
                raise AdviceValidationError(f"number '{token}' in {field} is not in the anomaly dictionary")
        for group in TURN_MENTION.findall(text):
            for t in (int(x) for x in re.findall(r"\d+", group)):
                if t not in all_cited:
                    raise AdviceValidationError(f"turn {t} mentioned in {field} is not cited")
        for name, pattern in ALERT_NAME_PATTERNS.items():
            if pattern.search(text) and name not in reported:
                raise AdviceValidationError(f"{name} named in {field} but not reported")


def _plain_value(v, depth: int = 0) -> bool:
    if v is None or isinstance(v, (bool, int, float, str)):
        return True
    if isinstance(v, (list, tuple)) and depth < 3:
        return all(_plain_value(x, depth + 1) for x in v)
    return False


def confidence_from_p(p_values: list[float]) -> str:
    p = min(p_values) if p_values else 1.0
    return "high" if p < 0.001 else ("medium" if p < 0.01 else "low")


# --------------------------------------------------------------------------- templates
def _turn_list(turns) -> str:
    return ", ".join(str(t) for t in sorted(turns))


def _ev(alert: dict, metric: str):
    for e in alert["evidence"]:
        if e["metric"] == metric:
            return e["value"]
    return None


def _render(alert: dict) -> tuple[str, str, str]:
    name = alert["alert"]
    turns = _turn_list(cited_turns(alert))
    if name == "OVERLOAD_FATIGUE":
        slope = _ev(alert, "vigilance_slope_log_l_norm")
        drift = _ev(alert, "drift_signal_turn")
        start = f"from turn {fmt_count(drift)}" if drift is not None else "in the later part of the session"
        return (
            f"Verification time falls steadily (slope of log L_norm {fmt_ratio(slope)} per turn) and drops below "
            f"the cohort {start}; low-latency turns: {turns}. Together with a more scattered interaction mix or "
            f"fewer caught errors, this pattern fits fatigue or overload rather than growing skill."
            + (" Fast acceptances with missed errors appear only after the drift, so they are reported as fatigue "
               "complacency rather than automation bias." if alert.get("sub_flag") == "fatigue_complacency" else ""),
            "Shorten long sessions: suggest a break or a summary checkpoint when the drift signal fires, and "
            "collapse secondary panels so attention stays on the output being checked.",
            "Split long outputs into smaller, verifiable chunks and ask the model to flag the claims that "
            "most need checking.",
        )
    if name == "AUTOMATION_BIAS_RISK":
        fast = [e for e in alert["evidence"] if e["metric"] == "missed_error_fast_turn"]
        missed = _turn_list(e["turn_index"] for e in fast)
        return (
            f"On {fmt_count(_ev(alert, 'rubber_stamp_turns'))} of {fmt_count(_ev(alert, 'critical_turns'))} proposal "
            f"or correction turns, inspection was faster than plausible verification, and on turn(s) {missed} a "
            f"medium or critical seeded error was accepted. Fast acceptance together with missed errors suggests "
            f"automation bias, not efficiency. Cited turns: {turns}.",
            "Add friction in proportion to the stakes on proposal and correction turns: highlight claims that "
            "need checking, show sources inline and ask for an explicit confirmation before accepting.",
            "Ask the model to state its uncertainty and list its assumptions on proposal and correction outputs.",
        )
    if name == "UNDER_RELIANCE_FRICTION":
        return (
            f"{fmt_count(_ev(alert, 'rewrite_turns'))} outputs with no seeded error were heavily rewritten, while "
            f"inspection on clean turns sits above the cohort (median robust z {fmt_ratio(_ev(alert, 'median_z_l_norm_clean_turns'))}, "
            f"Wilcoxon p for higher clean-turn latency {fmt_ratio(_ev(alert, 'wilcoxon_p_clean_latency_elevated'))}). "
            f"Correct work is being redone, which points to low trust or a poor fit between output and need. "
            f"Rewritten turns: {turns}.",
            "Make provenance and checks visible (sources, tests passed, what was verified) and offer targeted "
            "edits instead of full regeneration.",
            "Collect the user's edits as style and content constraints and include them in the prompt.",
        )
    if name == "PROMPT_THRASHING_LOOP":
        return (
            f"A run of {fmt_count(_ev(alert, 'longest_loop_turns'))} consecutive turns regenerated or rewrote "
            f"without converging (turns {turns}). The user is reformulating rather than refining.",
            "After repeated regenerations, offer a structured clarification step (goal, constraints, an example) "
            "instead of another regenerate button press.",
            "Ask the model to restate the goal and its open questions before producing another full answer.",
        )
    raise ValueError(f"no template for {name}")


# --------------------------------------------------------------------------- advisor
class LLMConnector(Protocol):
    """Phase 2: any connector must return a payload dict that passes validate_payload."""

    def __call__(self, anomaly: dict) -> dict: ...


@label_free
def advise(anomaly: dict, *, mode: str = "offline", connector: LLMConnector | None = None) -> dict:
    """Return a validated AdvicePayload for one session."""
    if mode == "llm":
        if connector is None:
            raise NotImplementedError("the LLM connector is Phase 2; pass a connector or use mode='offline'")
        payload = connector(anomaly)
        validate_payload(payload, anomaly)
        return payload
    if mode != "offline":
        raise ValueError(f"unknown mode {mode}")

    coherent = [a for a in anomaly.get("alerts", []) if len(cited_turns(a)) >= MIN_COHERENT_TURNS]
    op = anomaly.get("operational", {})
    if not coherent:
        payload = {
            "session_id": anomaly["session_id"], "status": "NO_ACTIONABLE_ANOMALY",
            "detected_alerts": [], "evidence_citations": [],
            "root_cause_hypothesis": "No alert survived false-discovery control with enough coherent anomalous turns to report; no pattern is claimed.",
            "ui_ux_intervention": "None.", "prompt_or_model_adjustment": "None.",
            "estimated_operational_impact": "Not estimated.", "confidence_level": "low",
        }
        validate_payload(payload, anomaly)
        return payload

    roots, uis, prompts, citations = [], [], [], []
    for a in coherent:
        r, u, pr = _render(a)
        roots.append(f"[{a['alert']}] {r}")
        uis.append(f"[{a['alert']}] {u}")
        prompts.append(f"[{a['alert']}] {pr}")
        citations += [{"alert": a["alert"], "metric": e["metric"], "value": e["value"], "turn_index": e.get("turn_index")}
                      for e in a["evidence"]]
    impact = (
        f"Verification takes {fmt_pct(op['verification_overhead'])} of session time and "
        f"{fmt_pct(op['wasted_token_ratio'])} of tokens went to reformulation loops. Net time saved against the "
        f"simulated no-AI reference: {fmt_sec(op['net_time_saved_sec'])} s; that reference is an assumption, "
        f"not a measurement."
    )
    payload = {
        "session_id": anomaly["session_id"], "status": "ACTIONABLE",
        "detected_alerts": [a["alert"] for a in coherent], "evidence_citations": citations,
        "root_cause_hypothesis": " ".join(roots), "ui_ux_intervention": " ".join(uis),
        "prompt_or_model_adjustment": " ".join(prompts), "estimated_operational_impact": impact,
        "confidence_level": confidence_from_p([a["p_adjusted"] for a in coherent]),
    }
    validate_payload(payload, anomaly)
    return payload
