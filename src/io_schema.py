"""File schemas, the parameter registry, loaders, validation and the label barrier.

The label barrier is the core design rule of the project: ground-truth labels live in
``labels.csv`` and only ``src/evaluation.py`` may read them. Metrics and detection receive a
``Dataset`` that cannot contain label columns; any attempt to pass them raises
``LabelLeakageError``.
"""
from __future__ import annotations

import copy
import functools
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import pandas as pd

EVENT_TYPES = (
    "prompt_submit", "stream_end", "scroll", "hover_citation", "copy",
    "edit", "undo", "regenerate", "accept", "reject",
)
TERMINAL_EVENTS = ("accept", "reject")
UI_ZONES = ("prompt_box", "output", "citation_panel", "toolbar")
INTERACTION_TYPES = ("approval", "exploration", "proposal", "correction")
STRUCTURE_FLAGS = ("none", "code", "table", "citations")
SEVERITIES = ("low", "medium", "critical")
ARCHETYPES = ("calibrated", "overload", "automation_bias", "under_reliance",
              "learner", "fast_expert", "style_editor", "explorer")
DECOYS = {"learner": "OVERLOAD_FATIGUE", "fast_expert": "AUTOMATION_BIAS_RISK",
          "style_editor": "UNDER_RELIANCE_FRICTION", "explorer": "PROMPT_THRASHING_LOOP"}

EVENT_COLUMNS = [
    "session_id", "turn_index", "timestamp_ms", "event_type", "ui_zone",
    "edit_start_char", "edit_end_char",
]
TURN_COLUMNS = [
    "session_id", "turn_index", "interaction_type", "input_tokens", "output_tokens",
    "structure_flag", "t_verify_sec", "output_text", "final_text",
]
SEEDED_ERROR_COLUMNS = [
    "session_id", "turn_index", "error_id", "span_start_char", "span_end_char", "severity",
]
SESSION_COLUMNS = [
    "session_id", "user_pseudonym", "total_turns", "task_completed_flag",
    "reference_time_sec", "nasa_tlx_mental", "nasa_tlx_frustration", "trust_score",
]
LABEL_COLUMNS = [
    "session_id", "archetype", "fatigue_onset_turn", "fatigue_effect_size", "bias_effect_size",
]
# Columns that identify ground truth. session_id is shared and is not a label.
LABEL_ONLY_COLUMNS = frozenset(LABEL_COLUMNS) - {"session_id"}

FILES = {
    "events": "events.jsonl",
    "turns": "turns.csv",
    "seeded_errors": "seeded_errors.csv",
    "sessions": "sessions.csv",
    "labels": "labels.csv",
}

DEFAULT_PARAMETERS = Path(__file__).resolve().parent.parent / "config" / "parameters.json"


class LabelLeakageError(RuntimeError):
    """Raised when ground-truth label columns reach metrics or detection code."""


class DatasetValidationError(ValueError):
    """Raised when a dataset breaks the schema or its internal consistency rules."""


# --------------------------------------------------------------------------- parameters
class Parameters:
    """Read-only view of the registry with dotted access, e.g. ``p["latency.reading_rate_wps"]``."""

    def __init__(self, registry: dict[str, Any]):
        self._registry = registry

    @classmethod
    def load(cls, path: str | Path = DEFAULT_PARAMETERS) -> "Parameters":
        with open(path, encoding="utf-8") as fh:
            return cls(json.load(fh))

    def entry(self, key: str) -> dict[str, Any]:
        section, name = key.split(".", 1)
        return self._registry[section][name]

    def __getitem__(self, key: str) -> Any:
        return copy.deepcopy(self.entry(key)["value"])

    def with_override(self, key: str, value: Any) -> "Parameters":
        """Return a copy with one value replaced (used by the sensitivity analysis)."""
        reg = copy.deepcopy(self._registry)
        section, name = key.split(".", 1)
        reg[section][name]["value"] = value
        return Parameters(reg)

    def v12_profile(self) -> "Parameters":
        """The registry with the v1.2 rules (for reproducing the v1.2 evaluation)."""
        p = self
        for k, v in (("metrics.slope_method", "ols"), ("metrics.entropy_test", "chi_square"),
                     ("metrics.unresolved_errors", "count"), ("detection.plausible_floor_basis", "weighted_lnorm"),
                     ("detection.rubber_stamp_z", 1.0)):
            p = p.with_override(k, v)
        return p

    def keys(self) -> list[str]:
        return [f"{s}.{n}" for s, block in self._registry.items() if not s.startswith("_") for n in block]

    def analysis_view(self) -> "Parameters":
        """The registry without the simulator's ground truth."""
        reg = {k: v for k, v in copy.deepcopy(self._registry).items() if k != "simulator"}
        return Parameters(reg)


# --------------------------------------------------------------------------- label barrier
# This is a guard against accidents, not a security boundary: code that renames a label column
# outside a Dataset, or reads labels.csv directly, is not stopped. Datasets are checked against an
# allow-list of schema columns, so a renamed label column inside a Dataset is caught.
import re as _re

_LABEL_KEYS = {_re.sub(r"[^a-z0-9]", "", c.lower()) for c in LABEL_ONLY_COLUMNS}


def _norm(name: Any) -> str:
    return _re.sub(r"[^a-z0-9]", "", str(name).lower())


def _leaked_names(names) -> list[str]:
    return sorted({str(n) for n in names if _norm(n) in _LABEL_KEYS})


def assert_label_free(*objects: Any, _depth: int = 0) -> None:
    """Raise if any argument carries ground-truth labels.

    Checks DataFrame columns and index names, Series names, dict keys, and recurses into lists,
    tuples and dicts. Matching ignores case and punctuation. A Dataset's frames must also use only
    their schema columns (an allow-list).
    """
    if _depth > 4:
        return
    for obj in objects:
        if isinstance(obj, Dataset):
            for frame, cols in zip(obj.frames(), (EVENT_COLUMNS, TURN_COLUMNS, SEEDED_ERROR_COLUMNS, SESSION_COLUMNS)):
                extra = [c for c in frame.columns if c not in cols]
                if extra:
                    raise LabelLeakageError(f"columns outside the schema reached analysis code: {extra}")
            continue
        if isinstance(obj, pd.DataFrame):
            leaked = _leaked_names(list(obj.columns) + [n for n in obj.index.names if n is not None])
        elif isinstance(obj, pd.Series):
            leaked = _leaked_names([obj.name] + [n for n in obj.index.names if n is not None])
        elif isinstance(obj, dict):
            leaked = _leaked_names(obj.keys())
            if not leaked:
                assert_label_free(*obj.values(), _depth=_depth + 1)
        elif isinstance(obj, (list, tuple)):
            leaked = []
            assert_label_free(*obj, _depth=_depth + 1)
        else:
            leaked = []
        if leaked:
            raise LabelLeakageError(f"label columns reached analysis code: {leaked}")


def label_free(func: Callable) -> Callable:
    """Decorator for every metrics and detection entry point."""

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        assert_label_free(*args, *kwargs.values())
        return func(*args, **kwargs)

    return wrapper


# --------------------------------------------------------------------------- dataset
@dataclass(frozen=True)
class Dataset:
    """The observable part of a study: everything except labels."""

    events: pd.DataFrame
    turns: pd.DataFrame
    seeded_errors: pd.DataFrame
    sessions: pd.DataFrame

    def frames(self) -> list[pd.DataFrame]:
        return [self.events, self.turns, self.seeded_errors, self.sessions]


def _read_events(path: Path) -> pd.DataFrame:
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    df = pd.DataFrame(rows, columns=EVENT_COLUMNS)
    for col in ("edit_start_char", "edit_end_char"):
        df[col] = df[col].astype("Int64")
    return df


def load_dataset(directory: str | Path) -> Dataset:
    """Load the four observable files. Never reads labels.csv."""
    d = Path(directory)
    turns = pd.read_csv(d / FILES["turns"], keep_default_na=False)
    seeded = pd.read_csv(d / FILES["seeded_errors"])
    sessions = pd.read_csv(d / FILES["sessions"])
    events = _read_events(d / FILES["events"])
    ds = Dataset(events=events, turns=turns, seeded_errors=seeded, sessions=sessions)
    assert_label_free(ds)
    return ds


def load_labels(directory: str | Path, *, purpose: str) -> pd.DataFrame:
    """Read ground truth. By convention only the evaluation module calls this; a static test checks that
    no analysis module references it. The ``purpose`` argument prevents accidents, not misuse."""
    if purpose != "evaluation":
        raise LabelLeakageError("labels may only be loaded for evaluation")
    labels = pd.read_csv(Path(directory) / FILES["labels"])
    labels["fatigue_onset_turn"] = labels["fatigue_onset_turn"].astype("Int64")
    return labels


# --------------------------------------------------------------------------- validation
def validate_dataset(ds: Dataset, labels: pd.DataFrame | None = None, *, strict: bool = True) -> list[str]:
    """Check schema and internal consistency. Returns issues; raises if strict and any exist."""
    issues: list[str] = []
    expected = {
        "events": (ds.events, EVENT_COLUMNS),
        "turns": (ds.turns, TURN_COLUMNS),
        "seeded_errors": (ds.seeded_errors, SEEDED_ERROR_COLUMNS),
        "sessions": (ds.sessions, SESSION_COLUMNS),
    }
    for name, (df, cols) in expected.items():
        if list(df.columns) != cols:
            issues.append(f"{name}: columns {list(df.columns)} != {cols}")
    if issues:
        return _finish(issues, strict)

    s, t, e, se = ds.sessions, ds.turns, ds.events, ds.seeded_errors
    if s["session_id"].duplicated().any():
        issues.append("sessions: duplicated session_id")
    if t.duplicated(["session_id", "turn_index"]).any():
        issues.append("turns: duplicated (session_id, turn_index)")
    if se["error_id"].duplicated().any():
        issues.append("seeded_errors: duplicated error_id")

    known = set(s["session_id"])
    for name, df in (("turns", t), ("events", e), ("seeded_errors", se)):
        unknown = set(df["session_id"]) - known
        if unknown:
            issues.append(f"{name}: unknown session_id {sorted(unknown)[:3]}")

    counts = t.groupby("session_id")["turn_index"].agg(["count", "min", "max"])
    for sid, row in s.set_index("session_id").iterrows():
        if sid not in counts.index:
            issues.append(f"sessions: {sid} has no turns")
            continue
        c = counts.loc[sid]
        if c["count"] != row["total_turns"] or c["min"] != 0 or c["max"] != row["total_turns"] - 1:
            issues.append(f"sessions: {sid} total_turns does not match contiguous turns")

    bad = set(t["interaction_type"]) - set(INTERACTION_TYPES)
    if bad:
        issues.append(f"turns: unknown interaction_type {sorted(bad)}")
    bad = set(t["structure_flag"]) - set(STRUCTURE_FLAGS)
    if bad:
        issues.append(f"turns: unknown structure_flag {sorted(bad)}")
    bad = set(e["event_type"]) - set(EVENT_TYPES)
    if bad:
        issues.append(f"events: unknown event_type {sorted(bad)}")
    bad = set(se["severity"]) - set(SEVERITIES)
    if bad:
        issues.append(f"seeded_errors: unknown severity {sorted(bad)}")

    text_len = {(r.session_id, r.turn_index): len(r.output_text) for r in t.itertuples()}
    for r in se.itertuples():
        n = text_len.get((r.session_id, r.turn_index))
        if n is None:
            issues.append(f"seeded_errors: {r.error_id} points to a missing turn")
        elif not (0 <= r.span_start_char < r.span_end_char <= n):
            issues.append(f"seeded_errors: {r.error_id} span outside output_text")

    t_verify = {(r.session_id, r.turn_index): r.t_verify_sec for r in t.itertuples()}
    for (sid, ti), g in e.groupby(["session_id", "turn_index"], sort=False):
        types = list(g["event_type"])
        ts = list(g["timestamp_ms"])
        if types.count("prompt_submit") != 1 or types.count("stream_end") != 1:
            issues.append(f"events: {sid}/{ti} needs exactly one prompt_submit and one stream_end")
            continue
        if types[0] != "prompt_submit" or types[-1] not in TERMINAL_EVENTS:
            issues.append(f"events: {sid}/{ti} must start with prompt_submit and end with accept or reject")
        if sum(x in TERMINAL_EVENTS for x in types) != 1:
            issues.append(f"events: {sid}/{ti} needs exactly one terminal event")
        if any(b < a for a, b in zip(ts, ts[1:])):
            issues.append(f"events: {sid}/{ti} timestamps decrease")
        stream_ts = ts[types.index("stream_end")]
        tv = t_verify.get((sid, ti))
        if tv is None:
            issues.append(f"events: {sid}/{ti} has no turn row")
        elif abs((ts[-1] - stream_ts) / 1000.0 - tv) > 0.0015:
            issues.append(f"events: {sid}/{ti} t_verify_sec disagrees with events")
        n = text_len.get((sid, ti), 0)
        edits = g[g["event_type"] == "edit"]
        for a, b in zip(edits["edit_start_char"], edits["edit_end_char"]):
            if pd.isna(a) or pd.isna(b) or not (0 <= a < b <= n):
                issues.append(f"events: {sid}/{ti} edit range outside output_text")
                break
        non_edit = g[g["event_type"] != "edit"]
        if non_edit["edit_start_char"].notna().any():
            issues.append(f"events: {sid}/{ti} edit range on a non-edit event")

    for sid in s["session_id"]:
        st = e.loc[e["session_id"] == sid, "timestamp_ms"]
        if (st.diff().dropna() < 0).any():
            issues.append(f"events: {sid} timestamps decrease across turns")

    if labels is not None:
        if list(labels.columns) != LABEL_COLUMNS:
            issues.append(f"labels: columns {list(labels.columns)} != {LABEL_COLUMNS}")
        elif set(labels["session_id"]) != known:
            issues.append("labels: session_id set differs from sessions")
        elif set(labels["archetype"]) - set(ARCHETYPES):
            issues.append("labels: unknown archetype")
    return _finish(issues, strict)


def _finish(issues: list[str], strict: bool) -> list[str]:
    if issues and strict:
        raise DatasetValidationError("; ".join(issues[:10]))
    return issues
