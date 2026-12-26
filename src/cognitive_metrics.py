"""Behavioral and psychometric markers (brief Section 6).

Public entry points carry ``@label_free``, a guard against accidentally passing ground truth
(see ``io_schema.assert_label_free`` for what it does and does not catch).
"""
from __future__ import annotations

import difflib
import math
import zlib

import numpy as np
import pandas as pd
from scipy import stats

from .io_schema import Dataset, Parameters, label_free

CRITICAL_TYPES = ("proposal", "correction")


# --------------------------------------------------------------------------- 6.1 latency
def expected_verification_time(
    output_tokens: float,
    interaction_type: str,
    structure_flag: str,
    params: Parameters,
    *,
    reading_rate_key: str = "latency.reading_rate_wps",
) -> float:
    """T_expected in seconds (brief 6.1).

    T_expected = T_motor + (output_tokens / tokens_per_word) / reading_rate_wps
                 * W_interaction[type] * W_structure[flag] * verify_factor
    """
    words = output_tokens / params["latency.tokens_per_word"]
    reading = words / params[reading_rate_key]
    return (
        params["latency.t_motor_sec"]
        + reading
        * params["latency.w_interaction"][interaction_type]
        * params["latency.w_structure"][structure_flag]
        * params["latency.verify_factor"]
    )


# --------------------------------------------------------------------------- 6.2 edit ratio
def edit_ratio(output_text: str, final_text: str) -> float:
    """1 - word-level difflib similarity. 0 = untouched, 1 = fully rewritten."""
    a, b = output_text.split(), final_text.split()
    if not a and not b:
        return 0.0
    return 1.0 - difflib.SequenceMatcher(None, a, b, autojunk=False).ratio()


# --------------------------------------------------------------------------- 6.3 catch rate
@label_free
def seeded_error_outcomes(ds: Dataset) -> pd.DataFrame:
    """One row per seeded error: caught if a reject occurs on its turn or an edit overlaps its span.

    ``unresolved`` (v1.4, R3): the turn contains a regenerate event and ends in reject, i.e. a
    reformulation loop turn. Such errors count as neither caught nor missed downstream.
    """
    e = ds.events
    rejects = set(map(tuple, e.loc[e.event_type == "reject", ["session_id", "turn_index"]].to_numpy()))
    regens = set(map(tuple, e.loc[e.event_type == "regenerate", ["session_id", "turn_index"]].to_numpy()))
    edits = e[e.event_type == "edit"]
    edit_map: dict[tuple, list[tuple[int, int]]] = {}
    for r in edits.itertuples():
        edit_map.setdefault((r.session_id, r.turn_index), []).append((int(r.edit_start_char), int(r.edit_end_char)))
    rows = []
    for r in ds.seeded_errors.itertuples():
        key = (r.session_id, r.turn_index)
        by_reject = key in rejects
        by_edit = any(a < r.span_end_char and b > r.span_start_char for a, b in edit_map.get(key, []))
        rows.append({
            "session_id": r.session_id, "turn_index": r.turn_index, "error_id": r.error_id,
            "severity": r.severity, "caught": bool(by_reject or by_edit),
            "caught_by": "reject" if by_reject else ("edit" if by_edit else ""),
            "unresolved": bool(by_reject and key in regens),
        })
    return pd.DataFrame(rows, columns=["session_id", "turn_index", "error_id", "severity", "caught", "caught_by", "unresolved"])


def resolved(outcomes: pd.DataFrame) -> pd.DataFrame:
    """Errors that count as caught or missed (v1.4, R3)."""
    return outcomes[~outcomes.unresolved]


def catch_rate_posterior(caught: list[bool], severities: list[str], params: Parameters,
                         credible: float = 0.90) -> dict:
    """Beta-Binomial posterior of the catch rate with severity weights (brief 6.3)."""
    prior = params["metrics.ecr_prior"]
    w = params["metrics.severity_weights"]
    hits = sum(w[s] for c, s in zip(caught, severities) if c)
    misses = sum(w[s] for c, s in zip(caught, severities) if not c)
    a, b = prior["alpha"] + hits, prior["beta"] + misses
    tail = (1.0 - credible) / 2.0
    return {
        "ecr_mean": a / (a + b),
        "ecr_lo": float(stats.beta.ppf(tail, a, b)),
        "ecr_hi": float(stats.beta.ppf(1.0 - tail, a, b)),
        "ecr_alpha": a, "ecr_beta": b, "n_errors": len(caught),
    }


# --------------------------------------------------------------------------- 6.4 entropy
def smoothed_entropy(counts: np.ndarray, alpha: float) -> float:
    """Normalized Shannon entropy in [0, 1] of Dirichlet-smoothed counts (brief 6.4)."""
    counts = np.asarray(counts, dtype=float)
    k = counts.size
    p = (counts + alpha) / (counts.sum() + k * alpha)
    return float(-(p * np.log(p)).sum() / math.log(k))


@label_free
def micro_event_counts(ds: Dataset, params: Parameters) -> pd.DataFrame:
    """Counts of verification-phase event types per turn (rows: turns; columns: types)."""
    types = params["metrics.micro_event_types"]
    e = ds.events[ds.events.event_type.isin(types)]
    counts = pd.crosstab([e.session_id, e.turn_index], e.event_type)
    idx = pd.MultiIndex.from_frame(ds.turns[["session_id", "turn_index"]])
    return counts.reindex(index=idx, columns=types, fill_value=0)


# --------------------------------------------------------------------------- turn features
@label_free
def turn_features(ds: Dataset, params: Parameters) -> pd.DataFrame:
    """One row per turn with every turn-level marker."""
    params = params.analysis_view()
    t = ds.turns.copy()
    t["t_expected"] = [
        expected_verification_time(r.output_tokens, r.interaction_type, r.structure_flag, params)
        for r in t.itertuples()
    ]
    t["l_norm"] = t["t_verify_sec"] / t["t_expected"]
    # v1.4, R4: verification time against one unweighted read of the output at the cited rate
    t["t_read_once"] = params["latency.t_motor_sec"] + (t["output_tokens"] / params["latency.tokens_per_word"]) / params["latency.reading_rate_wps"]
    t["l_read"] = t["t_verify_sec"] / t["t_read_once"]
    t["log_l_norm"] = np.log(t["l_norm"])
    t["edit_ratio"] = [edit_ratio(a, b) for a, b in zip(t.output_text, t.final_text)]
    t["warmup"] = t["turn_index"] < int(params["metrics.warmup_turns"])

    e = ds.events
    term = e[e.event_type.isin(["accept", "reject"])].set_index(["session_id", "turn_index"]).event_type
    key = pd.MultiIndex.from_frame(t[["session_id", "turn_index"]])
    t["terminal"] = term.reindex(key).to_numpy()
    counts = micro_event_counts(ds, params)
    t["n_regenerate"] = counts["regenerate"].to_numpy()
    t["n_micro_events"] = counts.sum(axis=1).to_numpy()

    outcomes = seeded_error_outcomes(ds)
    sev_rank = {"low": 1, "medium": 2, "critical": 3}
    if len(outcomes):
        o = outcomes.assign(rank=outcomes.severity.map(sev_rank))
        g = o.groupby(["session_id", "turn_index"])
        excl = params["metrics.unresolved_errors"] == "exclude"
        missed = o[(~o.caught) & (~o.unresolved)] if excl else o[~o.caught]
        agg = pd.DataFrame({
            "n_errors": g.size(),
            "n_missed": missed.groupby(["session_id", "turn_index"]).size(),
            "max_missed_rank": missed.groupby(["session_id", "turn_index"])["rank"].max(),
        })
        agg = agg.reindex(key)
    else:
        agg = pd.DataFrame(index=key, columns=["n_errors", "n_missed", "max_missed_rank"])
    t["n_errors"] = agg["n_errors"].fillna(0).astype(int).to_numpy()
    t["n_missed"] = agg["n_missed"].fillna(0).astype(int).to_numpy()
    inv = {v: k for k, v in sev_rank.items()}
    t["missed_severity"] = [inv.get(int(x), "") if pd.notna(x) else "" for x in agg["max_missed_rank"]]

    t["window_entropy"] = _window_entropy(t, counts, params)
    return t.drop(columns=["output_text", "final_text"])


def _window_entropy(t: pd.DataFrame, counts: pd.DataFrame, params: Parameters) -> np.ndarray:
    """Entropy over the trailing window of w turns; NaN until the window is full."""
    w = int(params["metrics.entropy_window_turns"])
    alpha = params["metrics.dirichlet_alpha"]
    out = np.full(len(t), np.nan)
    c = counts.to_numpy()
    sid = t["session_id"].to_numpy()
    for i in range(len(t)):
        j = i - w + 1
        if j >= 0 and sid[j] == sid[i]:
            out[i] = smoothed_entropy(c[j:i + 1].sum(axis=0), alpha)
    return out


# --------------------------------------------------------------------------- 6.5 vigilance slope
@label_free
def session_seed(session_id: str, stream: int) -> np.random.Generator:
    """Per-session generator derived from the session id (CRC-32), one stream per test (v1.4)."""
    return np.random.default_rng([zlib.crc32(str(session_id).encode("utf-8")), stream])


def _ols(x: np.ndarray, y: np.ndarray) -> tuple[float, np.ndarray]:
    xc = x - x.mean()
    b = float((xc * (y - y.mean())).sum() / (xc * xc).sum())
    resid = y - (y.mean() + b * xc)
    return b, resid


def _p_from_t(b: float, se: float, df: int) -> float:
    if se > 0 and np.isfinite(se):
        return float(stats.t.cdf(b / se, df=df))
    return 0.0 if b < 0 else (1.0 if b > 0 else 0.5)  # exact fit: the sign is certain


def slope_p_ols(x, y) -> tuple[float, float]:
    """Plain OLS t-test (v1.2), via scipy.stats.linregress so v1.2 results reproduce exactly."""
    res = stats.linregress(x, y)
    return float(res.slope), _p_from_t(float(res.slope), float(res.stderr), len(x) - 2)


def slope_p_prais_winsten(x, y) -> tuple[float, float]:
    """(a) Prais-Winsten AR(1) feasible GLS; phi from OLS residuals, clipped to [-0.95, 0.95]."""
    n = len(x)
    b0, e = _ols(x, y)
    den = float(e[:-1] @ e[:-1])
    phi = float(np.clip((e[1:] @ e[:-1]) / den, -0.95, 0.95)) if den > 0 else 0.0
    c = math.sqrt(1 - phi * phi)
    X = np.column_stack([np.ones(n), x]).astype(float)
    Xs = np.vstack([c * X[0], X[1:] - phi * X[:-1]])
    ys = np.r_[c * y[0], y[1:] - phi * y[:-1]]
    beta, *_ = np.linalg.lstsq(Xs, ys, rcond=None)
    r = ys - Xs @ beta
    s2 = float(r @ r) / (n - 2)
    cov = s2 * np.linalg.pinv(Xs.T @ Xs)
    return float(beta[1]), _p_from_t(float(beta[1]), math.sqrt(max(cov[1, 1], 0.0)), n - 2)


def slope_p_hac(x, y) -> tuple[float, float]:
    """(b) OLS slope with a Newey-West (Bartlett) standard error, lag max(1, floor(n^(1/3)))."""
    n = len(x)
    b, e = _ols(x, y)
    xc = x - x.mean()
    u = xc * e
    lag = max(1, int(math.floor(n ** (1 / 3))))
    s = float(u @ u)
    for l in range(1, lag + 1):
        s += 2 * (1 - l / (lag + 1)) * float(u[l:] @ u[:-l])
    se = math.sqrt(max(s, 0.0)) / float(xc @ xc)
    return b, _p_from_t(b, se, n - 2)


def slope_p_block_permutation(x, y, rng: np.random.Generator, n_perm: int = 999, block: int = 3) -> tuple[float, float]:
    """(c) Permute the order of consecutive blocks of ``block`` turns; one-sided p for a decline."""
    xc0 = x - x.mean()
    b = float(xc0 @ (y - y.mean())) / float(xc0 @ xc0)  # same arithmetic as the permuted slopes
    blocks = [np.arange(i, min(i + block, len(y))) for i in range(0, len(y), block)]
    xc = x - x.mean()
    denom = float(xc @ xc)
    count = 0
    for _ in range(n_perm):
        order = rng.permutation(len(blocks))
        yp = y[np.concatenate([blocks[k] for k in order])]
        if float(xc @ (yp - yp.mean())) / denom <= b + 1e-12:  # count ties (v0.7.1 fix, audit G1)
            count += 1
    return b, (1 + count) / (n_perm + 1)


SLOPE_METHODS = ("ols", "prais_winsten", "hac", "block_permutation")


@label_free
def vigilance_slope(turns: pd.DataFrame, params: Parameters, method: str | None = None) -> dict:
    """Slope of log(L_norm) on turn index, warm-up excluded, with a one-sided p for decline.

    ``metrics.slope_method`` selects the p-value: plain OLS (v1.2), or one of the three
    autocorrelation-robust methods pre-registered in v1.4 (R1).
    """
    post = turns[~turns["warmup"]]
    col = "log_l_norm" if params["metrics.slope_scale"] == "log" else "l_norm"
    if len(post) < 4:
        return {"slope": np.nan, "slope_p_decline": 1.0, "slope_n": len(post)}
    x = post["turn_index"].to_numpy(float)
    y = post[col].to_numpy(float)
    method = method or params["metrics.slope_method"]
    if method == "ols":
        b, p = slope_p_ols(x, y)
    elif method == "prais_winsten":
        b, p = slope_p_prais_winsten(x, y)
    elif method == "hac":
        b, p = slope_p_hac(x, y)
    elif method == "block_permutation":
        sid = post["session_id"].iloc[0] if "session_id" in post else "session"
        b, p = slope_p_block_permutation(x, y, session_seed(sid, 1), int(params["metrics.n_permutations"]),
                                         int(params["metrics.block_length"]))
    else:
        raise ValueError(f"unknown slope method {method}")
    return {"slope": float(b), "slope_p_decline": float(p), "slope_n": len(post)}


def entropy_rise_p(early_counts: np.ndarray, late_counts: np.ndarray, alpha: float, rng: np.random.Generator,
                   n_perm: int = 999) -> tuple[float, float, float]:
    """v1.4, R2: one-sided permutation p that smoothed entropy is higher in the late half.

    ``early_counts`` and ``late_counts`` are per-turn event-type count matrices (turns x types). Whole
    turns are permuted between the halves, keeping the half sizes."""
    rows = np.vstack([early_counts, late_counts]).astype(float)
    k = len(early_counts)
    if k == 0 or len(late_counts) == 0:
        return float("nan"), float("nan"), 1.0
    h_e, h_l = smoothed_entropy(rows[:k].sum(0), alpha), smoothed_entropy(rows[k:].sum(0), alpha)
    obs = h_l - h_e
    count = 0
    for _ in range(n_perm):
        perm = rng.permutation(len(rows))
        d = smoothed_entropy(rows[perm[k:]].sum(0), alpha) - smoothed_entropy(rows[perm[:k]].sum(0), alpha)
        if d >= obs - 1e-12:
            count += 1
    return h_e, h_l, (1 + count) / (n_perm + 1)


# --------------------------------------------------------------------------- session features
@label_free
def session_features(ds: Dataset, params: Parameters, turns: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per session with catch-rate posterior, vigilance slope and summary markers."""
    turns = turn_features(ds, params) if turns is None else turns
    outcomes = seeded_error_outcomes(ds)
    rows = []
    for sid, g in turns.groupby("session_id", sort=True):
        o = outcomes[outcomes.session_id == sid]
        if params["metrics.unresolved_errors"] == "exclude":
            o = resolved(o)
        row = {"session_id": sid, "n_turns": len(g)}
        row.update(catch_rate_posterior(list(o.caught), list(o.severity), params))
        row.update(vigilance_slope(g, params))
        row["median_l_norm"] = float(g.loc[~g.warmup, "l_norm"].median())
        row["mean_window_entropy"] = float(g["window_entropy"].mean())
        row["median_edit_ratio"] = float(g["edit_ratio"].median())
        rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- 6.6 alignment
@label_free
def psychometric_alignment(session_feats: pd.DataFrame, sessions: pd.DataFrame,
                           markers: tuple[str, ...] = ("slope", "ecr_mean", "mean_window_entropy", "median_edit_ratio", "median_l_norm"),
                           scales: tuple[str, ...] = ("nasa_tlx_mental", "nasa_tlx_frustration", "trust_score"),
                           confidence: float = 0.95) -> pd.DataFrame:
    """Spearman rho between session markers and post-session scales, with a Fisher-z interval."""
    m = session_feats.merge(sessions, on="session_id")
    z_crit = stats.norm.ppf(0.5 + confidence / 2.0)
    rows = []
    for mk in markers:
        for sc in scales:
            d = m[[mk, sc]].dropna()
            n = len(d)
            if n < 4:
                continue
            rho, p = stats.spearmanr(d[mk], d[sc])
            se = 1.06 / math.sqrt(n - 3)  # Fieller et al. (1957) variance for Spearman
            zr = math.atanh(max(min(rho, 0.999999), -0.999999))
            rows.append({"marker": mk, "scale": sc, "rho": float(rho), "p_value": float(p),
                         "ci_lo": math.tanh(zr - z_crit * se), "ci_hi": math.tanh(zr + z_crit * se), "n": n})
    return pd.DataFrame(rows)
