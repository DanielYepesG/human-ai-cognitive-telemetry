"""Hybrid detection, FDR control and convergent-evidence alerts (brief Sections 7 and 9).

Unsupervised by default: the cohort reference is built from all sessions with a two-pass
robust trim, and rate references are medians over sessions. A calibration-set reference
(``reference_sessions``) exists only for the evaluation module's upper-bound comparison.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from .cognitive_metrics import CRITICAL_TYPES, catch_rate_posterior, entropy_rise_p, resolved, session_seed, micro_event_counts, seeded_error_outcomes, smoothed_entropy, turn_features, vigilance_slope
from .io_schema import Dataset, Parameters, label_free

ALERTS = ("OVERLOAD_FATIGUE", "AUTOMATION_BIAS_RISK", "UNDER_RELIANCE_FRICTION", "PROMPT_THRASHING_LOOP")
TEST_FOR_ALERT = {
    "OVERLOAD_FATIGUE": "vigilance_decline",
    "AUTOMATION_BIAS_RISK": "rubber_stamp_excess",
    "UNDER_RELIANCE_FRICTION": "rewrite_excess",
    "PROMPT_THRASHING_LOOP": "thrash_excess",
}
MAD_TO_SIGMA = 1.4826


# --------------------------------------------------------------------------- multiple testing
def fdr_control(p_values, method: str = "BH", q: float = 0.10) -> tuple[np.ndarray, np.ndarray]:
    """Benjamini-Hochberg (or Benjamini-Yekutieli) step-up. Returns (reject, adjusted p)."""
    p = np.asarray(p_values, dtype=float)
    m = p.size
    if m == 0:
        return np.zeros(0, bool), np.zeros(0)
    c_m = 1.0 if method == "BH" else float(np.sum(1.0 / np.arange(1, m + 1)))
    if method not in ("BH", "BY"):
        raise ValueError(f"unknown FDR method {method}")
    order = np.argsort(p)
    ranked = p[order] * m * c_m / np.arange(1, m + 1)
    adj_sorted = np.minimum.accumulate(ranked[::-1])[::-1].clip(max=1.0)
    adj = np.empty(m)
    adj[order] = adj_sorted
    return adj <= q, adj


# --------------------------------------------------------------------------- cohort reference
@label_free
def cohort_reference(turns: pd.DataFrame, params: Parameters,
                     reference_sessions: list[str] | None = None) -> pd.DataFrame:
    """Per interaction type: median and robust sigma of log(L_norm), two-pass trimmed (brief 7)."""
    post = turns[~turns["warmup"]]
    if reference_sessions is not None:
        post = post[post["session_id"].isin(reference_sessions)]
    trim = params["detection.cohort_trim_z"]
    rows = []
    for itype, g in post.groupby("interaction_type"):
        x = g["log_l_norm"].to_numpy(float)
        med, sig = _robust(x)
        if reference_sessions is None:
            keep = np.abs((x - med) / sig) <= trim
            med, sig = _robust(x[keep])
        rows.append({"interaction_type": itype, "median": med, "sigma": sig, "n": len(x)})
    return pd.DataFrame(rows).set_index("interaction_type")


def _robust(x: np.ndarray) -> tuple[float, float]:
    med = float(np.median(x))
    sig = float(np.median(np.abs(x - med)) * MAD_TO_SIGMA)
    if sig <= 0:
        sig = float(np.std(x)) or 1.0
    return med, sig


def robust_z(turns: pd.DataFrame, ref: pd.DataFrame) -> pd.Series:
    med = turns["interaction_type"].map(ref["median"])
    sig = turns["interaction_type"].map(ref["sigma"])
    return (turns["log_l_norm"] - med) / sig


# --------------------------------------------------------------------------- drift charts
def drift_signal(z: np.ndarray, turn_index: np.ndarray, params: Parameters) -> int | None:
    """First turn where a one-sided (downward) EWMA or CUSUM chart on z signals, else None."""
    b = int(params["detection.ewma_baseline_turns"])
    if len(z) <= b:
        return None
    mu0 = float(np.median(z[:b]))
    if params["detection.drift_method"] == "cusum":
        k, h, s = params["detection.cusum_k"], params["detection.cusum_h"], 0.0
        for i in range(b, len(z)):
            s = max(0.0, s + (mu0 - z[i]) - k)
            if s > h:
                return int(turn_index[i])
        return None
    lam, width = params["detection.ewma_lambda"], params["detection.ewma_L"]
    lcl = mu0 - width * np.sqrt(lam / (2.0 - lam))
    ew = mu0
    for i in range(b, len(z)):
        ew = lam * z[i] + (1.0 - lam) * ew
        if ew < lcl:
            return int(turn_index[i])
    return None


# --------------------------------------------------------------------------- thrashing
@label_free
def thrash_runs(g: pd.DataFrame, params: Parameters) -> tuple[np.ndarray, int]:
    """Flag turns in reformulation loops. Returns (in_loop flags, longest qualifying run).

    A candidate turn is regenerate+reject, or edit_ratio above the threshold. A run of
    edit-based candidates whose edit ratio falls monotonically and ends in accept is
    convergent refinement and is not a loop (decision 5A).
    """
    thr = params["detection.thrashing_edit_ratio"]
    min_run = int(params["detection.thrashing_min_run"])
    cand = (((g["n_regenerate"] > 0) & (g["terminal"] == "reject")) | (g["edit_ratio"] > thr)).to_numpy()
    er = g["edit_ratio"].to_numpy()
    term = g["terminal"].to_numpy()
    in_loop = np.zeros(len(g), bool)
    longest = 0
    i = 0
    while i < len(cand):
        if not cand[i]:
            i += 1
            continue
        j = i
        while j + 1 < len(cand) and cand[j + 1]:
            j += 1
        seg = slice(i, j + 1)
        ratios = er[seg]
        convergent = (j > i and bool(np.all(ratios > thr)) and bool(np.all(np.diff(ratios) < 0))
                      and term[j] == "accept")
        if not convergent and (j - i + 1) >= min_run:
            in_loop[seg] = True
            longest = max(longest, j - i + 1)
        i = j + 1
    return in_loop, longest


# --------------------------------------------------------------------------- detection
@dataclass
class DetectionResult:
    turns: pd.DataFrame       # turn features + cohort z + loop flag
    tests: pd.DataFrame       # one row per (session, test) with p, adjusted p and FDR decision
    alerts: pd.DataFrame      # one row per fired alert with evidence
    sessions: pd.DataFrame    # per-session summary, operational metrics


def _rate_reference(rates: pd.Series, floor: float) -> float:
    return max(floor, float(rates.median())) if len(rates) else floor


@label_free
def detect(ds: Dataset, params: Parameters, turns: pd.DataFrame | None = None,
           reference_sessions: list[str] | None = None) -> DetectionResult:
    params = params.analysis_view()  # the simulator's ground truth never reaches detection
    turns = turn_features(ds, params) if turns is None else turns.copy()
    turns = turns.sort_values(["session_id", "turn_index"]).reset_index(drop=True)
    ref = cohort_reference(turns, params, reference_sessions)
    turns["z_l_norm"] = robust_z(turns, ref)
    z_rs = params["detection.rubber_stamp_z"]
    floor_l = params["detection.plausible_floor_lnorm"]
    thr_ur = params["detection.under_reliance_edit_ratio"]
    floor = params["detection.min_reference_rate"]
    alpha_s = params["detection.support_alpha"]

    turns["in_thrash_loop"] = False
    longest = {}
    for sid, g in turns.groupby("session_id", sort=False):
        flags, longest[sid] = thrash_runs(g, params)
        turns.loc[g.index, "in_thrash_loop"] = flags
    cand = ((turns["n_regenerate"] > 0) & (turns["terminal"] == "reject")) | (turns["edit_ratio"] > params["detection.thrashing_edit_ratio"])
    turns["thrash_candidate"] = cand
    floor_col = "l_read" if params["detection.plausible_floor_basis"] == "unweighted_read" else "l_norm"
    turns["fast_turn"] = (turns.interaction_type.isin(CRITICAL_TYPES) & (turns.z_l_norm < -z_rs)
                          & (turns[floor_col] < floor_l))

    post = turns[~turns["warmup"]]
    crit = post[post.interaction_type.isin(CRITICAL_TYPES)]
    clean = post[post.n_errors == 0]
    rs_rate = crit.fast_turn.groupby(crit.session_id).mean()
    ur_rate = (clean.edit_ratio > thr_ur).groupby(clean.session_id).mean()
    th_rate = turns.loc[~turns.warmup, "thrash_candidate"].groupby(post.session_id).mean()
    p0 = {"rs": _rate_reference(rs_rate, floor), "ur": _rate_reference(ur_rate, floor), "th": _rate_reference(th_rate, floor)}

    counts = micro_event_counts(ds, params)
    outcomes = seeded_error_outcomes(ds)
    alpha_d = params["metrics.dirichlet_alpha"]
    test_rows, alert_rows, sess_rows = [], [], []
    for sid, g in turns.groupby("session_id", sort=True):
        gp = g[~g.warmup]
        half = len(gp) // 2
        early, late = gp.iloc[:half], gp.iloc[half:]
        vig = vigilance_slope(g, params)

        rows_early = counts.loc[[(sid, t) for t in early.turn_index]].to_numpy()
        rows_late = counts.loc[[(sid, t) for t in late.turn_index]].to_numpy()
        if params["metrics.entropy_test"] == "turn_permutation":  # v1.4, R2
            h_early, h_late, p_ent = entropy_rise_p(rows_early, rows_late, alpha_d, session_seed(sid, 2),
                                                    int(params["metrics.n_permutations"]))
        else:  # v1.2: event-level chi-square, direction-gated
            h_early, h_late = smoothed_entropy(rows_early.sum(0), alpha_d), smoothed_entropy(rows_late.sum(0), alpha_d)
            p_ent = _mix_change_p(rows_early.sum(0), rows_late.sum(0)) if h_late > h_early else 1.0

        o = resolved(outcomes[outcomes.session_id == sid]) if params["metrics.unresolved_errors"] == "exclude" \
            else outcomes[outcomes.session_id == sid]
        oe, ol = o[o.turn_index.isin(early.turn_index)], o[o.turn_index.isin(late.turn_index)]
        table = [[int(oe.caught.sum()), int((~oe.caught).sum())], [int(ol.caught.sum()), int((~ol.caught).sum())]]
        p_catch = float(stats.fisher_exact(table, alternative="greater")[1]) if len(oe) and len(ol) else 1.0

        gc = gp[gp.interaction_type.isin(CRITICAL_TYPES)]
        k_rs = int(gc.fast_turn.sum())
        p_rs = _binom_greater(k_rs, len(gc), p0["rs"])
        gn = gp[gp.n_errors == 0]
        k_ur = int((gn.edit_ratio > thr_ur).sum())
        p_ur = _binom_greater(k_ur, len(gn), p0["ur"])
        k_th = int(gp.thrash_candidate.sum())
        p_th = _binom_greater(k_th, len(gp), p0["th"])

        family = {
            "vigilance_decline": vig["slope_p_decline"],
            "entropy_rise": p_ent,
            "catch_rate_decline": p_catch,
            "rubber_stamp_excess": p_rs,
            "rewrite_excess": p_ur,
            "thrash_excess": p_th,
        }
        reject, adj = fdr_control(list(family.values()), params["detection.fdr_method"], params["detection.fdr_q"])
        survives = dict(zip(family, reject))
        for (name, p), r, a in zip(family.items(), reject, adj):
            test_rows.append({"session_id": sid, "test": name, "p_value": float(p), "p_adjusted": float(a), "survives_fdr": bool(r)})

        z = gp["z_l_norm"].to_numpy(float)
        drift_turn = drift_signal(z, gp["turn_index"].to_numpy(), params)
        ab_turns = gp[gp.fast_turn & gp.missed_severity.isin(["medium", "critical"])]
        median_z_clean = float(gn["z_l_norm"].median()) if len(gn) else np.nan
        zc = gn["z_l_norm"].dropna().to_numpy(float)
        p_clean = float(stats.wilcoxon(zc, alternative="greater").pvalue) if len(zc) >= 5 and np.any(zc != 0) else 1.0
        fast_ids = set(gc.loc[gc.fast_turn, "turn_index"])
        of = o[o.turn_index.isin(fast_ids)]
        fast_catch = catch_rate_posterior(list(of.caught), list(of.severity), params)["ecr_mean"]
        overload_fires = survives["vigilance_decline"] and (p_ent < alpha_s or p_catch < alpha_s)
        boundary = drift_turn if drift_turn is not None else (int(late.turn_index.min()) if len(late) else 0)
        early_ab = ab_turns[ab_turns.turn_index < boundary]
        ab_core = (survives["rubber_stamp_excess"] and len(ab_turns) > 0
                   and fast_catch < params["detection.ab_fast_catch_max"])
        complacency = bool(ab_core and overload_fires and len(early_ab) == 0)

        fired = {
            "OVERLOAD_FATIGUE": overload_fires,
            "AUTOMATION_BIAS_RISK": ab_core and not complacency,
            "UNDER_RELIANCE_FRICTION": survives["rewrite_excess"] and p_clean < alpha_s,
            "PROMPT_THRASHING_LOOP": survives["thrash_excess"] and longest[sid] >= int(params["detection.thrashing_min_run"]),
        }
        evidence = {
            "OVERLOAD_FATIGUE": [
                {"metric": "vigilance_slope_log_l_norm", "value": vig["slope"], "turn_index": None},
                {"metric": "drift_signal_turn", "value": drift_turn, "turn_index": drift_turn},
                {"metric": "window_entropy_early", "value": h_early, "turn_index": None},
                {"metric": "window_entropy_late", "value": h_late, "turn_index": None},
                {"metric": "catch_table_early_late", "value": table, "turn_index": None},
            ] + ([{"metric": "fatigue_complacency_missed_turn", "value": float(r.l_norm), "turn_index": int(r.turn_index),
                   "missed_severity": r.missed_severity} for r in ab_turns.itertuples()] if complacency else []) + [{"metric": "z_l_norm", "value": float(r.z_l_norm), "turn_index": int(r.turn_index)}
                 for r in gp.itertuples()
                 if r.turn_index >= (drift_turn if drift_turn is not None else late.turn_index.min()) and r.z_l_norm < -1.0],
            "AUTOMATION_BIAS_RISK": [
                {"metric": "rubber_stamp_turns", "value": k_rs, "turn_index": None},
                {"metric": "critical_turns", "value": int(len(gc)), "turn_index": None},
                {"metric": "fast_turn_catch_rate_mean", "value": float(fast_catch), "turn_index": None},
            ] + [{"metric": "missed_error_fast_turn", "value": float(r.l_norm), "turn_index": int(r.turn_index),
                  "missed_severity": r.missed_severity} for r in ab_turns.itertuples()
            ] + [{"metric": "rubber_stamp_turn", "value": float(r.l_norm), "turn_index": int(r.turn_index)}
                 for r in gc[gc.fast_turn].itertuples() if r.turn_index not in set(ab_turns.turn_index)],
            "UNDER_RELIANCE_FRICTION": [
                {"metric": "rewrite_turns", "value": k_ur, "turn_index": None},
                {"metric": "median_z_l_norm_clean_turns", "value": median_z_clean, "turn_index": None},
                {"metric": "wilcoxon_p_clean_latency_elevated", "value": p_clean, "turn_index": None},
            ] + [{"metric": "edit_ratio", "value": float(r.edit_ratio), "turn_index": int(r.turn_index)}
                 for r in gn[gn.edit_ratio > thr_ur].itertuples()],
            "PROMPT_THRASHING_LOOP": [
                {"metric": "longest_loop_turns", "value": longest[sid], "turn_index": None},
            ] + [{"metric": "loop_turn", "value": 1, "turn_index": int(t)} for t in g.loc[g.in_thrash_loop, "turn_index"]],
        }
        for alert in ALERTS:
            if fired[alert]:
                test = TEST_FOR_ALERT[alert]
                alert_rows.append({
                    "session_id": sid, "alert": alert, "primary_test": test,
                    "p_adjusted": float(adj[list(family).index(test)]),
                    "sub_flag": "fatigue_complacency" if (alert == "OVERLOAD_FATIGUE" and complacency) else "",
                    "evidence": evidence[alert],
                })

        e = ds.events[ds.events.session_id == sid]
        duration = (e.timestamp_ms.max() - e.timestamp_ms.min()) / 1000.0
        tokens = (g.input_tokens + g.output_tokens)
        sess_rows.append({
            "session_id": sid, "n_turns": len(g), "slope": vig["slope"], "drift_signal_turn": drift_turn,
            "entropy_early": h_early, "entropy_late": h_late, "longest_loop": longest[sid],
            "median_z_clean": median_z_clean, "p_clean_latency": p_clean, "fast_turn_catch": float(fast_catch),
            "fatigue_complacency": complacency, "n_alerts": int(sum(fired.values())),
            "wasted_token_ratio": float(tokens[g.in_thrash_loop].sum() / tokens.sum()),
            "session_duration_sec": float(duration),
            "verification_time_sec": float(g.t_verify_sec.sum()),
        })

    sess = pd.DataFrame(sess_rows).merge(ds.sessions[["session_id", "reference_time_sec", "task_completed_flag"]], on="session_id")
    sess["net_time_saved_sec"] = sess["reference_time_sec"] - sess["session_duration_sec"]
    sess["verification_overhead"] = sess["verification_time_sec"] / sess["session_duration_sec"]
    alerts = pd.DataFrame(alert_rows, columns=["session_id", "alert", "primary_test", "p_adjusted", "sub_flag", "evidence"])
    return DetectionResult(turns=turns, tests=pd.DataFrame(test_rows), alerts=alerts, sessions=sess)


def abandonment_by_alert(result: DetectionResult) -> pd.DataFrame:
    """Task abandonment rate among sessions with each alert, and among sessions with none."""
    s = result.sessions.set_index("session_id")
    rows = []
    for alert in ALERTS:
        ids = result.alerts.loc[result.alerts.alert == alert, "session_id"].unique()
        sub = s.loc[s.index.isin(ids)]
        rows.append({"group": alert, "n_sessions": len(sub),
                     "abandonment_rate": float((~sub.task_completed_flag.astype(bool)).mean()) if len(sub) else np.nan})
    none = s[s.n_alerts == 0]
    rows.append({"group": "NO_ALERT", "n_sessions": len(none),
                 "abandonment_rate": float((~none.task_completed_flag.astype(bool)).mean()) if len(none) else np.nan})
    return pd.DataFrame(rows)


def _binom_greater(k: int, n: int, p0: float) -> float:
    if n == 0:
        return 1.0
    return float(stats.binomtest(k, n, p0, alternative="greater").pvalue)


def _mix_change_p(a: np.ndarray, b: np.ndarray) -> float:
    """Chi-square test that the event-type mix differs between two blocks of turns."""
    table = np.vstack([a, b])
    table = table[:, table.sum(axis=0) > 0]
    if table.shape[1] < 2 or (table.sum(axis=1) == 0).any():
        return 1.0
    return float(stats.chi2_contingency(table, correction=False)[1])
