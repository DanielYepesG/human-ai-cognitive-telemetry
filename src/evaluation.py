"""Validation by parameter recovery (brief v1.2, Sections 11-11.4). The only module that reads labels.

``run_evaluation`` follows the pre-registered protocol:

1. **Selection** of ``detection.rubber_stamp_z`` on five calibration cohorts (seeds 101-105):
   highest mean AUTOMATION_BIAS_RISK detection with mean false alarms on calibrated sessions
   <= 5% and mean misattribution to any other archetype (decoys included) <= 5%; ties go to
   the larger value; if nothing is feasible, the most conservative value is used and the
   failure is reported.
2. **Held-out cohort** (seed 202), opened once: confusion with Wilson intervals, decoy
   imitation rates, AUC with bootstrap intervals, PPV at assumed prevalences and alert burden
   (Strategy A), floor and ceiling baselines with bootstrap intervals (Strategy B), the
   detection-criterion robustness band, and a verdict for every pre-registered criterion.
3. **Recovery contour** with calibrated and decoy background sessions.
4. **Sensitivity** of each analysis parameter at -30% and +30%.

Synthetic data only: the numbers describe recovery of the simulator's assumptions.
"""
from __future__ import annotations

import json
import math
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from .anomaly_detector import ALERTS, TEST_FOR_ALERT, detect
from .cognitive_metrics import turn_features
from .io_schema import DECOYS, Dataset, Parameters, load_dataset, load_labels
from .telemetry_simulator import SessionSpec, simulate_cohort, simulate_specs, write_dataset

POSITIVE = {
    "OVERLOAD_FATIGUE": "overload",
    "AUTOMATION_BIAS_RISK": "automation_bias",
    "UNDER_RELIANCE_FRICTION": "under_reliance",
    "PROMPT_THRASHING_LOOP": "overload",
}
IMITATOR = {alert: decoy for decoy, alert in DECOYS.items()}
CALIBRATION_SEEDS = (101, 102, 103, 104, 105)
HOLDOUT_SEED = 202
RS_GRID = (1.0, 1.25, 1.5, 1.75, 2.0, 2.5)
PREVALENCES = (0.05, 0.10, 0.20)
DETECTION_BAND = (0.40, 0.50, 0.60, 0.70)
CRITERIA = {
    "fpr_any_calibrated_max": 0.10,
    "decoy_imitation_max": 0.15,
    "detection_min": 0.40,
    "detection_screening_grade": 0.70,
    "contour_zero_effect_fpr_max": 0.05,
    "ppv_at_10pct_min": 0.50,
    "alert_burden_no_affected_max_per_100": 10.0,
}
SENSITIVITY_KEYS = (
    "latency.reading_rate_wps", "latency.tokens_per_word", "latency.t_motor_sec", "latency.verify_factor",
    "latency.w_interaction", "latency.w_structure",
    "detection.rubber_stamp_z", "detection.plausible_floor_lnorm", "detection.ab_fast_catch_max",
    "detection.cohort_trim_z", "detection.under_reliance_edit_ratio", "detection.thrashing_edit_ratio",
    "detection.fdr_q", "detection.support_alpha",
)
BOOT = 1000


# --------------------------------------------------------------------------- statistics helpers
def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """95% Wilson score interval for k successes in n trials."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, centre - half), min(1.0, centre + half))


def ppv(sens: float, spec: float, prevalence: float) -> float:
    tp, fp = sens * prevalence, (1 - spec) * (1 - prevalence)
    return float(tp / (tp + fp)) if tp + fp > 0 else float("nan")


def auc_score(pos: np.ndarray, neg: np.ndarray) -> float:
    """Probability that a random positive outscores a random negative (ties count half)."""
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    u = stats.mannwhitneyu(pos, neg, alternative="greater").statistic
    return float(u / (len(pos) * len(neg)))


# --------------------------------------------------------------------------- io helpers
def materialize(data, directory: Path) -> tuple[Dataset, pd.DataFrame]:
    write_dataset(data, directory)
    return load_dataset(directory), load_labels(directory, purpose="evaluation")


def cohort(n_sessions: int, seed: int, params: Parameters, workdir: Path) -> tuple[Dataset, pd.DataFrame]:
    return materialize(simulate_cohort(n_sessions, seed, params), workdir / f"cohort_{seed}")


# --------------------------------------------------------------------------- scoring
def flags(alerts: pd.DataFrame, labels: pd.DataFrame, alert: str) -> pd.Series:
    """Boolean per session (labels order): did the session receive this alert?"""
    ids = set(alerts.loc[alerts.alert == alert, "session_id"])
    return labels.session_id.isin(ids)


def alert_rates(alerts: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    """Long table: archetype x alert with rate, count and Wilson interval."""
    rows = []
    for arch, g in labels.groupby("archetype"):
        for alert in list(ALERTS) + ["ANY_ALERT"]:
            ids = set(alerts.session_id) if alert == "ANY_ALERT" else set(alerts.loc[alerts.alert == alert, "session_id"])
            k, n = int(g.session_id.isin(ids).sum()), len(g)
            lo, hi = wilson(k, n)
            rows.append({"archetype": arch, "alert": alert, "rate": k / n, "k": k, "n": n, "ci_lo": lo, "ci_hi": hi})
    return pd.DataFrame(rows)


def operating_point(alerts: pd.DataFrame, labels: pd.DataFrame, alert: str,
                    negatives: tuple[str, ...] | None = ("calibrated",)) -> dict:
    """TPR on the alert's target archetype and FPR on the given negatives (None = all non-targets)."""
    f = flags(alerts, labels, alert)
    pos = labels.archetype == POSITIVE[alert]
    neg = ~pos if negatives is None else labels.archetype.isin(negatives)
    tpr = float(f[pos].mean()) if pos.any() else float("nan")
    fpr = float(f[neg].mean()) if neg.any() else float("nan")
    return {"alert": alert, "tpr": tpr, "fpr": fpr, "youden_j": tpr - fpr, "n_pos": int(pos.sum()), "n_neg": int(neg.sum())}


def roc_by_alert(tests: pd.DataFrame, labels: pd.DataFrame, boot: int = BOOT, seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """ROC of each alert's primary-test score (-log10 adjusted p): target archetype vs all non-targets."""
    rng = np.random.default_rng(seed)
    curves, aucs = [], []
    for alert in ALERTS:
        t = tests[tests.test == TEST_FOR_ALERT[alert]].merge(labels[["session_id", "archetype"]], on="session_id")
        y = (t.archetype == POSITIVE[alert]).to_numpy()
        score = -np.log10(t.p_adjusted.clip(lower=1e-300)).to_numpy()
        if y.all() or (~y).all():
            continue
        pos, neg = score[y], score[~y]
        bs = [auc_score(rng.choice(pos, len(pos)), rng.choice(neg, len(neg))) for _ in range(boot)]
        aucs.append({"alert": alert, "auc": auc_score(pos, neg), "ci_lo": float(np.percentile(bs, 2.5)),
                     "ci_hi": float(np.percentile(bs, 97.5)), "n_pos": int(y.sum()), "n_neg": int((~y).sum())})
        for thr in np.unique(np.r_[np.inf, score, -np.inf])[::-1]:
            curves.append({"alert": alert, "threshold": float(thr),
                           "tpr": float((pos >= thr).mean()), "fpr": float((neg >= thr).mean())})
    return pd.DataFrame(curves), pd.DataFrame(aucs)


def delivered_alerts(alerts: pd.DataFrame, min_turns: int = 2) -> pd.DataFrame:
    """Alerts the advisor would actually deliver: those citing at least ``min_turns`` distinct turns
    (the anti-apophenia rule). Added after the v0.5.0 audit (finding F5)."""
    if alerts.empty:
        return alerts
    keep = [len({e["turn_index"] for e in ev if e.get("turn_index") is not None}) >= min_turns for ev in alerts.evidence]
    return alerts[keep]


# --------------------------------------------------------------------------- 1. selection
def _selection_job(args) -> list[dict]:
    seed, n_sessions, registry, grid = args
    params = Parameters(registry)
    with tempfile.TemporaryDirectory() as tmp:
        ds, labels = cohort(n_sessions, seed, params, Path(tmp))
        turns = turn_features(ds, params)
        rows = []
        for value in grid:
            res = detect(ds, params.with_override("detection.rubber_stamp_z", value), turns=turns)
            op = operating_point(res.alerts, labels, "AUTOMATION_BIAS_RISK")
            mis = operating_point(res.alerts, labels, "AUTOMATION_BIAS_RISK", negatives=None)
            others = labels.archetype != "automation_bias"
            f = flags(res.alerts, labels, "AUTOMATION_BIAS_RISK")
            rows.append({"seed": seed, "value": value, "tpr": op["tpr"], "fpr_calibrated": op["fpr"],
                         "misattribution": float(f[others & (labels.archetype != "calibrated")].mean()),
                         "fpr_all_non_target": mis["fpr"]})
        return rows


def choose(table: pd.DataFrame, fpr_max: float = 0.05, mis_max: float = 0.05) -> tuple[float, bool]:
    """Pre-registered rule on a (mean) table with columns value, tpr, fpr_calibrated, misattribution."""
    ok = table[(table.fpr_calibrated <= fpr_max) & (table.misattribution <= mis_max)]
    if ok.empty:
        return float(table.value.max()), False
    best = ok[ok.tpr == ok.tpr.max()]
    return float(best.value.max()), True


def select_rubber_stamp_z(params: Parameters, seeds=CALIBRATION_SEEDS, grid=RS_GRID, n_sessions: int = 300,
                          workers: int = 2) -> tuple[float, bool, pd.DataFrame, pd.DataFrame]:
    jobs = [(s, n_sessions, params._registry, grid) for s in seeds]
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            rows = [r for chunk in ex.map(_selection_job, jobs) for r in chunk]
    else:
        rows = [r for j in jobs for r in _selection_job(j)]
    per_seed = pd.DataFrame(rows)
    mean = per_seed.groupby("value", as_index=False)[["tpr", "fpr_calibrated", "misattribution", "fpr_all_non_target"]].mean()
    chosen, feasible = choose(mean)
    stability = pd.DataFrame([{"seed": s, "chosen": choose(g)[0], "feasible": choose(g)[1]}
                              for s, g in per_seed.groupby("seed")])
    return chosen, feasible, mean, per_seed.merge(stability, on="seed")


# --------------------------------------------------------------------------- 2. strategies
def strategy_a(alerts: pd.DataFrame, labels: pd.DataFrame, boot: int = BOOT, seed: int = 2) -> pd.DataFrame:
    """PPV at assumed prevalences (specificity over all non-target sessions) and alert burden, each with a
    95% bootstrap interval over sessions (intervals added after the v0.5.0 audit, finding F12)."""
    rng = np.random.default_rng(seed)
    no_affected = labels.archetype.isin(["calibrated", *DECOYS]).to_numpy()
    n_alerts_by_session = labels.session_id.map(alerts.session_id.value_counts()).fillna(0).to_numpy()
    rows = []
    for alert in ALERTS:
        f = flags(alerts, labels, alert).to_numpy()
        y = (labels.archetype == POSITIVE[alert]).to_numpy()

        def stats_for(idx):
            ff, yy = f[idx], y[idx]
            sens = ff[yy].mean() if yy.any() else np.nan
            spec = 1 - ff[~yy].mean() if (~yy).any() else np.nan
            return sens, spec

        sens, spec = stats_for(np.arange(len(f)))
        row = {"alert": alert, "sensitivity": sens, "specificity": spec}
        boots = [stats_for(rng.integers(0, len(f), len(f))) for _ in range(boot)]
        for prev in PREVALENCES:
            name = f"ppv_at_{int(prev * 100)}pct"
            row[name] = ppv(sens, spec, prev)
            vals = [ppv(a, b, prev) for a, b in boots]
            row[name + "_lo"] = float(np.nanpercentile(vals, 2.5))
            row[name + "_hi"] = float(np.nanpercentile(vals, 97.5))
        rows.append(row)
    out = pd.DataFrame(rows)
    burden = 100.0 * n_alerts_by_session[no_affected].sum() / max(1, int(no_affected.sum()))
    idx = np.flatnonzero(no_affected)
    bb = [100.0 * n_alerts_by_session[rng.choice(idx, len(idx))].mean() for _ in range(boot)]
    out.attrs["alert_burden_per_100_no_affected"] = burden
    out.attrs["alert_burden_ci"] = (float(np.percentile(bb, 2.5)), float(np.percentile(bb, 97.5)))
    return out


def strategy_b(rule: pd.DataFrame, ceiling: pd.DataFrame, tests: pd.DataFrame, labels: pd.DataFrame,
               boot: int = BOOT, seed: int = 1) -> pd.DataFrame:
    """Youden J (target vs all non-targets) of rule, single-feature floor and healthy-reference ceiling."""
    rng = np.random.default_rng(seed)
    is_floor = tests[tests.survives_fdr]
    rows = []
    for alert in ALERTS:
        y = (labels.archetype == POSITIVE[alert]).to_numpy()
        f_rule = flags(rule, labels, alert).to_numpy()
        f_ceil = flags(ceiling, labels, alert).to_numpy()
        floor_ids = set(is_floor.loc[is_floor.test == TEST_FOR_ALERT[alert], "session_id"])
        f_floor = labels.session_id.isin(floor_ids).to_numpy()

        def j(f, yy):
            return f[yy].mean() - f[~yy].mean() if yy.any() and (~yy).any() else float("nan")

        idx = np.arange(len(y))
        bj = {"rule": [], "floor": [], "ceiling": [], "diff": []}
        for _ in range(boot):
            b = rng.choice(idx, len(idx))
            jr, jf, jc = j(f_rule[b], y[b]), j(f_floor[b], y[b]), j(f_ceil[b], y[b])
            bj["rule"].append(jr), bj["floor"].append(jf), bj["ceiling"].append(jc), bj["diff"].append(jr - jf)
        ci = {k: (float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))) for k, v in bj.items()}
        jr, jf, jc = j(f_rule, y), j(f_floor, y), j(f_ceil, y)
        gap = (jr - jf) / (jc - jf) if (jc - jf) > 1e-12 else float("nan")  # undefined when ceiling <= floor
        rows.append({"alert": alert, "j_rule": jr, "j_rule_lo": ci["rule"][0], "j_rule_hi": ci["rule"][1],
                     "j_floor": jf, "j_floor_lo": ci["floor"][0], "j_floor_hi": ci["floor"][1],
                     "j_ceiling": jc, "j_ceiling_lo": ci["ceiling"][0], "j_ceiling_hi": ci["ceiling"][1],
                     "diff": jr - jf, "diff_lo": ci["diff"][0], "diff_hi": ci["diff"][1],
                     "gap_closed": gap})
    return pd.DataFrame(rows)


def floor_vs_rule_by_archetype(rule: pd.DataFrame, tests: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    """EXPLORATORY (post hoc, not pre-registered): alert rate of the single-feature floor and of the
    rule for every archetype, so the specificity a convergent rule buys against each decoy is visible
    even when a pooled Youden J dilutes it."""
    rows = []
    for alert in ALERTS:
        floor_ids = set(tests.loc[(tests.test == TEST_FOR_ALERT[alert]) & tests.survives_fdr, "session_id"])
        rule_ids = set(rule.loc[rule.alert == alert, "session_id"])
        for arch, g in labels.groupby("archetype"):
            rows.append({"alert": alert, "archetype": arch, "n": len(g),
                         "floor_rate": float(g.session_id.isin(floor_ids).mean()),
                         "rule_rate": float(g.session_id.isin(rule_ids).mean())})
    return pd.DataFrame(rows)


def imitator_crossover(table: pd.DataFrame, step: float = 0.005) -> pd.DataFrame:
    """EXPLORATORY (post hoc): from ``floor_vs_rule_by_archetype`` output, the smallest share of the
    imitating decoy among negative sessions at which the rule's Youden J exceeds the floor's.
    Other negatives keep their observed proportions. NaN means the rule never wins."""
    rows = []
    for alert, g in table.groupby("alert"):
        g = g.set_index("archetype")
        target, decoy = POSITIVE[alert], IMITATOR[alert]
        others = [x for x in g.index if x not in (target, decoy)]
        if target not in g.index or decoy not in g.index or not others:
            rows.append({"alert": alert, "imitator": decoy, "crossover_share": float("nan"), "tpr_floor": float("nan"),
                         "tpr_rule": float("nan"), "imitator_floor": float("nan"), "imitator_rule": float("nan")})
            continue
        w = g.loc[others, "n"] / g.loc[others, "n"].sum()

        def j(col: str, share: float) -> float:
            return g.loc[target, col] - (share * g.loc[decoy, col] + (1 - share) * float((w * g.loc[others, col]).sum()))

        cross = next((float(s) for s in np.arange(0, 1 + 1e-9, step) if j("rule_rate", s) > j("floor_rate", s)), float("nan"))
        rows.append({"alert": alert, "imitator": decoy, "crossover_share": cross,
                     "tpr_floor": float(g.loc[target, "floor_rate"]), "tpr_rule": float(g.loc[target, "rule_rate"]),
                     "imitator_floor": float(g.loc[decoy, "floor_rate"]), "imitator_rule": float(g.loc[decoy, "rule_rate"])})
    return pd.DataFrame(rows)


def imitator_crossover_interval(rule: pd.DataFrame, tests: pd.DataFrame, labels: pd.DataFrame,
                               boot: int = BOOT, seed: int = 3) -> pd.DataFrame:
    """EXPLORATORY: bootstrap the crossover share by resampling sessions (added after the v0.5.0 audit,
    finding F10). 'never' counts how often the rule does not win at any share."""
    rng = np.random.default_rng(seed)
    point = imitator_crossover(floor_vs_rule_by_archetype(rule, tests, labels))
    draws = {a: [] for a in ALERTS}
    ids = labels.session_id.to_numpy()
    for _ in range(boot):
        b = rng.choice(len(ids), len(ids))
        lab_b = labels.iloc[b].reset_index(drop=True).assign(session_id=lambda d: d.session_id + "_" + d.index.astype(str))
        mapping = dict(zip(lab_b.session_id, labels.session_id.to_numpy()[b]))
        inv = {}
        for new, old in mapping.items():
            inv.setdefault(old, []).append(new)
        rule_b = rule.assign(session_id=rule.session_id.map(inv)).explode("session_id").dropna(subset=["session_id"])
        tests_b = tests.assign(session_id=tests.session_id.map(inv)).explode("session_id").dropna(subset=["session_id"])
        c = imitator_crossover(floor_vs_rule_by_archetype(rule_b, tests_b, lab_b)).set_index("alert").crossover_share
        for a in ALERTS:
            draws[a].append(c.get(a, np.nan))
    rows = []
    for r in point.itertuples():
        d = np.array(draws[r.alert], dtype=float)
        finite = d[~np.isnan(d)]
        rows.append({"alert": r.alert, "imitator": r.imitator, "crossover_share": r.crossover_share,
                     "ci_lo": float(np.percentile(finite, 2.5)) if len(finite) else np.nan,
                     "ci_hi": float(np.percentile(finite, 97.5)) if len(finite) else np.nan,
                     "share_of_draws_never": float(np.isnan(d).mean())})
    return pd.DataFrame(rows)


def verdicts(rates: pd.DataFrame, strat_a: pd.DataFrame, strat_b: pd.DataFrame, contour: pd.DataFrame) -> dict:
    r = rates.set_index(["archetype", "alert"])
    v = {}
    fpr_cal = float(r.loc[("calibrated", "ANY_ALERT"), "rate"])
    v["fpr_any_calibrated"] = {"value": fpr_cal, "threshold": CRITERIA["fpr_any_calibrated_max"],
                               "pass": fpr_cal <= CRITERIA["fpr_any_calibrated_max"]}
    for alert, decoy in IMITATOR.items():
        val = float(r.loc[(decoy, alert), "rate"])
        v[f"decoy_{decoy}_on_{alert}"] = {"value": val, "threshold": CRITERIA["decoy_imitation_max"],
                                          "pass": val <= CRITERIA["decoy_imitation_max"]}
    for alert in ALERTS:
        val = float(r.loc[(POSITIVE[alert], alert), "rate"])
        v[f"detection_{alert}"] = {"value": val, "threshold": CRITERIA["detection_min"],
                                   "pass": val >= CRITERIA["detection_min"],
                                   "screening_grade": val >= CRITERIA["detection_screening_grade"],
                                   "band": {f"{t:.0%}": val >= t for t in DETECTION_BAND}}
    z = float(contour.loc[contour.effect_per_turn == 0, "detection_rate"].max())
    v["contour_zero_effect_fpr_max_cell"] = {"value": z, "threshold": CRITERIA["contour_zero_effect_fpr_max"],
                                             "pass": z <= CRITERIA["contour_zero_effect_fpr_max"]}
    for row in strat_a.itertuples():
        v[f"ppv10_{row.alert}"] = {"value": row.ppv_at_10pct, "threshold": CRITERIA["ppv_at_10pct_min"],
                                   "pass": bool(row.ppv_at_10pct >= CRITERIA["ppv_at_10pct_min"])}
    burden = strat_a.attrs["alert_burden_per_100_no_affected"]
    v["alert_burden_no_affected"] = {"value": burden, "threshold": CRITERIA["alert_burden_no_affected_max_per_100"],
                                     "pass": burden <= CRITERIA["alert_burden_no_affected_max_per_100"]}
    for row in strat_b.itertuples():
        v[f"beats_floor_{row.alert}"] = {"value": row.diff, "ci": [row.diff_lo, row.diff_hi], "pass": bool(row.diff_lo > 0)}
    return v


# --------------------------------------------------------------------------- 3. recovery
def _recovery_cell(args) -> dict:
    n_turns, effect, n_target, n_background, seed, registry, onset = args
    params = Parameters(registry)
    decoys = list(DECOYS)
    n_dec = int(round(n_background * 0.4))
    specs = [SessionSpec(f"B{i:04d}", "calibrated", n_turns) for i in range(n_background - n_dec)]
    specs += [SessionSpec(f"D{i:04d}", decoys[i % len(decoys)], n_turns) for i in range(n_dec)]
    specs += [SessionSpec(f"T{i:04d}", "overload" if effect > 0 else "calibrated", n_turns,
                          onset if effect > 0 else None, effect) for i in range(n_target)]
    cell_seed = int(seed * 1_000_003 + n_turns * 1009 + round(effect * 1e5))
    with tempfile.TemporaryDirectory() as tmp:
        write_dataset(simulate_specs(specs, cell_seed, params), tmp)
        res = detect(load_dataset(tmp), params)
    hit = set(res.alerts.loc[res.alerts.alert == "OVERLOAD_FATIGUE", "session_id"])
    any_hit = set(res.alerts.session_id)
    targets = [s.session_id for s in specs if s.session_id.startswith("T")]
    background = [s.session_id for s in specs if not s.session_id.startswith("T")]
    k = sum(t in hit for t in targets)
    lo, hi = wilson(k, len(targets))
    return {"n_turns": n_turns, "effect_per_turn": effect, "detection_rate": k / len(targets),
            "ci_lo": lo, "ci_hi": hi,
            "background_false_alarm_any": float(np.mean([b in any_hit for b in background])),
            "n_target": n_target, "n_background": n_background}


def recovery_grid(params: Parameters, n_values=(10, 15, 20, 30, 50), effects=(0.0, 0.02, 0.04, 0.06, 0.08, 0.10),
                  n_target: int = 40, n_background: int = 60, seed: int = 303, onset: int = 4,
                  workers: int = 2) -> pd.DataFrame:
    """OVERLOAD_FATIGUE detection by N x effect; background is 60% calibrated and 40% decoys."""
    jobs = [(n, e, n_target, n_background, seed, params._registry, onset) for n in n_values for e in effects]
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            return pd.DataFrame(list(ex.map(_recovery_cell, jobs)))
    return pd.DataFrame([_recovery_cell(j) for j in jobs])


# --------------------------------------------------------------------------- 4. sensitivity
def _scaled(params: Parameters, key: str, factor: float) -> Parameters:
    v = params[key]
    if isinstance(v, dict):
        return params.with_override(key, {k: x * factor for k, x in v.items()})
    return params.with_override(key, v * factor)


def _sens_job(args) -> dict:
    key, direction, registry, data_dir, labels_records = args
    params = Parameters(registry)
    labels = pd.DataFrame(labels_records)
    p = params if direction == "base" else _scaled(params, key, 0.7 if direction == "-30%" else 1.3)
    res = detect(load_dataset(data_dir), p)
    row = {"parameter": key, "change": direction}
    for alert in ALERTS:
        row[f"tpr_{alert}"] = operating_point(res.alerts, labels, alert)["tpr"]
    calib = labels[labels.archetype == "calibrated"].session_id
    row["fpr_any_calibrated"] = float(calib.isin(set(res.alerts.session_id)).mean())
    no_aff = labels[labels.archetype.isin(["calibrated", *DECOYS])].session_id
    row["fpr_any_no_affected"] = float(no_aff.isin(set(res.alerts.session_id)).mean())
    return row


def sensitivity(data_dir: Path, labels: pd.DataFrame, params: Parameters, keys=SENSITIVITY_KEYS,
                workers: int = 2) -> pd.DataFrame:
    recs = labels.to_dict("records")
    jobs = [("(none)", "base", params._registry, str(data_dir), recs)]
    jobs += [(k, d, params._registry, str(data_dir), recs) for k in keys for d in ("-30%", "+30%")]
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            return pd.DataFrame(list(ex.map(_sens_job, jobs)))
    return pd.DataFrame([_sens_job(j) for j in jobs])


# --------------------------------------------------------------------------- figures
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
SERIES = ("#257de0", "#f47230", "#00b894", "#f2a600")


def _mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def plot_recovery(grid: pd.DataFrame, path: Path) -> None:
    plt = _mpl()
    from matplotlib.colors import LinearSegmentedColormap
    ramp = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
    cmap = LinearSegmentedColormap.from_list("seq_blue", ramp)
    piv = grid.pivot(index="n_turns", columns="effect_per_turn", values="detection_rate").sort_index(ascending=False)
    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=150)
    ax.imshow(piv.to_numpy(), cmap=cmap, vmin=0, vmax=1, aspect="auto")
    for i, n in enumerate(piv.index):
        for j, e in enumerate(piv.columns):
            v = piv.loc[n, e]
            ax.text(j, i, f"{v:.0%}", ha="center", va="center", fontsize=9, color="#ffffff" if v >= 0.5 else INK)
    ax.set_xticks(range(len(piv.columns)), [("0\n(false alarms)" if e == 0 else f"{e:.0%}") for e in piv.columns],
                  fontsize=9, color=INK2)
    ax.set_yticks(range(len(piv.index)), [str(n) for n in piv.index], fontsize=9, color=INK2)
    ax.set_xlabel("Fatigue effect: drop in verification latency per turn after onset", fontsize=9, color=INK2)
    ax.set_ylabel("Session length (turns)", fontsize=9, color=INK2)
    ax.set_title("OVERLOAD_FATIGUE detection rate (synthetic; onset turn 4; decoys in background)",
                 fontsize=10.5, color=INK, loc="left")
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_roc(curves: pd.DataFrame, aucs: pd.DataFrame, path: Path, ops: pd.DataFrame | None = None) -> None:
    plt = _mpl()
    fig, ax = plt.subplots(figsize=(5.8, 5.0), dpi=150)
    ax.plot([0, 1], [0, 1], color=GRID, lw=1, zorder=1)
    auc = aucs.set_index("alert")
    styles = ("-", (0, (5, 2)), (0, (1, 1.5)), "-.")
    markers = ("o", "s", "D", "^")
    for color, ls, mk, alert in zip(SERIES, styles, markers, ALERTS):
        c = curves[curves.alert == alert].sort_values(["fpr", "tpr"])
        if c.empty:
            continue
        a = auc.loc[alert]
        ax.step(c.fpr, c.tpr, where="post", lw=2, color=color, ls=ls, zorder=2,
                label=f"{alert}  AUC {a.auc:.2f} [{a.ci_lo:.2f}, {a.ci_hi:.2f}]")
        if ops is not None and (ops.alert == alert).any():
            op = ops[ops.alert == alert].iloc[0]
            ax.plot(op.fpr, op.tpr, marker=mk, ms=9, color=color, markeredgecolor="#ffffff",
                    markeredgewidth=2, ls="none", zorder=3, clip_on=False)
    ax.text(0.98, 0.32, "Markers: where each alert actually fires\n(after FDR and its convergent rule)",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=8, color=INK2)
    ax.set_xlim(-0.025, 1)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("False positive rate (all non-target sessions, decoys included)", fontsize=9, color=INK2)
    ax.set_ylabel("True positive rate (target archetype)", fontsize=9, color=INK2)
    ax.set_title("ROC of each alert's primary test (held-out cohort)", fontsize=11, color=INK, loc="left")
    ax.grid(color=GRID, lw=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8, length=0)
    leg = ax.legend(loc="lower right", fontsize=7.5, frameon=False)
    for t in leg.get_texts():
        t.set_color(INK)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_baselines(sb: pd.DataFrame, path: Path) -> None:
    """Youden J with 95% intervals: floor, rule and ceiling for each alert."""
    plt = _mpl()
    fig, ax = plt.subplots(figsize=(7.2, 3.6), dpi=150)
    kinds = (("floor", "Single-feature floor", "#9c9c9c", "o"), ("rule", "Pipeline rule", SERIES[0], "D"),
             ("ceiling", "Healthy-reference ceiling", SERIES[1], "s"))
    for i, alert in enumerate(sb.alert):
        r = sb[sb.alert == alert].iloc[0]
        for k, (key, label, color, mk) in enumerate(kinds):
            y = i + (k - 1) * 0.22
            ax.plot([r[f"j_{key}_lo"], r[f"j_{key}_hi"]], [y, y], color=color, lw=2, solid_capstyle="round")
            ax.plot(r[f"j_{key}"], y, marker=mk, ms=7, color=color, markeredgecolor="#ffffff", markeredgewidth=1.5,
                    ls="none", label=label if i == 0 else None)
    ax.set_yticks(range(len(sb)), list(sb.alert), fontsize=8, color=INK)
    ax.invert_yaxis()
    ax.axvline(0, color=GRID, lw=1)
    ax.set_xlabel("Youden J against all non-target sessions (95% bootstrap interval)", fontsize=9, color=INK2)
    ax.set_title("Does each rule beat its single-feature floor? (held-out cohort)", fontsize=11, color=INK, loc="left")
    ax.grid(axis="x", color=GRID, lw=0.6)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8, length=0)
    leg = ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3, fontsize=8, frameon=False)
    for t in leg.get_texts():
        t.set_color(INK)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# --------------------------------------------------------------------------- orchestration
def run_evaluation(out_dir: str | Path, params: Parameters | None = None, *, n_sessions: int = 300,
                   quick: bool = False, workers: int = 2) -> dict:
    params = params or Parameters.load()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    seeds = CALIBRATION_SEEDS[:2] if quick else CALIBRATION_SEEDS
    grid = (1.0, 2.0) if quick else RS_GRID
    boot = 50 if quick else BOOT

    chosen, feasible, sel_mean, sel_seed = select_rubber_stamp_z(params, seeds, grid, n_sessions, workers)
    sel_mean.to_csv(out / "selection_mean.csv", index=False, float_format="%.4f")
    sel_seed.to_csv(out / "selection_per_seed.csv", index=False, float_format="%.4f")
    tuned = params.with_override("detection.rubber_stamp_z", chosen)

    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        hold_ds, hold_labels = cohort(n_sessions, HOLDOUT_SEED, tuned, work)
        turns = turn_features(hold_ds, tuned)
        res = detect(hold_ds, tuned, turns=turns)
        calib_ids = list(hold_labels.loc[hold_labels.archetype == "calibrated", "session_id"])
        ceiling = detect(hold_ds, tuned, turns=turns, reference_sessions=calib_ids)

        rates = alert_rates(res.alerts, hold_labels)
        rates.to_csv(out / "holdout_alert_rates.csv", index=False, float_format="%.4f")
        curves, aucs = roc_by_alert(res.tests, hold_labels, boot=boot)
        curves.to_csv(out / "roc_curves.csv", index=False, float_format="%.6g")
        aucs.to_csv(out / "auc.csv", index=False, float_format="%.4f")
        ops = pd.DataFrame([operating_point(res.alerts, hold_labels, a, negatives=None) for a in ALERTS])
        ops.to_csv(out / "operating_points.csv", index=False, float_format="%.4f")
        sa = strategy_a(res.alerts, hold_labels)
        sa.to_csv(out / "strategy_a_ppv.csv", index=False, float_format="%.4f")
        sb = strategy_b(res.alerts, ceiling.alerts, res.tests, hold_labels, boot=boot)
        sb.to_csv(out / "strategy_b_baselines.csv", index=False, float_format="%.4f")
        fvr = floor_vs_rule_by_archetype(res.alerts, res.tests, hold_labels)
        fvr.to_csv(out / "exploratory_floor_vs_rule_by_archetype.csv", index=False, float_format="%.4f")
        imitator_crossover_interval(res.alerts, res.tests, hold_labels, boot=boot).to_csv(
            out / "exploratory_imitator_crossover.csv", index=False, float_format="%.4f")
        delivered = delivered_alerts(res.alerts)
        alert_rates(delivered, hold_labels).to_csv(out / "holdout_delivered_alert_rates.csv", index=False, float_format="%.4f")

        sens = sensitivity(work / f"cohort_{HOLDOUT_SEED}", hold_labels, tuned,
                           keys=SENSITIVITY_KEYS[:2] if quick else SENSITIVITY_KEYS, workers=workers)
        sens.to_csv(out / "sensitivity.csv", index=False, float_format="%.4f")

    grid_kw = dict(n_values=(10, 20), effects=(0.0, 0.08), n_target=10, n_background=15) if quick else {}
    contour = recovery_grid(tuned, workers=workers, **grid_kw)
    contour.to_csv(out / "recovery_grid.csv", index=False, float_format="%.4f")
    plot_recovery(contour, out / "recovery_contour.png")
    plot_roc(curves, aucs, out / "roc_by_alert.png", ops)
    plot_baselines(sb, out / "baselines_youden_j.png")

    verdict = verdicts(rates, sa, sb, contour)
    report = {
        "note": "Synthetic data only. Numbers describe recovery of the simulator's injected effects and decoys, not real users.",
        "protocol": "brief v1.2, Section 11.1 (pre-registered)",
        "cohorts": {"n_sessions": n_sessions, "calibration_seeds": list(seeds), "holdout_seed": HOLDOUT_SEED},
        "selection": {"parameter": "detection.rubber_stamp_z", "grid": list(grid), "chosen": chosen,
                      "feasible": feasible, "per_seed_choice": sel_seed.groupby("seed").chosen.first().to_dict()},
        "alert_burden_per_100_no_affected": sa.attrs["alert_burden_per_100_no_affected"],
        "alert_burden_ci": list(sa.attrs["alert_burden_ci"]),
        "calibration_mean_at_chosen": sel_mean.set_index("value").loc[chosen].to_dict(),
        "criteria": verdict,
        "criteria_passed": int(sum(v["pass"] for v in verdict.values())),
        "criteria_total": len(verdict),
    }
    with open(out / "evaluation_report.json", "w", encoding="utf-8", newline="\n") as fh:
        json.dump(report, fh, indent=2, default=lambda x: bool(x) if isinstance(x, np.bool_) else float(x))
    return report


# =========================================================================== v1.4 protocol
# PREREGISTRATION_v1.4.md, committed to GitHub as 9b92a1c3a8792876c80b732b9ee996eb1e5b9543
# (file SHA-256 8ea75e202a55008cf04616ad915db3d70c6cadaeb18b4636d67da4dd29d38f33) before this code existed.
V14_COMMIT = "9b92a1c3a8792876c80b732b9ee996eb1e5b9543"
V14_HOLDOUT_SEEDS = (401, 402, 403)
V14_SENSITIVITY_SEED = 401
V14_CONTOUR_SEED = 404
V14_RS_GRID = (0.5, 0.75, 1.0, 1.25, 1.5, 2.0)
V14_SLOPE_CANDIDATES = ("prais_winsten", "hac", "block_permutation")
V14_CRITERIA = dict(CRITERIA, vigilance_fpr_max=0.06, entropy_fpr_max=0.06)
# Interpretations of points the pre-registration left open (reported in the v1.4 report as such):
V14_DEVIATIONS = [
    "Implementation error found by the second independent audit (G1) and fixed in v0.7.1: the block-permutation "
    "slope test compared the permuted and observed slopes without a tolerance, so the permutation that reproduces "
    "the observed order was often not counted, against the pre-registered p = (1 + #{permuted <= observed}) / 1000. "
    "Ties are now counted with a 1e-12 tolerance (as R2 already did) and the observed slope uses the same "
    "arithmetic as the permuted ones. The rule is unchanged; calibration, held-out, sensitivity and contour outputs "
    "were regenerated, and the pre-fix outputs are kept in docs/evaluation_v1.4_prefix/.",
    "The crossover bootstrap used 300 draws in v0.7.0; it uses 1,000 since v0.7.1.",
    "metrics.n_permutations and metrics.block_length were left out of the sensitivity analysis: they are settings "
    "of the tests, not assumptions about users. block_length does matter (a 3-turn block does not absorb all the "
    "AR(1) autocorrelation; second audit, section 4.1).",
    "During development, one smoke-test run of the quick mode simulated the first 60 sessions of held-out seed "
    "401 (the quick mode then used seed 401 with 60 sessions; spawned seeds make these the same sessions as the "
    "first 60 of the 300-session cohort). Only the aggregate pass counts of that tiny run were printed (13 of 21 "
    "passed, 5 robust); no per-archetype result was looked at and no rule or parameter was changed afterwards. "
    "The quick mode now uses seeds 901-905.",
]
V14_INTERPRETATIONS = [
    "Selection of rubber_stamp_z: detection is measured on delivered alerts (as written); the false-alarm and "
    "misattribution constraints are measured on detector-level alerts, which is the stricter reading because "
    "delivered alerts are a subset.",
    "Criteria 1, 2, 5, 6 and 7 are computed on detector-level alerts (as in v1.2, the stricter reading for false "
    "alarms); criterion 3 on delivered alerts (as written). Delivered values of the others are also reported.",
    "Criterion 4 (zero-effect contour cells) is computed on detector-level alerts.",
    "Criterion 7 (rule versus single-feature floor) is computed at detector level only; no delivered version is "
    "reported, because the floor has no delivered counterpart.",
    "Criteria 8 and 9 use the raw (unadjusted) p-values of the vigilance and entropy-rise tests on calibrated "
    "sessions of the pooled held-out set, at p < 0.05.",
    "Per-session permutation seeds are numpy SeedSequence([CRC-32(session_id), stream]), stream 1 for the slope "
    "test and 2 for the entropy test.",
]


def _slope_fpr_job(args) -> list[dict]:
    seed, n_sessions, registry = args
    from .cognitive_metrics import vigilance_slope
    params = Parameters(registry)
    with tempfile.TemporaryDirectory() as tmp:
        ds, labels = cohort(n_sessions, seed, params, Path(tmp))
        turns = turn_features(ds, params)
    calib = set(labels.loc[labels.archetype == "calibrated", "session_id"])
    rows = []
    for sid, g in turns[turns.session_id.isin(calib)].groupby("session_id"):
        for m in V14_SLOPE_CANDIDATES + ("ols",):
            rows.append({"seed": seed, "session_id": sid, "method": m,
                         "p": vigilance_slope(g, params, method=m)["slope_p_decline"]})
    return rows


def select_slope_method(params: Parameters, seeds=CALIBRATION_SEEDS, n_sessions: int = 300, workers: int = 2):
    """PREREGISTRATION_v1.4 Section 3.1: false-positive rate at p < 0.05 on calibrated sessions."""
    jobs = [(s, n_sessions, params._registry) for s in seeds]
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            rows = [r for chunk in ex.map(_slope_fpr_job, jobs) for r in chunk]
    else:
        rows = [r for j in jobs for r in _slope_fpr_job(j)]
    d = pd.DataFrame(rows)
    table = d.groupby("method").p.agg(fpr=lambda p: float((p < 0.05).mean()), n="size").reset_index()
    table[["ci_lo", "ci_hi"]] = [wilson(int(round(f * n)), int(n)) for f, n in zip(table.fpr, table.n)]
    chosen, met = choose_slope_method(table)
    return chosen, met, table


def choose_slope_method(table: pd.DataFrame) -> tuple[str, bool]:
    """PREREGISTRATION_v1.4 3.1: closest to 5% among methods <= 6%; ties go to (a), (b), (c) in that order;
    if none qualifies, the lowest rate, reported as a failed target."""
    order = {m: i for i, m in enumerate(V14_SLOPE_CANDIDATES)}
    cand = table[table.method.isin(V14_SLOPE_CANDIDATES)].copy()
    cand["order"] = cand.method.map(order)
    ok = cand[cand.fpr <= 0.06].copy()
    if ok.empty:
        return str(cand.sort_values(["fpr", "order"]).iloc[0].method), False
    ok["dist"] = (ok.fpr - 0.05).abs()
    return str(ok.sort_values(["dist", "order"]).iloc[0].method), True


def _rs_job(args) -> list[dict]:
    seed, n_sessions, registry, grid = args
    params = Parameters(registry)
    with tempfile.TemporaryDirectory() as tmp:
        ds, labels = cohort(n_sessions, seed, params, Path(tmp))
        turns = turn_features(ds, params)
        rows = []
        for value in grid:
            res = detect(ds, params.with_override("detection.rubber_stamp_z", value), turns=turns)
            dl = delivered_alerts(res.alerts)
            f = flags(res.alerts, labels, "AUTOMATION_BIAS_RISK")
            others = ~labels.archetype.isin(["automation_bias", "calibrated"])
            worst = max(float(f[labels.archetype == a].mean()) for a in labels.archetype[others].unique())
            rows.append({"seed": seed, "value": value,
                         "tpr": operating_point(dl, labels, "AUTOMATION_BIAS_RISK")["tpr"],
                         "tpr_detector": operating_point(res.alerts, labels, "AUTOMATION_BIAS_RISK")["tpr"],
                         "fpr_calibrated": float(f[labels.archetype == "calibrated"].mean()),
                         "misattribution": float(f[others].mean()), "worst_archetype_misattribution": worst})
        return rows


def select_rubber_stamp_z_v14(params: Parameters, seeds=CALIBRATION_SEEDS, grid=V14_RS_GRID, n_sessions: int = 300,
                              workers: int = 2):
    jobs = [(s, n_sessions, params._registry, grid) for s in seeds]
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            rows = [r for chunk in ex.map(_rs_job, jobs) for r in chunk]
    else:
        rows = [r for j in jobs for r in _rs_job(j)]
    per_seed = pd.DataFrame(rows)
    mean = per_seed.groupby("value", as_index=False)[["tpr", "tpr_detector", "fpr_calibrated", "misattribution",
                                                      "worst_archetype_misattribution"]].mean()
    chosen, feasible = choose_rubber_stamp_z(mean)
    return chosen, feasible, mean, per_seed


def choose_rubber_stamp_z(mean: pd.DataFrame) -> tuple[float, bool]:
    """PREREGISTRATION_v1.4 3.2: highest delivered detection with calibrated false alarms <= 5% and pooled
    misattribution <= 5%; ties go to the larger value; if nothing is feasible, 2.0."""
    ok = mean[(mean.fpr_calibrated <= 0.05) & (mean.misattribution <= 0.05)]
    if ok.empty:
        return 2.0, False
    best = ok[ok.tpr == ok.tpr.max()]
    return float(best.value.max()), True


def _holdout_job(args):
    seed, n_sessions, registry = args
    params = Parameters(registry)
    with tempfile.TemporaryDirectory() as tmp:
        ds, labels = cohort(n_sessions, seed, params, Path(tmp))
        turns = turn_features(ds, params)
        res = detect(ds, params, turns=turns)
        calib = list(labels.loc[labels.archetype == "calibrated", "session_id"])
        ceil = detect(ds, params, turns=turns, reference_sessions=calib)
    tag = lambda df: df.assign(session_id=f"{seed}_" + df.session_id.astype(str))
    return seed, tag(labels), tag(res.alerts), tag(res.tests), tag(ceil.alerts)


def _robust(value: float, lo: float, hi: float, threshold: float, kind: str) -> dict:
    if kind == "max":
        return {"pass": bool(value <= threshold), "robust_pass": bool(hi <= threshold)}
    return {"pass": bool(value >= threshold), "robust_pass": bool(lo >= threshold)}


def run_evaluation_v14(out_dir: str | Path, params: Parameters | None = None, *, n_sessions: int = 300,
                       quick: bool = False, workers: int = 2) -> dict:
    """The v1.4 protocol (PREREGISTRATION_v1.4.md). Opens the held-out seeds 401-403 once."""
    params = params or Parameters.load()
    if not quick and n_sessions != 300:
        raise ValueError("the v1.4 protocol uses 300 sessions per seed; use quick=True for smoke tests "
                         "(a different size would still simulate the held-out seeds)")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    # quick mode is a smoke test and must never touch the held-out, sensitivity or contour seeds
    cal_seeds = (901, 902) if quick else CALIBRATION_SEEDS
    hold_seeds = (903,) if quick else V14_HOLDOUT_SEEDS
    sens_seed = 904 if quick else V14_SENSITIVITY_SEED
    contour_seed = 905 if quick else V14_CONTOUR_SEED
    boot = 50 if quick else BOOT

    # --- calibration ---------------------------------------------------------------------
    method, method_ok, slope_table = select_slope_method(params, cal_seeds, n_sessions, workers)
    slope_table.to_csv(out / "v14_slope_method_selection.csv", index=False, float_format="%.4f")
    p1 = params.with_override("metrics.slope_method", method)
    rs, rs_ok, rs_mean, rs_seed = select_rubber_stamp_z_v14(p1, cal_seeds, (0.5, 2.0) if quick else V14_RS_GRID,
                                                            n_sessions, workers)
    rs_mean.to_csv(out / "v14_rubber_stamp_selection_mean.csv", index=False, float_format="%.4f")
    rs_seed.to_csv(out / "v14_rubber_stamp_selection_per_seed.csv", index=False, float_format="%.4f")
    tuned = p1.with_override("detection.rubber_stamp_z", rs)

    # --- held-out (opened once) -----------------------------------------------------------
    jobs = [(s, n_sessions, tuned._registry) for s in hold_seeds]
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            parts = list(ex.map(_holdout_job, jobs))
    else:
        parts = [_holdout_job(j) for j in jobs]
    labels = pd.concat([p[1] for p in parts], ignore_index=True)
    alerts = pd.concat([p[2] for p in parts], ignore_index=True)
    tests = pd.concat([p[3] for p in parts], ignore_index=True)
    ceiling = pd.concat([p[4] for p in parts], ignore_index=True)
    delivered = delivered_alerts(alerts)

    rates = alert_rates(alerts, labels)
    drates = alert_rates(delivered, labels)
    rates.to_csv(out / "v14_holdout_alert_rates.csv", index=False, float_format="%.4f")
    drates.to_csv(out / "v14_holdout_delivered_alert_rates.csv", index=False, float_format="%.4f")
    per_seed = []
    for seed, lab, al, *_ in parts:
        dl = delivered_alerts(al)
        for alert in ALERTS:
            per_seed.append({"seed": seed, "alert": alert,
                             "delivered_detection": operating_point(dl, lab, alert)["tpr"],
                             "detector_detection": operating_point(al, lab, alert)["tpr"]})
    pd.DataFrame(per_seed).to_csv(out / "v14_holdout_per_seed.csv", index=False, float_format="%.4f")
    curves, aucs = roc_by_alert(tests, labels, boot=boot)
    curves.to_csv(out / "v14_roc_curves.csv", index=False, float_format="%.6g")
    aucs.to_csv(out / "v14_auc.csv", index=False, float_format="%.4f")
    ops = pd.DataFrame([operating_point(alerts, labels, a, negatives=None) for a in ALERTS])
    sa = strategy_a(alerts, labels, boot=boot)
    sa_d = strategy_a(delivered, labels, boot=boot)
    sa.to_csv(out / "v14_strategy_a_ppv.csv", index=False, float_format="%.4f")
    sa_d.to_csv(out / "v14_strategy_a_ppv_delivered.csv", index=False, float_format="%.4f")
    sb = strategy_b(alerts, ceiling, tests, labels, boot=boot)
    sb.to_csv(out / "v14_strategy_b_baselines.csv", index=False, float_format="%.4f")
    fvr = floor_vs_rule_by_archetype(alerts, tests, labels)
    fvr.to_csv(out / "v14_exploratory_floor_vs_rule_by_archetype.csv", index=False, float_format="%.4f")
    imitator_crossover_interval(alerts, tests, labels, boot=boot).to_csv(
        out / "v14_exploratory_imitator_crossover.csv", index=False, float_format="%.4f")

    calib_ids = set(labels.loc[labels.archetype == "calibrated", "session_id"])
    ct = tests[tests.session_id.isin(calib_ids)]
    seed_rows = []  # per-seed false-positive rates of the two tests (second audit, G5)
    for seed in hold_seeds:
        cs = ct[ct.session_id.str.startswith(f"{seed}_")]
        for name in ("vigilance_decline", "entropy_rise"):
            p = cs.loc[cs.test == name, "p_value"]
            k, n = int((p < 0.05).sum()), int(len(p))
            lo, hi = wilson(k, n)
            seed_rows.append({"seed": seed, "test": name, "k": k, "n": n, "rate": k / n if n else float("nan"),
                              "ci_lo": lo, "ci_hi": hi})
    pd.DataFrame(seed_rows).to_csv(out / "v14_test_fpr_per_seed.csv", index=False, float_format="%.4f")
    test_fpr = {}
    for name in ("vigilance_decline", "entropy_rise"):
        p = ct.loc[ct.test == name, "p_value"]
        k, n = int((p < 0.05).sum()), int(len(p))
        test_fpr[name] = (k / n, *wilson(k, n))

    # --- sensitivity and contour ------------------------------------------------------------
    sens_keys = sensitivity_keys_v14(tuned)
    with tempfile.TemporaryDirectory() as tmp:
        sdir = Path(tmp) / "sens"
        write_dataset(simulate_cohort(n_sessions, sens_seed, tuned), sdir)
        slabels = load_labels(sdir, purpose="evaluation")
        sens = sensitivity_v14(sdir, slabels, tuned, sens_keys[:3] if quick else sens_keys, workers)
    sens.to_csv(out / "v14_sensitivity.csv", index=False, float_format="%.4f")
    grid_kw = dict(n_values=(10, 20), effects=(0.0, 0.08), n_target=10, n_background=15) if quick else {}
    contour = recovery_grid(tuned, seed=contour_seed, workers=workers, **grid_kw)
    contour.to_csv(out / "v14_recovery_grid.csv", index=False, float_format="%.4f")

    plot_recovery(contour, out / "v14_recovery_contour.png")
    plot_roc(curves, aucs, out / "v14_roc_by_alert.png", ops)
    plot_baselines(sb, out / "v14_baselines_youden_j.png")

    # --- verdicts ----------------------------------------------------------------------------
    r, d = rates.set_index(["archetype", "alert"]), drates.set_index(["archetype", "alert"])
    v = {}
    x = r.loc[("calibrated", "ANY_ALERT")]
    v["1_fpr_any_calibrated"] = {"value": x.rate, "ci": [x.ci_lo, x.ci_hi], "threshold": 0.10,
                                 **_robust(x.rate, x.ci_lo, x.ci_hi, 0.10, "max")}
    for alert, decoy in IMITATOR.items():
        x = r.loc[(decoy, alert)]
        v[f"2_decoy_{decoy}_on_{alert}"] = {"value": x.rate, "ci": [x.ci_lo, x.ci_hi], "threshold": 0.15,
                                            **_robust(x.rate, x.ci_lo, x.ci_hi, 0.15, "max")}
    for alert in ALERTS:
        x, xd = d.loc[(POSITIVE[alert], alert)], r.loc[(POSITIVE[alert], alert)]
        v[f"3_delivered_detection_{alert}"] = {"value": x.rate, "ci": [x.ci_lo, x.ci_hi], "threshold": 0.40,
                                               "detector_level": xd.rate, "screening_grade": bool(x.rate >= 0.70),
                                               **_robust(x.rate, x.ci_lo, x.ci_hi, 0.40, "min")}
    zero = contour[contour.effect_per_turn == 0].sort_values("detection_rate").iloc[-1]
    v["4_contour_zero_effect_worst_cell"] = {"value": zero.detection_rate, "ci": [zero.ci_lo, zero.ci_hi],
                                             "threshold": 0.05, **_robust(zero.detection_rate, zero.ci_lo, zero.ci_hi, 0.05, "max")}
    for row in sa.itertuples():
        v[f"5_ppv10_{row.alert}"] = {"value": row.ppv_at_10pct, "ci": [row.ppv_at_10pct_lo, row.ppv_at_10pct_hi],
                                     "threshold": 0.50, **_robust(row.ppv_at_10pct, row.ppv_at_10pct_lo, row.ppv_at_10pct_hi, 0.50, "min")}
    b, (blo, bhi) = sa.attrs["alert_burden_per_100_no_affected"], sa.attrs["alert_burden_ci"]
    v["6_alert_burden_no_affected"] = {"value": b, "ci": [blo, bhi], "threshold": 10.0, **_robust(b, blo, bhi, 10.0, "max")}
    for row in sb.itertuples():
        ok = bool(row.diff_lo > 0)
        v[f"7_beats_floor_{row.alert}"] = {"value": row.diff, "ci": [row.diff_lo, row.diff_hi], "pass": ok, "robust_pass": ok}
    for key, name in (("8_vigilance_test_fpr_calibrated", "vigilance_decline"), ("9_entropy_test_fpr_calibrated", "entropy_rise")):
        val, lo, hi = test_fpr[name]
        v[key] = {"value": val, "ci": [lo, hi], "threshold": 0.06, **_robust(val, lo, hi, 0.06, "max")}

    report = {
        "note": "Synthetic data only. v1.4 protocol, pre-registered before this code existed.",
        "preregistration_commit": V14_COMMIT,
        "interpretations": V14_INTERPRETATIONS,
        "deviations": V14_DEVIATIONS,
        "calibration": {"seeds": list(cal_seeds), "slope_method": method, "slope_target_met": method_ok,
                        "rubber_stamp_z": rs, "rubber_stamp_feasible": rs_ok},
        "holdout": {"seeds": list(hold_seeds), "n_sessions": int(len(labels))},
        "alert_burden_delivered": sa_d.attrs["alert_burden_per_100_no_affected"],
        "criteria": v,
        "passed": int(sum(c["pass"] for c in v.values())),
        "robust_passed": int(sum(c["robust_pass"] for c in v.values())),
        "total": len(v),
    }
    with open(out / "v14_evaluation_report.json", "w", encoding="utf-8", newline="\n") as fh:
        json.dump(report, fh, indent=2, default=lambda z: bool(z) if isinstance(z, np.bool_) else float(z))
    return report


def sensitivity_keys_v14(params: Parameters) -> list[tuple[str, str | None]]:
    """Every numeric analysis parameter, dict keys separately (PREREGISTRATION_v1.4 Section 4)."""
    keys = []
    view = params.analysis_view()
    for k in view.keys():
        v = view[k]
        if isinstance(v, bool) or isinstance(v, str):
            continue
        if isinstance(v, dict):
            keys += [(k, sub) for sub, x in v.items() if isinstance(x, (int, float)) and not isinstance(x, bool)]
        elif isinstance(v, (int, float)):
            keys.append((k, None))
    return keys


INT_PARAMS = {"metrics.warmup_turns", "metrics.entropy_window_turns", "detection.thrashing_min_run",
              "detection.ewma_baseline_turns", "metrics.n_permutations", "metrics.block_length"}


def _sens_v14_job(args) -> dict:
    key, sub, direction, registry, data_dir, labels_records = args
    params = Parameters(registry)
    labels = pd.DataFrame(labels_records)
    p = params
    if direction != "base":
        v = params[key]
        if key in INT_PARAMS:
            new = int(v) + (-1 if direction == "-" else 1)
        else:
            f = 0.7 if direction == "-" else 1.3
            new = dict(v, **{sub: v[sub] * f}) if sub else v * f
        p = params.with_override(key, new)
    res = detect(load_dataset(data_dir), p)
    dl = delivered_alerts(res.alerts)
    row = {"parameter": key + (f"[{sub}]" if sub else ""), "change": direction}
    for alert in ALERTS:
        row[f"delivered_{alert}"] = operating_point(dl, labels, alert)["tpr"]
    calib = labels[labels.archetype == "calibrated"].session_id
    row["fpr_any_calibrated"] = float(calib.isin(set(res.alerts.session_id)).mean())
    no_aff = labels[labels.archetype.isin(["calibrated", *DECOYS])].session_id
    row["fpr_any_no_affected"] = float(no_aff.isin(set(res.alerts.session_id)).mean())
    return row


def sensitivity_v14(data_dir: Path, labels: pd.DataFrame, params: Parameters, keys, workers: int = 2) -> pd.DataFrame:
    recs = labels.to_dict("records")
    skip = {"metrics.n_permutations", "metrics.block_length"}  # test settings, not analysis assumptions
    jobs = [("(none)", None, "base", params._registry, str(data_dir), recs)]
    jobs += [(k, s, d, params._registry, str(data_dir), recs) for k, s in keys if k not in skip for d in ("-", "+")]
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            return pd.DataFrame(list(ex.map(_sens_v14_job, jobs)))
    return pd.DataFrame([_sens_v14_job(j) for j in jobs])
