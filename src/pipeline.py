"""Command-line entry point.

    python -m src.pipeline simulate --out data/demo --sessions 40 --seed 7
    python -m src.pipeline validate --data data/demo

    python -m src.pipeline detect --data data/demo --out outputs/demo

    python -m src.pipeline advise --detections outputs/demo --out outputs/demo/advice.jsonl
    python -m src.pipeline evaluate --out outputs/evaluation
"""
from __future__ import annotations

import argparse
import json
import sys

from .anomaly_detector import abandonment_by_alert, detect
from .cognitive_metrics import psychometric_alignment, session_features
from .io_schema import Parameters, load_dataset, validate_dataset
from .telemetry_simulator import simulate_cohort, write_dataset


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="human-ai-telemetry")
    sub = parser.add_subparsers(dest="command", required=True)

    sim = sub.add_parser("simulate", help="generate a synthetic dataset (five files)")
    sim.add_argument("--out", required=True)
    sim.add_argument("--sessions", type=int, default=40)
    sim.add_argument("--seed", type=int, default=7)
    sim.add_argument("--min-turns", type=int, default=15)
    sim.add_argument("--max-turns", type=int, default=30)
    sim.add_argument("--params", default=None, help="path to parameters.json")

    val = sub.add_parser("validate", help="check schema and consistency of the observable files")
    val.add_argument("--data", required=True)

    det = sub.add_parser("detect", help="compute markers, run detection and write the results")
    det.add_argument("--data", required=True)
    det.add_argument("--out", required=True)
    det.add_argument("--params", default=None)

    adv = sub.add_parser("advise", help="offline advisor over the detector's outputs (no network)")
    adv.add_argument("--detections", required=True, help="folder written by 'detect'")
    adv.add_argument("--out", required=True, help="advice.jsonl path")
    adv.add_argument("--mode", default="offline", choices=["offline"])

    ev = sub.add_parser("evaluate", help="recovery study, ROC, threshold selection and sensitivity (synthetic)")
    ev.add_argument("--out", required=True)
    ev.add_argument("--sessions", type=int, default=300)
    ev.add_argument("--quick", action="store_true", help="tiny grids, for smoke tests")
    ev.add_argument("--workers", type=int, default=2)
    ev.add_argument("--protocol", default="v1.4", choices=["v1.2", "v1.4"],
                    help="v1.4 (default; PREREGISTRATION_v1.4.md) or v1.2 (reproduces the v1.2 evaluation)")

    args = parser.parse_args(argv)
    if args.command == "simulate":
        params = Parameters.load(args.params) if args.params else Parameters.load()
        data = simulate_cohort(args.sessions, args.seed, params,
                               turns_range=(args.min_turns, args.max_turns))
        paths = write_dataset(data, args.out)
        print(json.dumps({k: str(v) for k, v in paths.items()}, indent=2))
        return 0
    if args.command == "validate":
        issues = validate_dataset(load_dataset(args.data), strict=False)
        for issue in issues:
            print(issue)
        print("OK" if not issues else f"{len(issues)} issue(s)")
        return 0 if not issues else 1
    if args.command == "detect":
        from pathlib import Path
        params = Parameters.load(args.params) if args.params else Parameters.load()
        ds = load_dataset(args.data)
        validate_dataset(ds)
        result = detect(ds, params)
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        result.turns.to_csv(out / "turn_features.csv", index=False, float_format="%.6f", lineterminator="\n")
        result.tests.to_csv(out / "session_tests.csv", index=False, float_format="%.6g", lineterminator="\n")
        result.sessions.to_csv(out / "session_summary.csv", index=False, float_format="%.6f", lineterminator="\n")
        feats = session_features(ds, params, result.turns.drop(columns=["z_l_norm", "in_thrash_loop", "thrash_candidate"]))
        feats.to_csv(out / "session_features.csv", index=False, float_format="%.6f", lineterminator="\n")
        psychometric_alignment(feats, ds.sessions).to_csv(out / "psychometric_alignment.csv", index=False, float_format="%.6f", lineterminator="\n")
        abandonment_by_alert(result).to_csv(out / "abandonment_by_alert.csv", index=False, float_format="%.6f", lineterminator="\n")
        with open(out / "anomalies.json", "w", encoding="utf-8", newline="\n") as fh:
            json.dump(_round(result.alerts.to_dict(orient="records")), fh, indent=2, default=_jsonable)
        print(json.dumps({"sessions": int(len(result.sessions)), "alerts": result.alerts.alert.value_counts().to_dict()}, indent=2))
        return 0
    if args.command == "advise":
        import pandas as pd
        from pathlib import Path
        from .ux_advisor_agent import advise, build_anomaly_dicts
        d = Path(args.detections)
        with open(d / "anomalies.json", encoding="utf-8") as fh:
            alerts = pd.DataFrame(json.load(fh), columns=["session_id", "alert", "primary_test", "p_adjusted", "sub_flag", "evidence"])
        summary = pd.read_csv(d / "session_summary.csv")
        tests = pd.read_csv(d / "session_tests.csv")
        payloads = [advise(a, mode=args.mode) for a in build_anomaly_dicts(alerts, summary, tests)]
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w", encoding="utf-8", newline="\n") as fh:
            for pl in payloads:
                fh.write(json.dumps(pl, sort_keys=True) + "\n")
        actionable = sum(pl["status"] == "ACTIONABLE" for pl in payloads)
        print(json.dumps({"sessions": len(payloads), "actionable": actionable,
                          "no_actionable_anomaly": len(payloads) - actionable}, indent=2))
        return 0
    if args.command == "evaluate":
        from .evaluation import run_evaluation, run_evaluation_v14
        if args.protocol == "v1.2":
            report = run_evaluation(args.out, Parameters.load().v12_profile(), n_sessions=args.sessions,
                                    quick=args.quick, workers=args.workers)
            print(json.dumps({"selection": report["selection"], "criteria_passed": report["criteria_passed"],
                              "criteria_total": report["criteria_total"]}, indent=2, default=str))
        else:
            report = run_evaluation_v14(args.out, n_sessions=args.sessions, quick=args.quick, workers=args.workers)
            print(json.dumps({k: report[k] for k in ("calibration", "passed", "robust_passed", "total")}, indent=2, default=str))
        return 0
    return 2


def _round(obj, digits: int = 10):
    """Round floats to fixed significant digits so outputs are stable across library versions."""
    import numpy as np
    if isinstance(obj, (float, np.floating)):
        return float(f"{float(obj):.{digits}g}")
    if isinstance(obj, dict):
        return {k: _round(v, digits) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_round(v, digits) for v in obj]
    return obj


def _jsonable(x):
    import numpy as np
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    raise TypeError(type(x))


if __name__ == "__main__":
    sys.exit(main())
