# Changelog

## [0.7.1] - 2026-12-25 - Corrections after the second independent audit (v0.7.0)
- G1 (implementation error, declared as a deviation): the block-permutation slope test now counts ties with a
  1e-12 tolerance and computes the observed slope with the same arithmetic as the permuted ones, as the
  pre-registered formula requires. The rule is unchanged. Calibration, held-out, sensitivity and contour outputs
  were regenerated; pre-fix outputs are in `docs/evaluation_v1.4_prefix/` and `docs/figures/v1.4_prefix/`.
- G5: per-seed false-positive rates of the vigilance and entropy tests shipped (`v14_test_fpr_per_seed.csv`).
- G6: tests for the v1.4 selection rules, seed hygiene, `v12_profile`, delivered alerts, sensitivity coverage and
  the tie fix. `run_evaluation_v14` refuses non-quick runs with other than 300 sessions (G14).
- G8–G10: validator refuses turn mentions with "#", "no.", "and", "to" or ranges, alert names in any case or
  spacing, more number words, fraction characters and unit suffixes, non-scalar citation fields, a dropped coherent
  alert and a NO_ACTIONABLE_ANOMALY with confidence above "low".
- Declared in the report: the crossover now uses 1,000 bootstrap draws (300 in v0.7.0); criterion 4 and 7 levels;
  test settings left out of sensitivity (G11, G12).
- README: corrected the specificity, automation-bias, contour and per-seed statements (G2–G5), added the remaining
  limits (G7, G13, F16, F17, F19), the timestamp caveat (G17) and the second audit summary.

## [0.7.0] - 2026-12-25 - Rules v1.4 under a timestamped pre-registration
Pre-registration: `PREREGISTRATION_v1.4.md`, SHA-256 8ea75e202a55008cf04616ad915db3d70c6cadaeb18b4636d67da4dd29d38f33,
committed to GitHub as 9b92a1c3a8792876c80b732b9ee996eb1e5b9543 before this code existed.
- R1: vigilance p-value by OLS, Prais-Winsten, Newey-West HAC or block permutation (`metrics.slope_method`);
  block permutation selected on calibration cohorts (4.2% false positives at nominal 5%).
- R2: entropy-rise test by turn permutation (`metrics.entropy_test`).
- R3: errors on regenerate-and-reject turns are unresolved (`metrics.unresolved_errors`).
- R4: plausibility floor on unweighted reading time (`detection.plausible_floor_basis`, new `l_read` feature).
- `rubber_stamp_z` 1.0 → 1.25 (selected on calibration cohorts). `Parameters.v12_profile()` and
  `evaluate --protocol v1.2` reproduce the v1.2 rules exactly.
- Evaluation v1.4 on 900 held-out sessions (seeds 401–403): 13 of 21 criteria passed, 11 robustly. Failed: style
  editor imitation, delivered fatigue and automation-bias detection, rule-beats-floor (all four), vigilance test
  false positives. One deviation (a smoke test touched 60 held-out sessions) is reported.
- v1.2 outputs moved to `docs/evaluation_v1.2/` and `docs/figures/v1.2/`. 115 unit tests.

## [0.6.0] - 2026-12-25 - Corrections after the independent audit of v0.5.0
No detection decision changed: every value shared with the v0.5.0 outputs is unchanged (three files gained
fields or columns; the crossover table lost four rate columns). The original wording here said "byte-identical",
which was not exact (second audit, G16).
- Advisor (F4, F15): the validator enforces anti-apophenia for every payload, including LLM payloads; refuses
  numbers in words or scientific notation, uncited turn mentions, unraised alert names in prose, missing or
  malformed citations and confidence above what the p-values support; raises AdviceValidationError for the malformed payloads tested (the original claim "only" was not true for
non-string citation fields; fixed in v0.7.1).
- Label guard (F13): case- and punctuation-insensitive, recursive into containers, Series and index names, with a
  schema allow-list for Datasets; described as a guard against accidents. More entry points decorated.
- Registry (F14): detection and turn features run on the analysis view only.
- Evaluation: delivered-level alert rates (F5), bootstrap intervals for PPV and alert burden (F12), calibration
  mean beside the held-out rate (F1), bootstrap intervals for the exploratory crossover (F10).
- README: corrected the 0.79 / 300 wpm statement (F2, F3), the pre-registration, sensitivity and label-barrier
  wording (F9, F11, F13), added intervals, fragile passes, the delivered fatigue rate and the known limits.
- `_audit/` added to `.gitignore`. 110 unit tests.

## [0.5.0] - 2026-12-25 - Milestone 4
- Executed demo notebook `notebooks/Cognitive_UX_Telemetry_Demo.ipynb` (simulate, label barrier, markers,
  detection, advisor, shipped evaluation).
- Tests that the notebook ran without errors and that README figures match `docs/evaluation/`.

## [0.4.0] - 2026-12-25 - Milestone 3b (brief v1.2, pre-registered)
- Simulator: per-user reading rate, baseline, AR(1) noise and distraction pauses; four decoy archetypes
  (learner, fast_expert, style_editor, explorer); new default mix.
- Automation bias: relative fast-turn cut (robust z) plus a cited plausibility floor (0.79), and a low catch rate
  on fast turns. Under-reliance: one-sided Wilcoxon on clean-turn latency instead of a fixed band.
  `fatigue_complacency` sub-flag separates late complacency from automation bias.
- Registry: `rubber_stamp_lnorm` and `cohort_band_z` retired; `plausible_floor_lnorm`, `rubber_stamp_z` (1.0,
  calibrated on synthetic data) and `ab_fast_catch_max` added; registry sources may now be "calibrated on synthetic data".
- Evaluation: selection on five calibration seeds with a misattribution cap; held-out cohort opened once; Wilson
  and bootstrap intervals; PPV and alert burden (Strategy A); floor and ceiling baselines (Strategy B); verdicts for
  19 pre-registered criteria (14 passed); exploratory post-hoc breakdown of floor versus rule by archetype.
- Exploratory imitator-crossover analysis (`exploratory_imitator_crossover.csv`) and a future-work plan built
  on the style-editor and Strategy B results.
- 99 unit tests (M1-M3).

## [0.3.0] - 2026-12-25 - Milestone 3
- Offline advisor `ux_advisor_agent.py` with evidence locking, anti-apophenia (`NO_ACTIONABLE_ANOMALY`) and schema
  validation; Phase 2 LLM connectors must pass the same validator.
- Evaluation module (the only reader of labels): threshold selection on a calibration cohort, held-out confusion,
  ROC and AUC per alert, calibration-set upper bound, N × effect recovery contour, ±30% sensitivity, two figures.
- `detection.rubber_stamp_lnorm` 0.35 → 0.65, selected on synthetic data (decision A). Automation-bias detection
  15% → 68% on the held-out cohort, with no false alarms on calibrated sessions.
- Detector evidence now cites the low-latency turns of `OVERLOAD_FATIGUE` and the rubber-stamp turns of
  `AUTOMATION_BIAS_RISK`, so the advisor can count coherent turns.
- CLI: `advise`, `evaluate`. 83 unit tests.

## [0.2.0] - 2026-12-25 - Milestone 2
- Markers: L_norm, word-level edit ratio, Beta-Binomial catch rate with severity weights, Dirichlet-smoothed
  windowed entropy, vigilance slope on log(L_norm) with warm-up excluded, Spearman psychometric alignment.
- Detection: two-pass robust cohort reference, one-sided EWMA/CUSUM drift signal, six tests per session under
  Benjamini-Hochberg (Benjamini-Yekutieli optional), four convergent-evidence alerts with evidence citations.
- Operational metrics: wasted token ratio, net time saved against the simulated reference, verification overhead,
  abandonment by alert.
- CLI: `detect`. Registry: drift, band and reference-rate parameters added.
- Fix found by cross-version testing: an exact linear fit returned p = 0.5 for decline instead of 0.
- 60 unit tests.

## [0.1.0] - 2026-12-25 - Milestone 1
- Synthetic telemetry simulator producing five files: `events.jsonl`, `turns.csv`,
  `seeded_errors.csv`, `sessions.csv` and `labels.csv`.
- Four archetypes with per-turn effects: calibrated, overload (fatigue), automation bias, under-reliance.
- Parameter registry `config/parameters.json` with value, unit, source, date and note for every constant.
- Loaders, schema and consistency validation, and the label barrier (`LabelLeakageError`).
- CLI: `simulate` and `validate`.
- 32 unit tests, including determinism, no-network, label-barrier and injected-effect checks.
