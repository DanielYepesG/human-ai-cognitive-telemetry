# Pre-registration v1.4 — Human-AI Interaction Telemetry & Cognitive UX Pipeline

Author: Daniel Augusto Yepes Gutiérrez · Written 2026-12-25 · Repository version at writing: v0.6.0

**Status of this document.** This file is written *before* any v1.4 code exists and before any v1.4
held-out cohort is simulated. It is committed to a GitHub repository so that the commit timestamp,
not the author's word, shows when it was fixed. Its SHA-256 is recorded in the commit message and in
`CHANGELOG.md`. Any later deviation from this text will be listed in the v1.4 report as a deviation.

**Why v1.4 exists.** An independent audit of v0.5.0 (19 findings, none critical) found that two
within-session p-values are anti-conservative under the simulator's autocorrelated noise (F7, F8),
that rejected reformulation turns were counted as caught errors (F6), and that the plausibility
floor was described as "faster than 300 wpm" while it was applied to weighted latency, where it means
about 167 wpm on proposals (F2). It also found that the v1.2 held-out cohort was a favourable draw for
automation bias (63% against 44.5% on calibration and about 47% on fresh cohorts, F1). v1.2 rules
stay as they were for v1.2; v1.4 is a new version evaluated on new seeds.

The v1.2 pre-registration (brief v1.2, Section 11.1) is described from now on as "specified in
advance (author's record)", because it was not timestamped externally.

## 1. Rule changes (the only changes to detection)

**R1. Vigilance slope p-value robust to autocorrelation (F7).** The one-sided p-value for a declining
slope of log(L_norm) on turn (warm-up excluded) is computed by one of three methods, chosen in
Section 3 on calibration cohorts only:
- (a) Prais-Winsten AR(1) feasible GLS, with φ estimated from OLS residuals and clipped to [−0.95, 0.95],
  one-sided t-test on the transformed regression (df = n − 2);
- (b) OLS slope with a Newey-West (Bartlett) HAC standard error, lag L = max(1, ⌊n^(1/3)⌋),
  one-sided t-test (df = n − 2);
- (c) block permutation: the post-warm-up series is cut into consecutive blocks of 3 turns (the last
  block may be shorter), block order is permuted 999 times with a per-session seed derived from the
  session id (CRC-32), and p = (1 + #{permuted slope ≤ observed slope}) / 1000.

**R2. Entropy-rise test by turn permutation (F8).** The statistic is smoothed normalized entropy of
the late half minus the early half (post-warm-up turns, early half = first ⌊n/2⌋), with the existing
Dirichlet(0.5) smoothing over the six micro-event types. Turns, not events, are permuted between the
halves 999 times with the per-session seed; p = (1 + #{permuted statistic ≥ observed}) / 1000. This
replaces the event-level chi-square.

**R3. Unresolved errors are not catches (F6).** A seeded error on a turn that contains a regenerate
event and ends in reject is *unresolved*: it counts as neither caught nor missed in the catch-rate
decline test, the session catch-rate posterior and the fast-turn catch posterior.

**R4. Plausibility floor on unweighted reading time (F2).** A proposal or correction turn can be
"fast" only if t_verify / (T_motor + words / reading_rate) < 238/300 ≈ 0.79, i.e. faster than reading
the output once at the top of the typical adult range (Brysbaert, 2019). Turn-type and structure
weights and verify_factor are not applied to this ratio. The relative cut (robust z < −rubber_stamp_z)
is unchanged.

Nothing else in the detection rules changes. Known rule gaps found by the audit's adversarial sessions
(regenerate-then-accept loops, plain reject runs without regenerate, one uptick inside a refinement,
a single missed error deciding automation bias) are documented as limits, not fixed in v1.4.

## 2. Advisor-level reporting (F5)

The detection criterion is evaluated at the **delivered** level: an alert counts only if it cites at
least two distinct turns (the advisor's anti-apophenia rule). Detector-level rates are also reported.

## 3. Calibration (seeds 101–105, 300 sessions each, default mix)

1. **Slope method (R1).** On calibrated sessions only, compute the share with p < 0.05 under each method.
   Choose the method whose rate is closest to 5% among those ≤ 6%; ties go to (a), then (b), then (c).
   If none is ≤ 6%, choose the method with the lowest rate and report that the target failed.
2. **rubber_stamp_z.** With the chosen slope method, grid 0.5, 0.75, 1.0, 1.25, 1.5, 2.0. Highest mean
   delivered AUTOMATION_BIAS_RISK detection subject to mean false alarms on calibrated sessions ≤ 5%
   and mean pooled misattribution (the alert on any archetype other than automation bias and calibrated,
   decoys included) ≤ 5%. Ties go to the larger value; if nothing is feasible, take 2.0 and report it.
   The worst single-archetype misattribution is also reported.

## 4. Held-out evaluation (opened once)

- **Main held-out set:** seeds 401, 402, 403, 300 sessions each (900 sessions), default mix, pooled.
  Per-seed results are reported to show variability.
- **Sensitivity:** on seed 401 only. Each numeric analysis parameter ×0.7 and ×1.3 *individually*,
  including each key of w_interaction, w_structure and severity_weights separately; integer parameters
  (warmup_turns, entropy_window_turns, thrashing_min_run, ewma_baseline_turns) −1 and +1.
- **Recovery contour:** same grid as v1.2 (N 10–50 × effect 0–10%), background 60% calibrated and 40%
  decoys, seed 404.
- **Exploratory (labelled post hoc in all outputs):** floor-versus-rule rates by archetype and the
  imitator crossover with 95% bootstrap intervals.

## 5. Success criteria (pooled held-out set)

Each criterion is reported twice: **pass** on the point estimate, and **robust pass** when the whole 95%
interval (Wilson for rates, bootstrap otherwise) lies on the passing side.

| # | Criterion | Threshold |
|---|---|---|
| 1 | False alarms of any alert on calibrated sessions | ≤ 10% |
| 2 | Each decoy's rate on the alert it imitates | ≤ 15% |
| 3 | Delivered detection of each target archetype by its own alert | ≥ 40% |
| 4 | Fatigue false alarms at zero effect, worst contour cell | ≤ 5% |
| 5 | PPV of each alert at 10% prevalence | ≥ 50% |
| 6 | Alert burden with no affected users | ≤ 10 per 100 sessions |
| 7 | Rule beats its single-feature floor (bootstrap 95% interval of the J difference > 0) | per alert |
| 8 | Calibrated false-positive rate of the vigilance test at nominal 5% | ≤ 6% |
| 9 | Calibrated false-positive rate of the entropy-rise test at nominal 5% (one-sided) | ≤ 6% |

The 70% screening tier is reported, not counted. A criterion that fails is reported as failed and is not
repaired by tuning on the held-out set.

## 6. What v1.4 will not claim

Everything remains synthetic. The rules are calibrated against the simulator's own assumptions. No
statement about real people or about specific commercial AI products will be made.
