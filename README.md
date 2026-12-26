# Human-AI Interaction Telemetry & Cognitive UX Pipeline

A reproducible pipeline that turns Human-AI interaction telemetry into **behavioral markers** of
cognitive overload, trust miscalibration (automation bias versus under-reliance) and interface
friction. It is validated by **parameter recovery** on synthetic data with known injected effects and
**decoy users** built to fool each alert, under a protocol specified in advance, and it has been through an
**independent audit** (summarised below).

> **Status: v0.7.1.** Rules v1.4, evaluated under a protocol pre-registered on GitHub before its code existed
> (commit `9b92a1c`), and corrected after a second independent audit. **13 of 21 pre-registered criteria passed on point estimates, 11 robustly.** The v1.2 evaluation
> is archived in `docs/evaluation_v1.2/`.

## What this project claims, and what it does not
- **Claims:** on synthetic data, the pipeline recovers injected effects with the detection rates, false-alarm
  rates and intervals reported below, against decoys designed to imitate each alert.
- **Does not claim:** that these markers measure overload or trust in real people. That needs a consented
  empirical study. Default parameters are cited values, explicit assumptions or values calibrated on synthetic
  data, and each is labelled as such.

## Quickstart
```bash
pip install -r requirements.txt
python -m src.pipeline simulate --out data/demo --sessions 40 --seed 7
python -m src.pipeline validate --data data/demo
python -m src.pipeline detect --data data/demo --out outputs/demo
python -m src.pipeline advise --detections outputs/demo --out outputs/demo/advice.jsonl
python -m src.pipeline evaluate --out outputs/evaluation      # v1.4 protocol, about 21 minutes on 2 cores
python -m src.pipeline evaluate --protocol v1.2 --out outputs/v12   # reproduces the archived v1.2 evaluation
python -m unittest discover -s tests -t .
```
The notebook `notebooks/Cognitive_UX_Telemetry_Demo.ipynb` runs the whole pipeline on 60 sessions in seconds and
reads the shipped evaluation from `docs/evaluation/`.

## Data architecture
| File | Grain | Read by |
|---|---|---|
| `events.jsonl` | micro-event (ms), with edit character ranges | metrics |
| `turns.csv` | turn: type, tokens, structure, verification time, output and final text | metrics |
| `seeded_errors.csv` | seeded error: character span and severity (experimental design) | metrics |
| `sessions.csv` | session: pseudonym, completion, NASA-TLX subset, trust, simulated reference time | metrics |
| `labels.csv` | ground truth: archetype, fatigue onset and effect sizes | **evaluation only** |

**Label barrier.** `load_dataset()` never reads `labels.csv`; a static test checks that no analysis module
references it. Analysis entry points carry a `@label_free` guard against *accidents*: it matches label names in
any case or punctuation, looks inside lists, dicts, Series and index names, and holds Datasets to an allow-list of
schema columns. It is not a security boundary: code that reads `labels.csv` itself is not stopped.

## Simulated users
**Target archetypes**
- **Overload:** after an onset turn, true verification latency is multiplied by `exp(-effect × (turn − onset))`
  (defined per turn, independent of session length), catch probability falls with it, micro-events become more
  varied and reformulation loops appear.
- **Automation bias:** much faster inspection and fewer caught errors on proposal and correction turns.
- **Under-reliance:** slower inspection and heavy rewriting of correct outputs.
- **Calibrated:** none of the above.

**Heterogeneity, for every user:** own reading rate (mean 238 wpm, SD 31, so ±2 SD spans the 175–300 wpm typical
range in Brysbaert, 2019), own baseline, AR(1) noise across turns, distraction pauses on 5% of turns, and slower
warm-up turns.

**Decoys** (labelled, always negatives): each imitates one alert without its substance.

| Decoy | Imitates | What it does |
|---|---|---|
| `learner` | `OVERLOAD_FATIGUE` | gets faster with practice; catch rate and interaction mix (nearly) unchanged |
| `fast_expert` | `AUTOMATION_BIAS_RISK` | fast on every turn but catches 95% of seeded errors |
| `style_editor` | `UNDER_RELIANCE_FRICTION` | edits 40–60% of turns at edit ratio 0.15–0.35, normal latency |
| `explorer` | `PROMPT_THRASHING_LOOP` | regenerates to compare options, then usually accepts |

Default mix: calibrated 25%, each target archetype 15%, each decoy 7.5%.

## Markers
| Marker | Definition |
|---|---|
| `l_norm` | verification time / T_expected (reading rate, turn type, structure, motor overhead) |
| `edit_ratio` | 1 − word-level `difflib` similarity between output and final text |
| catch rate | Beta-Binomial posterior (mean and 90% credible interval) of caught seeded errors, severity-weighted |
| `window_entropy` | Shannon entropy of micro-event types over 4-turn windows, Dirichlet(0.5)-smoothed, normalized to [0, 1] |
| vigilance slope | OLS slope of log(L_norm) on turn, warm-up excluded; one-sided p for decline by block permutation (v1.4; plain OLS t-test in v1.2) |
| `l_read` | verification time / one unweighted read of the output at 238 wpm plus motor overhead (v1.4) |
| psychometric alignment | Spearman ρ with NASA-TLX (mental, frustration) and trust, with a Fisher-z interval |

## Detection
- **Cohort reference:** median and MAD of log(L_norm) per turn type, two-pass trimmed at |z| > 2.5; rate
  references are medians over sessions, floored at 0.02.
- **Within session:** one-sided EWMA (or CUSUM) on the cohort z-score, reported as the drift-signal turn.
- **Six tests per session** under Benjamini-Hochberg at q = 0.10 (Benjamini-Yekutieli optional).
- **Alerts need convergent evidence:**

| Alert | Fires when |
|---|---|
| `OVERLOAD_FATIGUE` | vigilance decline survives FDR **and** entropy rises (turn-permutation test, v1.4) or catch rate falls (p < 0.10) |
| `AUTOMATION_BIAS_RISK` | excess of *fast* proposal/correction turns survives FDR, where fast means robust z < −1.25 **and** `l_read` < 0.79, i.e. faster than reading the output once at 300 wpm (v1.4); **and** a fast turn missed a medium or critical error; **and** the catch-rate posterior on fast turns is below 0.5. *History:* in v1.2 the 0.79 floor was applied to weighted L_norm, where it meant about 167 wpm on proposals (audit F2). |
| `UNDER_RELIANCE_FRICTION` | rewrite excess on clean turns survives FDR **and** a one-sided Wilcoxon test that clean-turn latency sits above the cohort gives p < 0.10 |
| `PROMPT_THRASHING_LOOP` | thrash excess survives FDR **and** a run of ≥ 3 loop turns; falling rewrites that end in accept are refinement |

**Fatigue complacency.** If the fast missed errors appear only after the drift signal while fatigue also fires,
the session gets `OVERLOAD_FATIGUE` with `sub_flag = fatigue_complacency`, not `AUTOMATION_BIAS_RISK`.

**Unresolved errors (v1.4).** A seeded error on a turn that regenerates and ends in reject counts as neither caught
nor missed (audit F6).

## Offline advisor
`advise` turns each session's anomaly dictionary (alerts, evidence, test results, operational metrics; never raw
logs or text) into an `AdvicePayload`. `validate_payload` checks every payload, offline or from the optional
Phase 2 LLM connector:
- **Evidence locking:** every number in the text comes from the anomaly dictionary in a fixed format; numbers in
  words or scientific notation are refused; every turn mentioned and every citation must exist in the evidence;
  only alerts the detector raised may be named, in the list or the prose; confidence may not exceed what the
  adjusted p-values support.
- **Anti-apophenia:** every reported alert needs at least two distinct cited turns (since v0.6.0 the validator
  enforces this for LLM payloads too; audit F4). The offline advisor drops weaker alerts and, with none left,
  returns `NO_ACTIONABLE_ANOMALY`, which must carry confidence "low". Since v0.7.1 a payload may not drop a
  coherent alert the detector raised (second audit, G10).
- **Schema validation**, including the exact citation fields.

Known limits: the lock checks that numbers and turns *come from* the input, not that the prose uses them with the
right meaning (a small integer that appears anywhere in the input passes), and it cannot judge prose such as "this
alert should be dismissed". Its patterns (turn mentions with "#", "no.", "and", "to" or ranges; alert names in any
case or spacing; numbers in words, fractions and unit suffixes) are a guard, not a parser.

## Evaluation v1.4 (pre-registered)
`PREREGISTRATION_v1.4.md` (SHA-256 `8ea75e20…`) was committed to GitHub as `9b92a1c` before any v1.4 code existed.
The commit was made through GitHub's web interface, so its date comes from GitHub's servers, and it becomes
checkable by anyone when this repository is public; until then it is the author's claim (second audit, G17). An
external registry (OSF, Zenodo) would be stronger in future. Synthetic data only. Held-out set: seeds 401–403, 900
sessions, opened in full once, after a 60-session smoke test (see deviations). Every rate has a 95% interval;
"robust" means the whole interval is on the passing side.

**Deviations** (all in `docs/evaluation/v14_evaluation_report.json`):
- *Implementation error, fixed in v0.7.1 (second audit, G1).* The block-permutation slope test did not count ties,
  so the permutation that reproduces the observed order was often missed, against the pre-registered formula. Ties
  are now counted. The rule is unchanged; all outputs were regenerated, no verdict changed, and the pre-fix outputs
  are in `docs/evaluation_v1.4_prefix/`.
- A smoke test during development simulated the first 60 sessions of seed 401 and printed only aggregate pass
  counts; nothing was changed afterwards. Quick mode now uses seeds 901–905, and full runs refuse any size other than
  300 sessions per seed, which would also simulate held-out seeds.
- The crossover bootstrap uses 1,000 draws (300 in v0.7.0). Test settings (`n_permutations`, `block_length`) were
  left out of the sensitivity analysis.
- Interpretations of points the text left open: selection and criteria levels (detector or delivered), criteria 8–9
  use raw p-values, the per-session seeding scheme.

**Calibration (seeds 101–105).**
- *Slope test (R1).* False-positive rate at p < 0.05 on 361 calibrated sessions: block permutation 3.9% (4.2% before
  the tie fix), Prais-Winsten 6.4%, OLS 6.9%, Newey-West HAC 10.0%. Only block permutation was within the 6% target,
  so it was chosen. (Small-sample HAC was the worst of the four.)
- *Fast-turn cut.* Delivered automation-bias detection was 20.5% for every value from 0.5 to 1.25: with the
  corrected floor (R4) the floor, not the relative cut, decides which turns are fast. Ties go to the larger value:
  `rubber_stamp_z` = 1.25.

**Held-out results, delivered level** (what the advisor reports; rate and 95% Wilson interval):

| True archetype (n) | OVERLOAD_FATIGUE | AUTOMATION_BIAS_RISK | UNDER_RELIANCE_FRICTION | PROMPT_THRASHING_LOOP |
|---|---|---|---|---|
| calibrated (225) | 0% [0–2] | 0% [0–2] | 0% [0–2] | 0% [0–2] |
| **overload (133)** | **35% [27–43]** | 1% | 0% | **50% [42–59]** |
| **automation bias (143)** | 1% | **19% [13–26]** | 0% | 0% |
| **under-reliance (125)** | 0% | 0% | **98% [94–100]** | 2% |
| learner (68) | 4% [2–12] | 0% | 0% | 0% |
| fast expert (67) | 1% | 1% [0–8] | 0% | 0% |
| style editor (65) | 0% | 0% | 31% [21–43] | 3% |
| explorer (74) | 0% | 0% | 0% | 0% [0–5] |

At detector level (before the advisor's two-turn rule) fatigue is 43% [35–51]; the other rates are unchanged.
Per seed, delivered detection was stable: fatigue 33–36%, automation bias 17–20%, under-reliance 98–100%,
thrashing 45–57%.

**Pre-registered criteria: 13 of 21 passed on point estimates, 11 robustly.**

| # | Criterion | Result (95% interval) | Verdict |
|---|---|---|---|
| 1 | Any alert on calibrated ≤ 10% | 0.4% [0.1–2.5] | robust pass |
| 2 | Decoy on the alert it imitates ≤ 15% | learner 4%, fast expert 1.5%, explorer 0%; **style editor 31% [21–43]** | 3 robust passes, 1 fail |
| 3 | Delivered detection ≥ 40% | under-reliance 98%, thrashing 50% [42–59]; **fatigue 35% [27–43], automation bias 19% [13–26]** | 2 robust passes, 2 fails |
| 4 | Fatigue at zero effect ≤ 5% (worst cell, detector level) | 0/40 (upper limit 8.8%) | pass, not robust |
| 5 | PPV at 10% prevalence ≥ 50% | fatigue 84%, automation bias 89%, under-reliance 81%, thrashing 90% | 4 robust passes |
| 6 | Alert burden, no affected users ≤ 10 per 100 | 5.6 [3.6–7.6] | robust pass |
| 7 | Rule beats single-feature floor (detector level) | fatigue −0.12, automation bias −0.20, thrashing −0.12 (all intervals below 0); under-reliance +0.02 [−0.01, 0.04] | 0 of 4 |
| 8 | Vigilance test false positives ≤ 6% | **8.0% [5.1–12.3]** | fail |
| 9 | Entropy test false positives ≤ 6% | 4.0% [2.1–7.4] | pass, not robust |

**Compared with v1.2 (corrected after the second audit, G3–G5).**
- *Specificity stayed high; no difference from v1.2 is statistically clear.* Calibrated false alarms were 0 of 77
  in v1.2 and 1 of 225 here; learner (3/22 → 3/68) and fast-expert (1/22 → 1/67) imitation are lower but within
  noise. PPV rose for fatigue (68% → 84%) and fell for thrashing (100% → 90%) and slightly for automation bias
  (90% → 89%).
- *Automation bias, like for like.* The v1.2 held-out 63% was a favourable draw; the fair comparison is its
  calibration mean of 44.5% against 19% here (on fresh data the auditor measured about 41% under v1.2 and 26% under
  v1.4). The floor (R4) explains part of the loss, not all: biased users are below 0.79 on 28% of proposal and
  correction turns; with the floor on, the fast-turn test passes FDR in 52% of biased users (75% without), and then
  requiring a missed medium or critical error takes that to 28% (46% without), about as large a step as the floor.
- *Vigilance test.* Per held-out seed it gave 5.6% (4/72), **14.1% (11/78)** and 4.0% (3/75)
  (`v14_test_fpr_per_seed.csv`). On 9,689 fresh calibrated sessions the auditor measured 6.05% [5.6–6.5]: the 8.0%
  is mostly sampling, but there is a real excess of about one point, because 3-turn blocks do not absorb all of the
  AR(1) autocorrelation (the excess disappears with no autocorrelation). The true rate sits on the 6% threshold, so
  criterion 8 is close to a coin toss; it failed and stays failed.
- *Fatigue is below 40% when delivered,* as in v1.2.

![ROC](docs/figures/roc_by_alert.png)

The under-reliance AUC shows as 1.00 [1.00, 1.00]: with perfect separation a percentile bootstrap has no width, so
that interval is degenerate (F19).

**Strategy B.** On 900 sessions no rule beats its single-feature floor in pooled Youden J. The "ceiling"
(healthy-only reference) is at or below the floor for all four alerts and equals the rule for two, so it is not a
ceiling here (F16). By archetype the trade is clear (exploratory, post hoc):

| Rate on | Floor | Rule |
|---|---|---|
| learner → `OVERLOAD_FATIGUE` | 31% | 4% |
| fast expert → `AUTOMATION_BIAS_RISK` | 27% | 1% |
| overload → `AUTOMATION_BIAS_RISK` | 23% | 1% |
| style editor → `UNDER_RELIANCE_FRICTION` | 69% | 31% |
| explorer → `PROMPT_THRASHING_LOOP` | 11% | 0% |
| *target* overload → fatigue / automation bias → automation bias | 59% / 45% | 43% / 19% |

The rules buy specificity against decoys and lose sensitivity on targets. The imitator crossover (exploratory, 1,000
bootstrap draws) is 4% [0–12] for under-reliance and 56% [29–92] for fatigue; for automation bias and thrashing the
rule never wins in most draws (61% and 76%).

![Baselines](docs/figures/baselines_youden_j.png)

**Recovery contour** (seed 404; 40 fatigued among 60 background sessions, 40% decoys):

![Recovery contour](docs/figures/recovery_contour.png)

- *Minimum session length.* At 10 turns fatigue cannot fire: with 3-turn blocks there are only a few block orders,
  so the slope p cannot get small enough (0 of 240 there since the tie fix). At 12–13 turns the smallest possible p
  is about 0.04. Treat about 15 turns as the minimum (G13).
- *A drop that v1.4 introduced (G2).* At 50 turns detection falls from 82% (4% per turn) to 45% (10% per turn);
  v1.2 detected 92.5% in that cell. The cause is the new entropy test (R2), not a degenerate session: with strong,
  early fatigue the early half is already scattered and the late half is at its maximum, so the late-minus-early
  difference shrinks. The auditor restored 93% by undoing R2 alone; only 1% of late turns were at the 300 ms floor.
  Changing R2 needs a new pre-registration (future work 4).
- Background sessions got an alert of any type 6% of the time.

**Sensitivity (seed 401; each numeric analysis parameter ×0.7 and ×1.3 on its own, integers ±1; the two test
settings were not varied).** Delivered fatigue stayed within 31–40% and under-reliance within 93–100%. Automation bias
moved from 2% to 35%, thrashing from 31% to 62%. The largest single movers were the reading rate and tokens per word
(they now set the absolute floor), the plausibility floor itself and the minimum loop run. False alarms stayed at
0–4% on calibrated and 2–9% on calibrated-plus-decoy sessions.

**Known limits.**
- Automation-bias detection depends on an absolute floor that most simulated biased turns do not cross, and on a
  missed-error condition that removes about as much again.
- The style-editor decoy still fools the under-reliance alert (31%).
- The vigilance test is about one point too liberal under the simulator's AR(1) noise (criterion 8).
- *The fatigue rule is entropy-only in practice (G7).* Its "or catch rate falls" branch reached p < 0.10 in 2 of 344
  fresh overload sessions and decided 1 alert (entropy decided 138); R3 leaves it even less data.
- `window_entropy` and the drift chart are reported but do not decide whether fatigue fires (F17).
- Sessions shorter than about 15 turns cannot get a fatigue alert (G13).
- Rule gaps found by the first audit's adversarial sessions are documented, not fixed (regenerate-then-accept loops,
  plain reject runs, a refinement with one uptick, a single missed error deciding automation bias).
- Detection outputs are deterministic on one machine; across machines one ROC row differed before the tie fix.

## Evaluation v1.2 (archived)
`docs/evaluation_v1.2/` and `docs/figures/v1.2/`. Specified in advance but not externally timestamped (audit F11);
one held-out cohort (seed 202, 300 sessions), later reused for exploratory tables. 14 of 19 criteria passed at
detector level. Its headline automation-bias rate (63%) was a favourable draw: the calibration mean was 44.5% and
the auditor measured about 47% on 4,500 fresh sessions. Fatigue was 44% at detector level and 35% delivered. Its
0.79 floor was applied to weighted latency and never took effect.

## Independent audit (v0.5.0)
An independent review reproduced every shipped number, confirmed the determinism and the formulas, found no label
reaching a detection decision, and measured 0.8% false alarms of any alert on 4,500 fresh sessions of all types
(1,115 of them calibrated). It reported 19
findings, none critical: 13 important, 6 minor. v0.6.0 corrected the wording and the advisor guardrails
(F4, F13–F15) without changing any detection decision; v1.4 addressed the detection issues (F2, F6–F8) under a
timestamped pre-registration. 

## Second independent audit (v0.7.0)
A second review (a new session, given the first report as a file) found no critical issue and no pre-registered
verdict that changes under any correction it tested: 8 important and 10 minor findings. It reproduced the v1.2
evaluation fully and the v1.4 evaluation except one row of the ROC file, explained by its main finding: the
block-permutation slope test did not count ties, against its pre-registered formula (G1). v0.7.1 fixes that
(declared as a deviation; pre-fix outputs kept in `docs/evaluation_v1.4_prefix/`), adds tests for the v1.4
evaluation code (G6), tightens the advisor validator (G8–G10) and corrects the explanations below that the data did
not support (G2–G5). It also could not verify the pre-registration timestamp (G17): see the note under Evaluation
v1.4. Changes to R2, the block length or the automation-bias rule would need a new pre-registration and new seeds.

## Parameter registry
Every constant lives in `config/parameters.json` with value, unit, source, date and note. Sources are of three
kinds: cited (DOI), `assumption`, or calibrated on synthetic data. The reading rate comes from Brysbaert (2019,
doi:10.1016/j.jml.2019.104047); the 0.79 floor is derived from it (see the correction above); `rubber_stamp_z` is
calibrated on synthetic data; everything else is an assumption. The `simulator` section is the ground truth;
`detect` and `turn_features` work only on the analysis view of the registry, so it cannot reach them (since v0.6.0).

## Reproducibility
Same seed and arguments give byte-identical files, both for the simulated data and for the detection outputs
(floats in `anomalies.json` are rounded to 10 significant digits). Tested on Python 3.11 (numpy 1.24, pandas 2.0,
scipy 1.10, matplotlib 3.7) and Python 3.13 (numpy 2.5, pandas 3.0). No network access.

## Data governance
Synthetic data only; no real telemetry is ever committed. Real-world use requires informed consent, purpose
limitation and data minimization; users appear only as pseudonyms; results are reported in aggregate.
**Not for evaluating individual employee performance.** Seeded errors are only ethical inside a consented study.

## Future work
**1. Separate style edits from distrust edits (from the style-editor result).** The style-editor decoy fools
`UNDER_RELIANCE_FRICTION` 31–35% of the time (v1.4 and v1.2) because a word-level edit ratio cannot tell a tone rewrite from a
content correction. Classifying edits as *form* (tone, register, warmth, length) or *content* (facts, logic,
numbers) would fix the alert and open a research question: whether users systematically rewrite formal outputs
toward a warmer register, and whether that preference for warmth travels with tolerance for agreeable but wrong
answers. That needs real, consented data and must keep three things apart: empathy (tone), sycophancy (agreeing
with the user) and confabulation (stating false content).

**2. Report detection as a function of population composition (from the Strategy B result).** Whether a
convergent rule is worth its sensitivity cost depends on how common its imitator is. The exploratory crossover
moved between evaluations (v1.2: under-reliance 5%, automation bias 18%, fatigue 41%; v1.4: under-reliance 4%
[0–12], fatigue 56% [30–92], automation bias and thrashing mostly never), which is itself the point: a single fixed
mix cannot answer it. A future evaluation should pre-register a sweep over composition.

**3. Revisit the automation-bias model and rule (from v1.4).** Simulated biased users are fast relative to the
cohort, but only 28% of their proposal and correction turns are faster than one read at 300 wpm (second audit), so
a physically meaningful floor removes most of their fast turns; requiring a missed medium or critical error costs
about as much again. Either the simulator's model of automation bias, the floor, or both need a principled revision, pre-registered
before it is tested.

**4. Separate the entropy test from fatigue saturation (from the second audit).** The turn-permutation entropy
test compares the two halves of a session; with strong, early fatigue both halves are already scattered and the
difference shrinks (see the contour). A split anchored on the drift signal is one candidate, to be pre-registered.

**5. Richer user traits.** Per-user traits as continuous parameters in a hierarchical model, one at a time, each
with its own recovery check: reading-speed profile, query domain and stakes, requested level of detail, feedback
habit, domain expertise, prior trust in AI and time pressure (brief v1.3, Section 17). This is where (1) and (2)
meet: traits such as feedback habit decide how much a real population looks like the decoys, and so how often
each rule pays off.

## License
MIT. Author: Daniel Augusto Yepes Gutiérrez.
