# O6: final results on the test split

Scored once on 29 Dec 2026. These are the thesis's fair results. The 83 test matches (280 goals) were never used to train a model, choose a setting, choose a threshold or make any design decision.

This file goes with `thesis_progress_summary.md`, which describes the method and every validation result.

## 1. What was frozen before the test matches were scored

Everything was taken exactly as saved after validation:
- **The trained models.** These are the three 31-feature models and the three YAMNet models, each trained on the 240 train matches with its cross-validated settings.
- **Each model's threshold,** chosen on the 79 validation matches.
- **The window setup:** 4 s windows, a new one every 2 s, no neighbours, no smoothing.
- **Feature scaling:** z-score within each match.
- **Score scaling:** per match, median-to-max.
- **Event rules:** an event at the first window of a stretch above the threshold, with events less than 60 s apart merged.
- **The loudness baseline:** its own threshold (0.96) and its own 0–1 loudness curve, unchanged since O3.

**Check that the frozen pipeline was the tuned one:** just before scoring the test matches, every model re-scored the 79 validation matches and reproduced its saved validation result exactly, match by match. The baseline did too.

**Scoring was unchanged:** a detection within ±5 s of a goal is a hit, with one hit per goal. Precision, recall and F1 are computed per match, then averaged over the 83 matches. The 95% ranges come from a paired bootstrap over matches (10,000 resamples, seed 0).

Code: `after_experiment/test_o6.py`. Outputs: `after_experiment/results/test/`.

## 2. Main results (83 test matches, 280 goals)

| Model | Threshold | Val F1 | **Test F1** (95% range) | Test − val | Precision | Recall | Goals found | False alarms | Events per match | Matches with F1 = 0 |
|---|---|---|---|---|---|---|---|---|---|---|
| Loudness baseline (O3) | 0.96 | 0.345 | **0.365** (0.307 to 0.424) | +0.020 | 0.433 | 0.463 | 116 | 346 | 5.6 | 17 |
| 31 features, logistic regression | 0.79 | 0.597 | **0.573** (0.520 to 0.624) | −0.025 | 0.601 | 0.659 | 171 | 154 | 3.9 | 4 |
| 31 features, random forest | 0.75 | 0.577 | **0.592** (0.537 to 0.645) | +0.015 | 0.619 | 0.650 | 172 | 119 | 3.5 | 3 |
| 31 features, SVM | 0.72 | 0.550 | **0.537** (0.485 to 0.590) | −0.012 | 0.519 | 0.677 | 182 | 214 | 4.8 | 4 |
| YAMNet, logistic regression | 0.68 | 0.515 | **0.519** (0.467 to 0.571) | +0.004 | 0.496 | 0.675 | 174 | 246 | 5.1 | 3 |
| YAMNet, random forest | 0.74 | 0.517 | **0.544** (0.486 to 0.602) | +0.027 | 0.537 | 0.639 | 165 | 182 | 4.2 | 6 |
| YAMNet, SVM | 0.75 | 0.490 | **0.520** (0.467 to 0.576) | +0.030 | 0.541 | 0.616 | 153 | 191 | 4.1 | 5 |

Every model produced at least one event in every test match.

## 3. Comparisons on the test matches

F1 difference match by match (row model minus the model it is compared with), with its 95% range. "Clearly" means the whole range is on one side of zero.

**Against the loudness baseline:**

| Model | F1 difference (95% range) | Better / worse matches | Verdict |
|---|---|---|---|
| 31 features, LR | +0.208 (+0.137 to +0.277) | 55 / 15 | clearly better |
| 31 features, RF | +0.227 (+0.158 to +0.295) | 59 / 18 | clearly better |
| 31 features, SVM | +0.173 (+0.111 to +0.235) | 51 / 23 | clearly better |
| YAMNet, LR | +0.154 (+0.089 to +0.222) | 48 / 24 | clearly better |
| YAMNet, RF | +0.179 (+0.105 to +0.254) | 51 / 24 | clearly better |
| YAMNet, SVM | +0.155 (+0.087 to +0.229) | 47 / 29 | clearly better |

**Between the 31-feature models:**

| Comparison | F1 difference (95% range) | Better / worse | Verdict |
|---|---|---|---|
| RF vs LR | +0.019 (−0.034 to +0.074) | 34 / 34 | no clear difference |
| SVM vs LR | −0.035 (−0.080 to +0.009) | 18 / 39 | no clear difference |
| SVM vs RF | −0.054 (−0.107 to −0.001) | 26 / 45 | clearly worse |

**YAMNet against the 31 features, same model type:**

| Comparison | F1 difference (95% range) | Better / worse | Verdict |
|---|---|---|---|
| YAMNet LR vs 31-feature LR | −0.054 (−0.113 to +0.006) | 29 / 46 | no clear difference |
| YAMNet RF vs 31-feature RF | −0.048 (−0.119 to +0.023) | 31 / 44 | no clear difference |
| YAMNet SVM vs 31-feature SVM | −0.017 (−0.079 to +0.047) | 33 / 42 | no clear difference |

**YAMNet against the best test model (31-feature RF, 0.592):**

| Comparison | F1 difference (95% range) | Verdict |
|---|---|---|
| YAMNet LR vs 31-feature RF | −0.073 (−0.138 to −0.004) | clearly worse |
| YAMNet RF vs 31-feature RF | −0.048 (−0.119 to +0.023) | no clear difference |
| YAMNet SVM vs 31-feature RF | −0.072 (−0.141 to −0.000) | clearly worse |

**Between the YAMNet models:**

| Comparison | F1 difference (95% range) | Verdict |
|---|---|---|
| RF vs LR | +0.025 (−0.031 to +0.080) | no clear difference |
| SVM vs LR | +0.001 (−0.031 to +0.033) | no clear difference |
| SVM vs RF | −0.024 (−0.081 to +0.033) | no clear difference |

All 21 pairs, with exact numbers, are in `after_experiment/results/test/test_pairs.csv`.

## 4. What the test results show

1. **Learning from crowd sound clearly beats a loudness threshold on unseen matches.** All six models beat the baseline on test, by +0.15 to +0.23 F1. The baseline scored 0 in 17 of 83 matches, the models in only 3–6.
2. **The validation results hold up.** Test F1 is within −0.025 and +0.030 of validation F1 for every model. So tuning many choices on the same 79 validation matches did not inflate the results noticeably.
3. **The best test model is the 31-feature random forest (0.592),** with the 31-feature logistic regression second (0.573). On validation the order was reversed. The two are not clearly different on either split, so the thesis should present them as equally good, not pick a winner from one split. The random forest gives the fewest false alarms (119 against 154).
4. **The SVM is the weakest 31-feature model on both splits.** On test it is clearly worse than the random forest.
5. **YAMNet embeddings do not beat the 31 hand-crafted features.** On test each YAMNet model scores 0.02–0.05 below its 31-feature counterpart, which is not clearly different model by model. Two of the three are clearly worse than the best model. YAMNet uses 1024 numbers per window and a neural network, against 31 cheap features. So the targeted hand-crafted features are at least as good and far cheaper.
6. **The choice of model matters less than the features.** This holds within both feature sets.

## 5. Caveats to report

- **One test split, scored once.** 83 matches is a moderate sample, and the 95% ranges are about ±0.05 F1 wide. Small differences between models are not resolved.
- **Several pre-test choices are worth stating as fixed before the test:**
  - Scoring every 2 s, not every 0.5 s. The 0.5 s option scored higher on validation but was not adopted.
  - The YAMNet RF and SVM grids, whose chosen values sat at a grid edge, were not extended.
  - VGGish was not run before the test.
- **Anything done from now on is post-test.** If VGGish, grid extensions or the 0.5 s scoring step are added later, they must be reported as exploratory follow-ups, not as tuned-then-tested results, because the test matches have now been seen.
- **Per-match scaling** forces at least one event per match and needs the whole match first. It fits offline post-match highlights and this dataset (no 0–0 games). It would give a false alarm in a 0–0 match and cannot run live.
- **The audio has defects:** dropouts and DC-offset silences. Median-to-max scaling was adopted, before the test, partly because of them.

## 6. Files

All in `after_experiment/results/test/`:
- `test_summary.csv`: the table in section 2, unrounded.
- `test_pairs.csv`: all 21 paired comparisons.
- `per_match_*.csv`: true positives, false positives, missed goals, precision, recall and F1 for each test match and each model.
- `test_events.csv`: every detected event (model, match, half, seconds).

The run log is `after_experiment/results/test_o6_log.txt`.
