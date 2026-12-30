# Thesis progress summary: experiments done so far (as of 26 Dec 2026)

This is a handover for writing the thesis "Detecting Key Sporting Moments from Crowd-Sound Acoustic Features for Automated Match Highlight Generation". You wrote the proposal, so this note covers only what was actually done and found, and where it differs from the proposal.

**Status by objective:**
- O2 (audio extraction): done.
- O3 (loudness baseline): done.
- O4 (31 hand-crafted features with logistic regression, random forest and SVM): done.
- O5 (pretrained embeddings): YAMNet with all three models is done. VGGish has not started.
- O6 (one final score on the test split): **done on 29 Dec 2026**, with every setting frozen. The test results are in a separate file, `thesis_test_results.md`.

**About the numbers:**
- Every F1 below is on the **validation split**: 79 matches with 284 goals.
- These values are optimistic, because the same matches were used to choose every setup and threshold. The fair numbers are the test results in `thesis_test_results.md`.

---

## 1. Data

**Source:** SoccerNet broadcast videos. Audio was extracted as 16 kHz mono, one file per half.

**Matches:** 402 matches have usable audio.
- These games were removed: 0–0 games, games whose goal labels disagree with the final score, and 28 games with broken audio.
- The official SoccerNet split was kept: **train 240, validation 79 (284 goals), test 83**.

**Ground truth:** the SoccerNet "Goal" annotations (timestamps).

## 2. Common method (the same in every experiment, so only the tested choice differs)

| Step | What was done |
|---|---|
| Windows (final setup) | 4 s windows, a new one every 2 s (50% overlap). No neighbouring-window context, no smoothing. |
| Hand-crafted features | 31 per window: 13 MFCC means, 13 delta-MFCC means, RMS mean / max / spread (std), spectral centroid, zero-crossing rate. |
| Feature scaling | z-scored **within each match** (per match, no global scaler). |
| Labels | Taken from the window centre. Within ±5 s of a goal: goal (1). From 5 to 30 s after a goal: left out of training (celebrations and replays). Everywhere else: not a goal (0). |
| Choosing model settings | Train split only. 5-fold cross-validation grouped by match (GroupKFold), scored by average precision. The chosen setting is the simplest one within one standard error of the best. |
| Per-match score scaling | Before the threshold, each match's scores are rescaled from the **median to the max** of that match: the median maps to 0, the max to 1, and anything below the median is clipped to 0. See section 6. |
| Scores to events | Find the stretches where the scaled score is above a threshold. The event time is the stretch's first window. Events less than 60 s apart are merged. |
| Threshold | The one with the best mean per-match F1 on validation. |
| Scoring | A detection within ±5 s of a goal is a hit, with at most one hit per goal. Precision, recall and F1 are computed per match, then averaged over matches. |
| Comparing two setups | The match-by-match F1 difference, with a 95% range from a paired bootstrap (10,000 resamples of the 79 matches, seed 0). "Clearly better" or "clearly worse" means the whole range is above or below 0. "Better/worse in N matches" counts matches where the F1 differs. |

Model details:
- **Logistic regression:** balanced class weights; C was tuned.
- **Random forest:** 100 trees while choosing settings, 300 in the final model.
- **SVM:** RBF kernel. It was trained on all 4,060 goal windows plus 10 random non-goal windows per goal window (about 45,000 of 650,000 training windows), because an RBF SVM cannot train on all of them. It is scored on every window.
- **The score being scaled is the raw model output:** the logit for logistic regression, the tree vote share for random forest, and the signed distance to the boundary for SVM.

## 3. Baseline (O3) and the first logistic regression

**Loudness baseline:** RMS loudness in dB on 1 s windows taken every 0.5 s, smoothed over 5 windows and scaled 0–1 within each match, with threshold 0.96. It was kept exactly as first defined.

| | Loudness baseline | First LR (1 s windows every 0.5 s, 5-window smoothing, one fixed cut-off) |
|---|---|---|
| F1 | 0.345 | 0.468 |
| Precision / recall | 0.394 / 0.413 | 0.443 / 0.674 |
| Goals found (of 284) | 119 | 186 |
| False alarms | 347 | 326 |

- The first LR was clearly better than the baseline: **+0.123 (95% range +0.049 to +0.199)**, better in 47 matches and worse in 23.
- On the train matches, the first LR scored 0.429 and the baseline 0.315.

## 4. Window experiments (logistic regression, fixed cut-off)

These started from the 1 s, every-0.5 s reference (F1 0.468).
- **Q6 (window length):** 0.5 s scored 0.474, 2 s 0.500, and **4 s 0.516**. Only 4 s was clearly better than 1 s: +0.049 (+0.006 to +0.087).
- **Q3 (overlap) on 1 s windows:** no clear difference.
- **Q7 (neighbouring context):** stacked ±2 s neighbours scored 0.517, clearly better (+0.050, from +0.002 to +0.095). Stacked ±1 s and ±5 s averaged blocks gave no clear difference.
- **Combining 4 s windows with stacked ±2 s** scored 0.530, which was not clearly better than either alone. The simpler 4 s window was kept.
- **Most of the gains came from fewer false alarms:** 326 with 1 s windows, 232 with 4 s windows.

Follow-up on 4 s windows:
- A window every 2 s with no smoothing scored the same as every 0.5 s with smoothing (0.515 against 0.516). It also uses a quarter of the training windows (650k instead of 2.6M), which made random forest and SVM practical.
- No overlap (every 4 s) was clearly worse: −0.046.
- Adding neighbours ±3 s gave no clear gain. It cut false alarms by a third but missed 17 more goals.

**Decision:** 4 s windows every 2 s, no neighbours, no smoothing.

## 5. O4: three models on 31 hand-crafted features (current numbers, median-to-max scaling)

| | Loudness baseline | Logistic regression | Random forest | SVM (RBF) |
|---|---|---|---|---|
| Chosen settings | — | C = 0.1 | 300 trees, min 10 windows per leaf, 10 features per split | gamma = 0.001, C = 10 |
| Cross-validated AP (train) | — | 0.291 | 0.308 | 0.301 |
| Threshold | 0.96 | 0.79 | 0.75 | 0.72 |
| **F1** | **0.345** | **0.597** | **0.577** | **0.550** |
| 95% range of F1 | — | 0.537 to 0.657 | 0.509 to 0.641 | 0.498 to 0.604 |
| Precision / recall | 0.394 / 0.413 | 0.627 / 0.670 | 0.618 / 0.601 | 0.517 / 0.702 |
| Goals found (of 284) | 119 | 179 | 164 | 188 |
| False alarms | 347 | 152 | 103 | 237 |
| Events per match | 5.9 | 4.2 | 3.4 | 5.4 |
| Matches with no event | 0 | 0 | 0 | 0 |

| Comparison | F1 difference (95% range) | Better / worse matches | Verdict |
|---|---|---|---|
| LR vs baseline | +0.252 (+0.178 to +0.328) | 56 / 14 | clearly better |
| RF vs baseline | +0.232 (+0.153 to +0.309) | 56 / 15 | clearly better |
| SVM vs baseline | +0.205 (+0.128 to +0.285) | 54 / 17 | clearly better |
| RF vs LR | −0.021 (−0.076 to +0.033) | 29 / 32 | no clear difference |
| SVM vs LR | −0.048 (−0.086 to −0.011) | 19 / 33 | clearly worse |
| SVM vs RF | −0.027 (−0.083 to +0.029) | 30 / 38 | no clear difference |

**Main message:** learning from crowd-sound features beats a loudness threshold by about +0.2 to +0.25 F1. The choice of model matters much less than the features, and the simple logistic regression does as well as anything.

For both random forest and SVM, the first search grid had its best setting at an edge. The grid was extended, and the choice did not change.

## 6. Per-match score scaling (a method addition not in the proposal)

**Why it was added:** one fixed threshold has to fit every match, but crowds, stadiums and broadcast mixes differ in level. Rescaling each match's scores to 0–1 before the threshold removes that difference.

**Stage 1, min-max scaling** (the lowest score maps to 0, the highest to 1). With the models unchanged and only the threshold re-chosen, it clearly improved all three models:

| Model | Fixed cut-off F1 | Min-max F1 | Gain (95% range) |
|---|---|---|---|
| LR | 0.515 | 0.590 | +0.074 (+0.024 to +0.127) |
| RF | 0.544 | 0.578 | +0.033 (+0.010 to +0.058) |
| SVM | 0.492 | 0.543 | +0.051 (+0.005 to +0.098) |

- With the fixed cut-off, 5–6 matches per model had no detected event. After scaling there were none.
- The gain is not only from those matches: for LR they account for +0.023 of the +0.074.

**Stage 2, the switch to median-to-max (current standard).** With min-max, a few abnormal windows set each match's minimum and squashed every other score towards 1. This hurt YAMNet badly. The investigation found **68 such windows in 11 validation matches:**
- 30 exact-zero audio dropouts (digital silence) and 4 partial dropouts.
- 20 windows of silence sitting on a constant DC offset. For example, in Real Madrid 7-3 Getafe, second half, about 1974–1990 s, the signal mean is +0.025 with std 0.0008. The 31 features read this as moderately quiet; YAMNet reads it as "Silence" (probability 1.00).
- 14 genuinely quiet windows (speech, music, near-silence).

For YAMNet, the lowest scores reached 49.5 interquartile ranges below the match median. For the 31-feature LR the most was 3.8.

Using the median as the zero point ignores this low tail. For each saved model, I first reproduced the old min-max F1 exactly as a check, then rescored with median-to-max, without retraining:

| Model | Min-max F1 | Median-to-max F1 | Difference (95% range) | Verdict |
|---|---|---|---|---|
| 31-feature LR | 0.590 | 0.597 | +0.008 (−0.010 to +0.025) | no clear difference |
| 31-feature RF | 0.578 | 0.577 | −0.001 (−0.006 to +0.004) | no clear difference |
| 31-feature SVM | 0.543 | 0.550 | +0.007 (−0.025 to +0.040) | no clear difference |
| YAMNet LR | 0.449 | 0.515 | +0.067 (+0.019 to +0.118) | clearly better |

- Median-to-max is used for **all models** from now on, so every model gets the same rule.
- It costs the hand-crafted models nothing and repairs YAMNet.

**Limits to state in the thesis:**
- Every match gets at least one event. That suits this dataset, which has no 0–0 games, but in a real 0–0 match it would be a false alarm.
- It needs the whole match first, so it works offline (post-match highlights), not live.

## 7. Q8: which hand-crafted features do the work (LR and RF; SVM not run)

The "scaled" columns here use the **min-max** stage.

| Feature group | Numbers per window | LR fixed | LR scaled | RF fixed | RF scaled |
|---|---|---|---|---|---|
| Loudness rule, 1 s (no learning) | 1 | 0.345 | 0.345 | 0.345 | 0.345 |
| Loudness rule, 4 s (no learning) | 1 | 0.370 | 0.370 | 0.370 | 0.370 |
| RMS only | 3 | 0.303 | 0.376 | 0.301 | 0.344 |
| MFCCs only (means + deltas) | 26 | 0.413 | 0.480 | 0.499 | 0.534 |
| MFCCs without MFCC 1 and its delta | 24 | 0.436 | 0.474 | 0.490 | 0.529 |
| All 31 features | 31 | 0.515 | 0.590 | 0.544 | 0.578 |

Findings:
- **MFCCs clearly beat RMS alone,** with LR scaled +0.105 and RF scaled +0.190.
- **They still do so without the loudness-like first coefficient.** MFCC 1 follows the RMS mean with correlation 0.84 within a match.
- **All 31 features are clearly best.** Against MFCCs only: LR +0.110 (+0.063 to +0.157), RF +0.044 (+0.013 to +0.077).
- **A model trained on loudness alone does no better than the simple loudness rule** when both are scaled per match.

**Interpretation:** the spectral texture of crowd sound, not just how loud it is, carries most of the goal signal. Which of the 5 extra features (RMS stats, centroid, ZCR) adds the gain was not tested.

## 8. Rechecks under min-max scaling (window choice and scoring step)

Window experiments re-run with per-match scaling (LR, min-max stage):
- **4 s is still the best length.**
- **No overlap is still clearly worse.**
- **Neighbours still don't clearly help.** On top of 4 s windows taken every 0.5 s, they now clearly hurt.
- **What changed:** the step between decisions now matters. 4 s windows every 0.5 s with smoothing scored 0.641, clearly above every 2 s (0.590), and the chosen setup is no longer clearly better than the original 1 s setup (+0.017, from −0.019 to +0.054).

Scoring every 0.5 s with the models trained on the 2 s grid (smoothed over 5 windows, min-max):

| | LR | RF | SVM |
|---|---|---|---|
| Every 2 s | 0.590 | 0.578 | 0.543 |
| Every 0.5 s | 0.631 | 0.592 | 0.616 |
| Gain (95% range) | +0.042 (+0.010 to +0.073), clearly better | +0.014 (−0.011 to +0.041), no clear difference | +0.074 (+0.034 to +0.111), clearly better |

- Training on the 0.5 s grid as well added little: LR reached 0.641.
- **Decision so far:** keep scoring every 2 s. This is an open option for the final system.
- These rechecks were **not** redone under median-to-max.

## 9. O5: YAMNet embeddings (done; VGGish next)

**Extraction:**
- Model: YAMNet from TensorFlow Hub, run on 16 kHz mono audio. It gives a 1024-number embedding per 0.96 s patch, with a new patch every 0.48 s.
- Extraction ran once for all 402 matches (804 halves, all three splits): 60 minutes, 8.8 GB, stored as float16.
- Test-split embeddings were used only in O6.

**Window feature:** the mean of the patches whose centre falls inside each 4 s window (8 or 9 patches). This gives exactly the same windows and labels as the 31-feature models, so the comparison is fair. Features are z-scored per match, as before.

**Results (median-to-max):**

| | YAMNet LR | YAMNet RF | YAMNet SVM |
|---|---|---|---|
| Chosen settings | C = 0.0001 | 300 trees, min 30 windows per leaf, 100 features per split | gamma = 3e-5, C = 10 |
| Cross-validated AP (train) | 0.290 | 0.245 | 0.266 |
| Threshold | 0.68 | 0.74 | 0.75 |
| **F1** | **0.515** (0.461 to 0.569) | **0.517** (0.455 to 0.579) | **0.490** (0.433 to 0.547) |
| Precision / recall | 0.500 / 0.648 | 0.563 / 0.567 | 0.501 / 0.581 |
| Goals found / false alarms | 182 / 246 | 157 / 158 | 156 / 200 |
| Events per match | 5.4 | 4.0 | 4.5 |

| Comparison | F1 difference (95% range) | Better / worse | Verdict |
|---|---|---|---|
| YAMNet LR vs 31-feature LR | −0.082 (−0.165 to +0.000) | 33 / 42 | no clear difference (borderline) |
| YAMNet RF vs 31-feature RF | −0.059 (−0.143 to +0.027) | 28 / 42 | no clear difference |
| YAMNet RF vs YAMNet LR | +0.002 (−0.064 to +0.069) | 36 / 38 | no clear difference |
| YAMNet SVM vs 31-feature SVM | −0.060 (−0.132 to +0.013) | 31 / 42 | no clear difference |
| YAMNet SVM vs YAMNet LR | −0.025 (−0.065 to +0.014) | 30 / 25 | no clear difference |
| YAMNet SVM vs YAMNet RF | −0.027 (−0.089 to +0.036) | 32 / 38 | no clear difference |
| YAMNet RF vs 31-feature LR (best overall) | −0.080 (−0.159 to −0.003) | 30 / 43 | clearly worse |
| YAMNet SVM vs 31-feature LR (best overall) | −0.107 (−0.187 to −0.027) | 26 / 47 | clearly worse |

**Reading so far:**
- A general-purpose pretrained audio embedding (1024 numbers) does **not** beat 31 targeted hand-crafted features. All three YAMNet models land about 0.06–0.08 F1 below their 31-feature counterparts (none of these three paired gaps is clearly different from zero on its own, but all point the same way), and YAMNet RF and SVM are clearly worse than the best model, the 31-feature LR. The hand-crafted features are at least as good and far cheaper.
- As with the 31 features, the choice of model matters little on YAMNet: LR, RF and SVM are within 0.03 F1 of each other, with no clear differences.
- YAMNet ranks windows well *within* a match: the mean per-match AP was 0.358 for YAMNet LR against 0.376 for the 31-feature LR.
- Its weakness was comparing scores *across* matches, which per-match median-to-max scaling largely fixed.

Settings at grid edges (not yet extended): the YAMNet RF's 100 features per split and the YAMNet SVM's C = 10 are both the top of their grids. Earlier grids for the 31-feature models were extended in this situation, and the choice did not change. For the SVM, cross-validated AP was 0.263–0.266 for the best settings, so a larger C is unlikely to change the picture much.

YAMNet SVM grid: gamma {1e-5, 3e-5, 1e-4, 3e-4} × C {0.1, 1, 10}, trained like the 31-feature SVM (all goal windows plus 10 others per goal window). The search took about 7 hours.

**Still to come:** VGGish.

## 10. Caveats to discuss in the thesis

- **Validation numbers are optimistic,** because the same 79 matches chose every setup and threshold. The 83 test matches give the fair estimate (O6).
- **Many comparisons were run on one split.** Several "clearly better" results only just clear zero; treat them as strong hints, not proof.
- **The setup was chosen with one model.** Window length, overlap and context were tuned with LR, then fixed for RF, SVM and YAMNet.
- **The search was step-wise** (length, then overlap, then context), not a full grid.
- **The SVM was trained on about 45,000 sampled windows,** which may explain part of its lower score.
- **Per-match scaling is offline and forces at least one event per match.**
- **Audio defects exist in the data:** dropouts and DC-offset silences. They matter for how scores are normalised.

## 11. Next steps

1. O6 is done (see `thesis_test_results.md`). Anything below is now post-test and must be reported as exploratory.
2. VGGish embeddings, with the same windows and the same three models.
3. Q9: leave-one-league-out, to test whether the detector works on a league it has not seen.
4. Decide the final system, including whether to score every 0.5 s instead of every 2 s.
5. (Optional) extend the YAMNet RF and SVM grids at their edges.
