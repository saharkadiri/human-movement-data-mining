# Novelty Detection Protocol

**Project:** Human Movement Data Mining
**Task:** P4-07 — Novelty protocol
**Status:** Agreed protocol, recorded as decisions D10 and D11
**Primary dataset:** `features_v2.csv`

## 1. Objective

Evaluate how well two novelty-detection approaches identify an activity that was not represented during training, when applied to a participant not seen during training.

The two approaches are:

1. **Isolation Forest** — Member A.
2. **PCA reconstruction error** — Member B.

**Why these methods?** They are the two approaches selected for the project. Evaluating both under a shared experimental design allows their ability to detect unknown activities to be compared.

This protocol concerns detecting an unknown activity. It does not interpret an anomaly as a medical condition or pathology.

**Why make this distinction?** The task is activity recognition under an unknown-class scenario. An anomalous score means that a movement does not fit the activities represented during training; it is not a medical diagnosis.

## 2. Experimental design

### 2.1 Dataset

**Decision: Use `features_v2.csv` as the primary dataset.**

The dataset contains:

- 12,114 windows.
- 15 participants.
- 7 activities.
- 378 movement-feature columns.

**Why v2?** It follows the project's active-window definition (decision D14) and is therefore aligned with the objective of recognizing unknown *active movements*. Using it as the primary dataset keeps the novelty experiment consistent with that definition.

`features_v1.csv` may be used as a separately labelled sensitivity analysis if the team later decides to study inactive or transitional movement windows.

**Why keep v1 separate?** It represents a different window population. Combining v1 and v2 or treating them as interchangeable could blur the question being evaluated. A separate analysis would show whether conclusions change when inactive or transitional windows are included.

**Limitation:** `features_v2` keeps only windows that the dataset's activity flags mark as active. A deployed system would not have these flags, so it would also see idle and transition windows. Results therefore describe detection among active movements only.

The seven activities are:

- `ball_toss`
- `cutting`
- `jump`
- `lift_weight`
- `normal_walk`
- `squats`
- `stairs`

All seven activities occur for all 15 participants. However, their supports are imbalanced: `stairs` and `squats` have substantially fewer windows than the more frequent activities.

**Why retain all seven?** Every activity is represented for every participant, so the dataset supports evaluating each activity as unknown in turn. Restricting the analysis to only three or four activities would leave some activities unevaluated without a data-based reason. Rare activity counts are reported so that results are interpreted cautiously rather than hiding those classes.

### 2.2 Unknown-activity scenarios

**Decision: Test every one of the seven activities as unknown, one at a time.**

For each scenario:

- Select one target activity as the unknown activity.
- Exclude all windows belonging to that activity from detector fitting and all training-side fitting and threshold calibration.
- Treat the other six activities as known activities.
- Test on the held-out participant using both the known activities and the excluded target activity.

**Why one activity at a time?** This directly tests the question: "How well can the system detect this particular activity when it has never seen it during training?" Repeating the experiment for every activity shows whether some unknown activities are easier or harder to detect than others. It also avoids arbitrarily choosing only a subset of activities.

With seven unknown-activity scenarios and 15 held-out participants, the design contains 105 outer participant/activity cases per detector configuration.

**Why run all these cases?** The repeated evaluations provide coverage across both participants and unknown activity types. They are repeated evaluations over the same 15 participants, however, and must not be described as 105 independent participants.

### 2.3 Participant-level outer evaluation

**Decision: Use Leave-One-Participant-Out (LOPO) evaluation.**

For each outer evaluation:

1. Hold out one participant completely for testing.
2. Use the other 14 participants for training-side fitting and calibration.
3. Repeat until each of the 15 participants has been held out once.

**Why LOPO?** The intended use is to detect unknown activities for people the model has not encountered before. Holding out an entire participant tests this form of generalization directly. A random window split could put windows from the same person—and potentially the same trial—in both training and testing, making the evaluation overly optimistic.

**Decision: Keep all data from a held-out participant out of training-side operations.**

**Why?** The test participant must represent genuinely unseen-person data. Their windows must not influence preprocessing, model fitting or threshold selection.

### 2.4 Feature representations: full and reduced

**Decision: Run both detectors on full and reduced representations, under exactly the same protocol (same cases, same leakage rules, same calibration).**

| Detector | Representations |
|---|---|
| Isolation Forest | Full features (378 predictors); PCA keeping 95% of the variance |
| PCA reconstruction error | k = 5, 10, 20 components; k chosen to keep 95% of the variance |

- Every PCA is fitted inside each case, on the **known activities of the training participants only**, after the imputation and scaling described in section 5. The 95% rule therefore picks its number of components per case, and that number is recorded.
- The 95%-variance option matches the D7 grid used for classification (about 97 components in P4-04).
- Comparisons between representations are paired by case (same participant and unknown activity) and tested as described in section 6.1.

**Why?** The project compares novelty detection on full and reduced features (P5-03, P5-06, P5-07, P5-09). Using one protocol for every representation keeps the comparison fair.

## 3. Features and leakage prevention

**Decision: Use the 378 movement predictors in `features_v2.csv`, selected with the project's predictor-selection and leakage-exclusion logic (`src/leakage_checks.get_predictor_columns`).**

**Why?** These are the movement measurements intended to describe the signal. Using the established feature representation also makes the novelty analysis comparable with the project's other modelling work.

**Decision: Do not use participant identifiers, trial identifiers, activity labels, active/inactive flags, active-fraction metadata or other metadata fields as predictors.**

**Why?** These fields identify the person, trial, target class or window status; they do not represent the movement signal that the detector should learn. Including them could let the detector exploit information that would not legitimately be available as movement evidence and could invalidate the novelty evaluation.

**Decision: Fit every learned preprocessing step using outer-training participants only.**

This includes, where applicable:

- Imputation.
- Scaling.
- PCA fitting and component selection.
- Detector fitting.
- Threshold calibration.

**Why?** A transformation fitted using the held-out participant would have learned information from the test data. Even if the activity labels were not used, this would contaminate the evaluation and make the test participant no longer fully unseen.

**Decision: Use participant-grouped cross-fitting for training-side calibration.**

**Why?** The same participant must not contribute windows to both the fitting and scoring sides of an inner split. Grouping by participant preserves the unseen-person evaluation principle inside the training data as well as in the outer test.

**Decision: Exclude the selected unknown activity from all training-side operations in that scenario, including preprocessing fitting and calibration.**

**Why?** If the target activity influences any training-side step, the experiment no longer simulates an activity that was entirely unknown to the system. The target activity should appear only in the outer test participant as the positive/unknown class.

## 4. Evaluation labels and metrics

**Decision: Label known activities as negative (`0`) and the excluded unknown activity as positive (`1`).**

**Why?** The event the detector is intended to identify is "this window belongs to the unknown activity." Treating unknown as positive makes sensitivity the proportion of unknown windows correctly detected, and false-positive rate the proportion of known windows incorrectly flagged as unknown.

**Decision: Orient both detectors' continuous scores so that higher values always mean more anomalous.**

**Why?** AUROC and threshold interpretation require a consistent score direction. Without this convention, one detector could appear to perform poorly simply because its score is oriented in the opposite direction.

For Isolation Forest, scikit-learn's `score_samples` gives higher values to more normal observations, so the anomaly score is `-score_samples(x)`. PCA reconstruction error naturally increases as reconstruction becomes worse (section 5.2).

### 4.1 AUROC

**Decision: Calculate AUROC from continuous anomaly scores on the outer test participant.**

**Why?** AUROC evaluates whether unknown windows tend to receive more anomalous scores than known windows across all possible thresholds. It measures ranking/separation without committing to one operating threshold. It does not itself choose the threshold.

### 4.2 Sensitivity at a 5% false-alarm target

**Decision: Use 5% as the predefined false-alarm-rate (FPR) target for threshold calibration.**

A false alarm is a known-activity window incorrectly classified as unknown.

**Why 5%?** It gives the project a clearly defined operating point: the detector is calibrated to tolerate a small proportion of known activities being flagged as unknown. It makes sensitivity results interpretable at a specified false-alarm target. The 5% is a chosen operating target, not a value derived from AUROC and not a claim that test FPR will equal exactly 5%.

**Decision: Calibrate the threshold using training-side known-activity data only. Do not choose it by trying thresholds on the outer test participant.**

**Why?** Selecting a threshold based on test results would use the answers we are supposed to be evaluating. It would make the reported sensitivity optimistic and would no longer measure performance on genuinely unseen data.

**Decision: Use participant-grouped cross-fitted scores from the outer-training participants for calibration.**

The procedure is:

1. Split the 14 outer-training participants into 5 participant-grouped folds (`GroupKFold(n_splits=5)` by `participant_id`; groups of 2–3 participants).
2. For each calibration fold, fit the preprocessing and the detector on the known-activity windows of the other folds' participants.
3. Score the known-activity windows of the calibration fold's participants with that fitted detector.
4. Use the resulting out-of-fold known-activity scores to set the threshold for the 5% FPR target (section 8.1).
5. Fit the final detector for the outer evaluation on the known-activity windows of all 14 outer-training participants.
6. Apply the threshold to the outer test participant without changing it.

**Why cross-fitting?** It gives training-side calibration scores from participants who were not used to fit the detector that scored them. It also allows the final detector to use all 14 outer-training participants, rather than permanently withholding a subset only for calibration.

**Limitation:** The threshold transfer from cross-fitted detectors to the final detector is approximate because the final detector is fitted using more participants. Section 8.2 states how the score scale is kept comparable and how the transfer is checked; the outer test data are never used to correct the threshold.

**Decision: Make calibration participant-balanced rather than allowing participants with more windows to dominate.**

**Why?** The evaluation is about generalization to a new person. A window-pooled calibration distribution would give more influence to participants who contribute more windows. Participant-balanced calibration gives every participant equal influence on the operating point, which matches the participant-level evaluation objective. The exact rule is given in section 8.1.

**Decision: Report both calibration FPR and achieved outer-test FPR.**

**Why?** Calibration FPR shows how the threshold behaved on training-side calibration scores. Test FPR shows how often known activities were incorrectly flagged for the unseen participant. They answer different questions, and the achieved test FPR is an outcome—not a target to force by adjusting the threshold.

For each outer test case, report:

- Sensitivity at the calibrated threshold: the proportion of unknown test windows correctly flagged as unknown.
- Achieved test FPR: the proportion of known test windows incorrectly flagged as unknown.
- Calibration FPR: the achieved false-alarm rate on the training-side calibration scores.
- The threshold used.
- The number of known and unknown test windows.

## 5. Detector settings

All settings are fixed in advance and are not tuned.

**Why fixed rather than tuned?** Tuning needs a criterion. Without examples of the unknown activity, there is no honest way to tune for detecting it, and tuning on the outer test results would leak. Fixed, documented values keep the comparison fair and reproducible.

### 5.1 Isolation Forest

| Setting | Value |
|---|---|
| Preprocessing (full features) | Median imputation fitted on training known-activity windows (Isolation Forest does not accept missing values). No scaling: tree splits do not depend on feature scale. |
| Preprocessing (PCA representation) | Median imputation, `StandardScaler`, then PCA keeping 95% of the variance, all fitted on training known-activity windows |
| `n_estimators` | 200 |
| `max_samples` | 256 (a fixed number, not `"auto"`, so the score scale does not depend on training-set size; see 8.2) |
| `max_features` | 1.0 |
| `contamination` | Left at its default; never used as the operating point |
| `random_state` | 42 |
| Anomaly score | `-score_samples(x)` (higher = more anomalous) |
| Threshold | Calibrated externally (sections 4.2 and 8.1) |

**Decision: Do not treat `contamination=0.05` or the estimator's built-in `predict()` threshold as the calibrated 5% operating point.**

**Why?** The `contamination` parameter controls the estimator's internal outlier thresholding behaviour; it does not establish that the detector achieves a 5% false-alarm rate on independent known participants. The 5% operating threshold comes from the explicit training-side calibration procedure.

### 5.2 PCA reconstruction error

| Item | Choice |
|---|---|
| Preprocessing | Median imputation, then `StandardScaler`, both fitted on training known-activity windows |
| PCA | `PCA(n_components=k, svd_solver="full")` fitted on the scaled training known-activity windows; k ∈ {5, 10, 20} or 0.95 (95% of the variance; components counted and recorded per case) |
| Reconstruction | `z_hat = pca.inverse_transform(pca.transform(z))`, where `z` is the imputed and scaled window |
| Anomaly score | Mean squared reconstruction error over the 378 scaled features: `mean((z - z_hat)²)`; higher = more anomalous |
| Threshold | Calibrated externally (sections 4.2 and 8.1) |

**Why the scaled space?** Without scaling, features with large units (for example gyroscope magnitudes) would dominate the error. Scaling with training statistics makes every feature contribute on the same footing, as in the classification PCA (D7).

The supervised PCA classification pipeline (`src/pca_pipeline.py`) is not a novelty detector. The reconstruction-based procedure is implemented and tested separately, because it must actually reconstruct each window and compute its reconstruction error.

## 6. Reporting and aggregation

**Decision: Report results at the held-out participant × excluded activity level.**

For each case, detector and representation, include:

- Detector name, representation and configuration (including the number of PCA components actually used).
- Held-out participant.
- Excluded / unknown activity.
- AUROC.
- Sensitivity at the calibrated 5% FPR target.
- Achieved outer-test FPR.
- Calibration FPR.
- Applied threshold.
- Number of known test windows.
- Number of unknown test windows.

**Why?** A single overall score could hide that a detector works well for some participants or unknown activities but poorly for others. Reporting each case makes those differences visible and supports a fairer interpretation.

**Decision: Summarize results separately for each excluded activity across held-out participants. Keep participant-level summaries visible; pooled-window metrics are secondary.**

**Why?** The research question includes whether particular activities are harder to recognize as unknown. Participant-level summaries also prevent participants with many windows from silently dominating the headline result.

**Decision: Do not treat individual windows as independent participants when calculating uncertainty. Confidence intervals resample participants, not windows.**

**Why?** Windows from the same participant are related observations. Treating thousands of windows as independent would overstate the amount of independent information and could produce overly narrow confidence intervals.

**Decision: Report class supports alongside all metrics, with particular care for `stairs` and `squats`.**

**Why?** The v2 dataset is imbalanced. `stairs` has 462 windows overall, and some participant/activity supports are small (for example, BT02 has six `stairs` windows). Small supports make per-participant metrics coarse and uncertain. Showing counts helps readers understand how much evidence each metric represents.

**Decision: If a test fold lacks examples of either class, mark AUROC as undefined for that fold and explain why; do not silently omit the case.**

**Why?** AUROC requires both positive and negative examples. Reporting an undefined value transparently is more accurate than silently dropping an evaluation and potentially making the results look better.

### 6.1 Statistical comparisons

- **Confidence intervals:** 95% percentile intervals from 2,000 bootstrap resamples of participants (never of windows), seed 42.
- **Full vs reduced (P5-09):** for each detector and each unknown activity, a paired Wilcoxon signed-rank test on per-participant AUROC between representations, with an effect size and the n used. Holm correction across the whole family of these tests; raw and Holm-adjusted p-values are both reported.
- **Wording:** the tests are exploratory (15 participants, many comparisons). A non-significant result is not evidence that two representations are equivalent.

## 7. Summary of decisions

1. **Use Isolation Forest and PCA reconstruction error.**
   **Why:** These are the two novelty-detection approaches selected for the project, and comparing them under a shared evaluation design is useful.
2. **Use `features_v2.csv` as the primary dataset.**
   **Why:** It follows the active-window definition and matches the objective of detecting unknown active movements.
3. **Test all seven activities as unknown, one at a time.**
   **Why:** All seven are represented for all 15 participants, so restricting the analysis to three or four would omit feasible scenarios without a data-based reason.
4. **Use 15-fold participant-level LOPO for outer evaluation.**
   **Why:** It tests generalization to participants not seen during training and avoids random-window leakage across people.
5. **Run both detectors on full and reduced representations under the same protocol.**
   **Why:** The project compares novelty detection on full and reduced features.
6. **Exclude the target unknown activity from every training-side operation.**
   **Why:** The experiment must simulate an activity that the detector has never encountered during fitting, preprocessing or calibration.
7. **Exclude identifiers, labels, active flags and active-fraction metadata from predictors.**
   **Why:** These are metadata rather than movement predictors and could provide shortcuts or leak target information.
8. **Fit all learned transformations and models using training participants only.**
   **Why:** The held-out participant must not influence any part of model development or threshold selection.
9. **Define known as negative (`0`) and unknown as positive (`1`).**
   **Why:** The positive event is the detection of an unknown activity, making sensitivity and false-alarm rate straightforward to interpret.
10. **Calculate AUROC from continuous test anomaly scores.**
    **Why:** It measures ranking performance across thresholds without selecting an operating point.
11. **Use 5% as a predefined training-side calibration FPR target.**
    **Why:** It defines a consistent operating point for sensitivity evaluation; it is not a test-set target to be achieved by adjusting thresholds.
12. **Use participant-grouped cross-fitted calibration with participant-balanced scores.**
    **Why:** It produces calibration scores for participants not used to fit the detector that scored them, while retaining all outer-training participants for the final fit. Participant balancing aligns calibration with the unseen-person evaluation objective.
13. **Apply the calibrated threshold to the outer test participant without changing it.**
    **Why:** Changing the threshold after seeing test results would leak test information and invalidate the evaluation.
14. **Fix detector settings in advance; do not tune them.**
    **Why:** Without examples of the unknown activity there is no honest tuning criterion, and tuning on test results would leak.
15. **Report AUROC, sensitivity, achieved test FPR, calibration FPR, threshold and class supports for every participant/activity case.**
    **Why:** These measures show both ranking quality and operating behaviour, while exposing variation and uncertainty across participants and unknown activities.
16. **Interpret rare-activity results carefully, especially for `stairs` and `squats`.**
    **Why:** Their smaller sample counts make some fold-level metrics less stable and less precise.

## 8. Implementation details

### 8.1 Participant-balanced threshold

1. Collect the out-of-fold known-activity scores of the 14 outer-training participants (section 4.2, steps 1–3).
2. Give every window of participant *p* the weight `1 / n_p`, where `n_p` is that participant's number of known-activity windows. Each participant then has a total weight of 1.
3. The threshold `t` is the weighted 95th percentile of these scores: the smallest score value such that the weighted share of scores **strictly above** `t` is at most 5%. Ties at `t` are therefore classified as known.
4. A window is flagged as unknown when its score is **strictly greater** than `t`.
5. The calibration FPR reported is the weighted share of out-of-fold scores above `t` (at most 5% by construction); the mean over participants of their individual calibration FPR is reported as well.

### 8.2 Threshold transfer and its check

- **Isolation Forest:** `max_samples=256` is a fixed number, so every forest (calibration and final) is built from samples of the same size, and its scores use the same normalisation. The score scale is therefore comparable even though the final detector sees more participants.
- **PCA reconstruction error:** the same preprocessing and the same component rule are used in calibration and final fits. With k = 0.95, the number of components can differ slightly between calibration and final fits; both counts are recorded.
- **Check:** per case, compare calibration FPR with achieved test FPR. Summarise their difference per detector and representation (median and range over cases). A systematic difference is reported as a limitation. The threshold is never adjusted using test data.

### 8.3 Code, outputs and tests

- **Isolation Forest implementation:** `src/novelty.py` (P5-02, P5-03). Run both representations with `python -m src.novelty`; optionally select one with `--representation full` or `--representation pca`. The runner uses the default `data/features/features_v2.csv`, or accepts `--features PATH` and `--results-dir PATH`.
- **Outputs:** `results/tables/novelty_if_full.csv`, `novelty_if_pca.csv`, `novelty_pca_error.csv`, and the summary tables `novelty_summary_if.csv` and `novelty_summary_pca.csv`.
- **Isolation Forest outputs:** `novelty_if_full.csv` and `novelty_if_pca.csv` contain one row per held-out participant × excluded activity case; `novelty_summary_if.csv` summarizes metrics by representation and excluded activity. The PCA output records the final fit's component count and the count/participant split for every inner calibration fit.
- **Completed run (2026-12-20):** both representations contain 105/105 cases (15 participants × 7 activities), with no duplicate or missing cases. Mean case-level AUROC was 0.5990 for full features and 0.6203 for PCA; mean sensitivity was 0.1266 and 0.2080; mean test FPR was 0.0465 and 0.0471, respectively. These are descriptive averages across the repeated participant/activity cases, not inferential comparisons. The sensitivities are low, so they indicate limited detection at the calibrated threshold; the small AUROC difference does not establish that one representation is better. The summary includes 95% percentile intervals from 2,000 participant bootstrap resamples (seed 42) for each representation/activity group. The PCA final-fit count ranged from 89 to 103; inner calibration fits ranged from 86 to 102, as each fit selected its own 95%-variance dimension.
- **Dataset record:** `features_v2.csv` (12,114 rows; 378 predictors); SHA-256 `ec85c5643c733722b5ffa06f6661e1eb4b17333586e8832ddd8a67d323217ab2`. Row-level IF outputs include the dataset path, fingerprint, row count, predictor count and predictor-column list.
- **Validation:** `tests/test_novelty.py` covers leakage boundaries, cross-fit coverage, PCA fit records, threshold calculation, score orientation, estimator settings, missing-class AUROC, and case/output summaries.
- PCA reconstruction-error code and outputs remain assigned separately (P5-05, P5-06).

## 9. Reproducibility

**Decision: Retain enough information to reproduce every experiment.**

For every experiment, record:

- Dataset filename/version, feature schema and content fingerprint (`scripts/dataset_fingerprint.py`).
- Excluded activity.
- Held-out participant.
- Outer and inner participant splits.
- Preprocessing configuration.
- Detector configuration, representation, number of PCA components used and random seed.
- Score orientation.
- Calibration method, weighting and threshold.
- Evaluation metrics and class supports.

**Why?** Without these details, results may be impossible to reproduce or compare. Recording them also makes it possible to identify whether a change in results comes from the data, split, preprocessing, detector or calibration procedure.

**Decision: Record any later change to this protocol, with its reason, in `docs/decisions.md` (D10 for the design, D11 for detector settings and calibration).**

**Why?** The protocol should remain traceable. A decision log makes it clear what changed, why it changed and which version of the experiment produced the reported results.
