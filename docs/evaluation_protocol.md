# Phase 2 evaluation protocol

## Dataset phases

1. **Internal evaluation:** use the Phase1And2 processed feature dataset only.
2. **Final external validation:** use Phase3 only after model development is complete.

The processed feature dataset is `data/processed/features_v1/features.csv`. It contains 14,504 windows, 392 columns, and 15 participants: BT01, BT02, BT03, BT06, BT07, BT08, BT09, BT10, BT11, BT12, BT13, BT14, BT15, BT16, and BT17. It contains 168 trial IDs and 947 unique participant/trial combinations.

Phase3 is kept separate and must not be loaded for internal feature selection, imputation, scaling, tuning, or model selection.

## Outer Leave-One-Participant-Out

LOPO means that every participant is held out once. For each outer fold, all rows for one `participant_id` form the test set and all rows for the remaining participants form the training set. This estimates performance on a participant who was not represented in training and avoids placing overlapping windows from the same participant on both sides.

The current dataset has 15 participants, so outer LOPO creates 15 folds. `src/splitting.py` uses scikit-learn's `LeaveOneGroupOut` with `participant_id` and exposes reusable functions rather than participant-specific constants.

## Inner participant GroupKFold

For each outer training set, model selection uses `GroupKFold(n_splits=5)` with `participant_id`. The 14 remaining participants in a fold are divided into five participant-disjoint inner folds. Inner training and validation groups never share a participant, and all windows from a participant remain together.

The number of inner folds is validated against the number of participants in the current outer training set. It cannot exceed 14 for the present dataset. Inner splits are generated only after the outer held-out participant has been removed.

## Leakage prevention

Participant leakage is prevented by grouping every split by `participant_id`. Trial leakage is prevented using the combination of `participant_id` and `trial_id`; these IDs are not globally interchangeable because a trial suffix may repeat across participants. Every participant/trial key remains within one side of a split.

The outer split checks confirm that participant sets do not overlap, the test set contains one participant, and every eligible participant is held out exactly once. Inner checks confirm participant separation and that the outer held-out participant is absent. Reusable checks are in `src/leakage_checks.py`.

## Predictors and targets

`activity_label` is the only prediction target. Predictors are numeric feature columns only. The following metadata, identifier, sample-index, timing, and auxiliary-label columns are explicitly excluded:

- `window_id`
- `participant_id`
- `trial_id`
- `activity_label`
- `start_sample`
- `end_sample`
- `start_time`
- `end_time`
- `window_duration`
- `sampling_frequency`
- `window_index`
- `sensor_channels`
- `left_active`
- `right_active`

This prevents participant, trial, window, timing, and label identifiers from becoming model predictors.

## Missing values and preprocessing

The current feature CSV has three missing values, all in predictor correlation columns from the same window:

- `foot_imu_r_accel_x_corr_foot_imu_r_accel_y`
- `foot_imu_r_accel_x_corr_foot_imu_r_accel_z`
- `foot_imu_r_accel_y_corr_foot_imu_r_accel_z`

They are valid undefined correlation values for window `BT10_lift_weight_2_1_0lbs-l-l_on_000008` (`window_index = 8394`), where the right-foot X, Y, and Z acceleration axes are constant. The original feature CSV is not modified.

`src/model_selection.py` includes `SimpleImputer(strategy="median")` in each scikit-learn pipeline. The imputer is fitted only on inner-training data during model selection and on complete outer-training data when the selected pipeline is refitted. It is never fitted on inner validation, outer test data, or the complete feature dataset. Optional scaling is also confined to the pipeline training fold.

## Model selection and final outer evaluation

For each outer LOPO fold:

1. Hold out one participant.
2. Generate inner 5-fold participant GroupKFold splits using only the outer-training participants.
3. Evaluate each configured pipeline and parameter grid by inner cross-validation.
4. Select the best configuration using inner validation only.
5. Refit the selected pipeline on the complete outer-training set.
6. Predict only the held-out outer-test participant.
7. Report outer-fold results.

The implementation is configurable: add estimators and parameter grids to `nested_lopo_evaluate` instead of using a hardcoded model choice. No configuration is currently claimed to be optimal without cross-validation and outer-fold evaluation.
