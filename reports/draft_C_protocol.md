# P2-16: Evaluation Protocol and Leakage Prevention

> Historical Phase 2 draft. This text predates the PCA, clustering, and
> association-rule evaluation implementations. The current high-level split
> overview is in the [README](../README.md); see the
> [clustering guide](../docs/clustering_notebook_guide.md) and
> [association-rule guide](../docs/association_rules.md) for those workflows.
> Statements below about methods not yet being implemented describe the earlier
> project state and are not the current protocol.

## A. Why We Split by Participant

Randomly splitting windows is inappropriate because windows from the same recording are temporally and statistically similar. Windows from one participant or trial can therefore appear in both the training and test sets, allowing a model to exploit participant-specific or repeated-trial patterns rather than learning general movement characteristics. This produces an overly optimistic estimate of performance.

The objective of Phase 2 is participant-independent generalisation: the model must be evaluated on participants whose windows were not used during model development. Each window is therefore assigned according to its `participant_id`, so no participant is shared between the outer training and test sets.

## B. Outer Evaluation: Leave-One-Participant-Out (LOPO)

Leave-One-Participant-Out (LOPO) uses scikit-learn's `LeaveOneGroupOut` with `participant_id` as the grouping variable. In each outer fold:

- one eligible participant is held out as the test participant;
- all windows belonging to every remaining participant form the outer training set;
- the held-out participant is evaluated once and does not participate in training.

Thus, every participant is held out exactly once. The implementation performs no hardcoding of participant identifiers and produces one outer fold per eligible participant in the supplied data.

## C. Inner Validation: GroupKFold

Within each outer training set, model selection is performed using scikit-learn's `GroupKFold`, configured for five folds by default. The participant identifier is the group; all windows belonging to a participant remain in the same inner fold.

Inner GroupKFold is applied only to the outer training participants. Consequently, the outer test participant is absent from every inner training and inner validation set. Inner validation may be used later to select models and hyperparameters, while the outer test set remains unseen until final outer-fold evaluation.

## D. Leakage Prevention

The implementation applies the following identifier and partition rules:

- `participant_id`, `trial_id`, `window_id`, `activity_label`, auxiliary activity columns, timing fields, and sensor-channel metadata are retained for grouping or analysis but excluded from predictive features.
- Explicit predictor validation rejects missing, duplicate, target, metadata, identifier, and nonnumeric predictors.
- Windows are kept within the same participant/trial combination, preventing rows from one trial from crossing partitions.
- No participant or participant/trial combination appears in both the training and validation or test sets.
- Leakage assertions verify valid positional indices, disjoint inner and outer partitions, complete row coverage, exactly one held-out participant, and complete inclusion of that participant's rows in the outer test set.
- Participant and trial IDs are also checked for missing values. Composite `(participant_id, trial_id)` keys are used because trial identifiers may not be globally unique.

Automated tests cover outer LOPO coverage, inner participant separation, outer-test exclusion, participant/trial integrity, predictor validation, missing identifiers, and omitted or overlapping indices.

Column Why excluded?
window_id Window identifier
participant_id Participant grouping information
trial_id Trial identification
activity_label Prediction target
start_sample, end_sample Sample positions
start_time, end_time Timing information
window_duration Window metadata
sampling_frequency Metadata
window_index Window identification
sensor_channels Sensor metadata
left_active, right_active Auxiliary labels

## E. Training-Only Fitting

All operations that learn values from data must be fitted on training data only and applied unchanged to validation or test data:

- **Median imputation:** implemented inside the scikit-learn pipeline and configurable. Each inner pipeline fold fits imputation on inner training data only; the selected pipeline is refitted on complete outer training data.
- **Standardisation:** implemented inside the pipeline using `StandardScaler` and configurable. Scaling statistics are learned only from the relevant training partition.
- **Hyperparameter selection:** implemented through `GridSearchCV` using the inner GroupKFold splits. Inner validation data is used for model and parameter selection, not outer test data.
- **PCA:** not currently implemented in `src/model_selection.py`; if adopted later, PCA must be fitted only on the current training partition and not on validation or outer test data.
- **Discretisation:** not currently implemented. It would require fold-local fitting to avoid learning bins from validation or test data.
- **Threshold selection:** not currently implemented. Any classification threshold should be selected only from inner validation predictions or inner training performance, never from the outer test data.

This separation ensures that inner validation supports model development, while outer test participants remain unavailable until the corresponding outer-fold evaluation.
