# Post-hoc Phase 3 similarity analysis

**POST-HOC:** This analysis was not preregistered and explains Phase 3 novelty results.

participant_similarity.csv gives distances only; AUROC is per activity.

## Method
Median imputation and StandardScaler were fitted on 15 known training participants
and applied to all data. For each new-activity Phase 3 window, k=1 nearest known
reference-window Euclidean distance was computed in scaled space (the main variant).
Activity distance ratios divide activity medians by the median known-activity
Phase 3 distance; robustness repeats k=1/k=5 in scaled and PCA 95% spaces.

## Main result (post-hoc)
- IF PCA 95%: Spearman rho=0.9316, p=6.872e-09.
- IF full: Spearman rho=0.9123, p=5.311e-08.
- PCA error 95%: Spearman rho=0.9860, p=1.175e-14.
- PCA error k=10: Spearman rho=0.9298, p=8.47e-09.
- PCA error k=20: Spearman rho=0.9404, p=2.207e-09.
- PCA error k=5: Spearman rho=0.9281, p=1.039e-08.

## 5 most similar and 5 least similar activities (main k=1 scaled)

| group | activity | distance ratio | PCA error 95% AUROC | nearest known activity |
|---|---|---:|---:|---|
| least similar | step_ups | 1.3875 | 0.9142 | stairs |
| least similar | tug_of_war | 1.3391 | 0.7569 | lift_weight |
| least similar | lunges | 1.2640 | 0.7623 | lift_weight |
| least similar | tire_run | 1.2483 | 0.7065 | normal_walk |
| least similar | side_shuffle | 1.1865 | 0.7265 | jump |
| most similar | weighted_walk | 0.7609 | 0.2060 | normal_walk |
| most similar | obstacle_walk | 0.7792 | 0.2701 | normal_walk |
| most similar | start_stop | 0.8358 | 0.3926 | normal_walk |
| most similar | incline_walk | 0.8643 | 0.3286 | normal_walk |
| most similar | sit_to_stand | 0.9080 | 0.4334 | squats |
