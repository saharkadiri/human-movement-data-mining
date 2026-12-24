# D19 preregistration

Reference median intensity (NEW known): 12.9797808086
Reference median intensity (all groups known): 13.4117407125

| New activity | Mean intensity | Direction |
|---|---:|---|
| curb_down | 13.6733162324 | above |
| curb_up | 13.5365492486 | above |
| dynamic_walk | 14.2432153613 | above |
| incline_walk | 14.7334275857 | above |
| lunges | 10.7201273163 | below |
| meander | 10.2189103282 | below |
| obstacle_walk | 13.8364724875 | above |
| poses | 9.9813652384 | below |
| push | 11.2172645556 | below |
| side_shuffle | 13.4862901292 | above |
| sit_to_stand | 9.83002927728 | below |
| start_stop | 12.1023878253 | below |
| step_ups | 11.1107372002 | below |
| tire_run | 16.3948104259 | above |
| tug_of_war | 9.88127678713 | below |
| turn_and_step | 11.7004760329 | below |
| twister | 10.2550280124 | below |
| walk_backward | 12.5202727259 | below |
| weighted_walk | 13.8259344065 | above |

## Frozen Part 3 and Part 4 rules (copied from the run specification)

Part 3: Train final LR and RF on all 15 training participants (features_v2) with project definitions in src/classifiers.py (shared LR, C grid [0.1, 1, 10]; RF_PARAM_GRID; random_state 42), same preprocessing as src/models.py, and hyperparameters chosen by 5-fold GroupKFold by participant on the 15 using macro-F1. Predict all KNOWN-activity active Phase 3 windows; RETURNING excludes four specified BT13 overlap trials. Report per-participant macro-F1 over labels present for that participant and balanced accuracy; mean/SD/min/max; pooled macro-F1 and balanced accuracy; per-activity precision/recall/F1; confusion matrix; participant bootstrap 95% CI (2000, seed 42). Compare with LOPO per-participant macro-F1 from results/tables/clf_final_full.csv (mean/min/max per model).

Part 4: Six settings, unchanged from src/novelty.py: IF full, IF PCA 95%, PCA reconstruction error k=5, k=10, k=20, 95% variance; same preprocessing, parameters, score orientation. Train on all 15 training participants and all seven known activities (features_v2). Calibrate threshold by 5-fold participant-grouped cross-fitting and participant-balanced weighted 95th percentile, strict >, then fit final detector on all training windows. Score every Phase 3 active window once per setting. Cases compare each new activity with that participant’s known windows; RETURNING negatives exclude four overlap trials. Per participant false-alarm rate on known windows. Summaries: mean/SD/median AUROC and sensitivity, participant bootstrap 95% CI (2000, seed 42), plus all-new-activities averaged within participant first. H1 counts predicted-side activities. H2 Spearman rho and one-sided permutation p (10,000, seed 42). Report NEW inferential tests, RETURNING/ALL descriptive.

H1: for each new activity, mean AUROC (NEW group) falls on the predicted side of 0.5, for every detector setting.
H2: across new activities, Spearman rho between mean intensity and mean AUROC is positive, for every detector setting.
