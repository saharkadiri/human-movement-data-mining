# Original pipeline on all windows

First results of the project, computed on `features_v1` (all windows) and archived on 2026-12-17. They differ from `../v1_all_windows/` in the method, not only in the data:

- **Classification:** the old one-vs-rest liblinear Logistic Regression (replaced by decision D15).
- **Association rules:** four left/right acceleration-RMS features, with the activity not in the transactions (replaced by decision D16).

Clustering, association rules and classification were later rerun on `features_v2`. "Phase 3" in older notes about these files means the project's phase 3, not the dataset's Phase 3.
