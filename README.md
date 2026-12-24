# Human Movement Data Mining

Recognising and exploring human movements from wearable IMU sensors, with an evaluation that never lets a person's own data leak into the model that is tested on them.

## Team

| Member             | GitHub                                           |
| ------------------ | ------------------------------------------------ |
| Kadiri Alaa Sahar  | [@saharkadiri](https://github.com/saharkadiri)   |
| Mameri Amanda Ines | [@MameriAmanda](https://github.com/MameriAmanda) |
| Chabni Lydia       | [@lydia-ch](https://github.com/lydia-ch)         |

---

## What this project does

Lower-limb IMU sensors (thigh, shank and foot, on both legs) record how people move. From those signals we:

1. **Recognise the activity**: 7 activities, evaluated on people the model has never seen.
2. **Reduce the dimensions** with PCA and measure what that costs in accuracy.
3. **Find natural groups** of movements with clustering, without using labels.
4. **Extract interpretable rules** linking movement features to activities (association rules).
5. **Detect unknown activities** that were left out of training (novelty detection).

Every step is evaluated **participant-independently**: the person used for testing is never used for training, scaling, PCA, feature selection or hyperparameter tuning.

---

## Dataset

We use the Georgia Tech EPIC Lab exoskeleton dataset (_Dataset for Task-Agnostic Exoskeleton Control via Biological Joint Moment Estimation_). Only the **36 real IMU channels** are used as signals: thigh, shank and foot × left and right × accelerometer and gyroscope × x, y and z. Simulated signals, joint angles, moments, torques and insoles are excluded. Participant, trial and activity identifiers are never used as predictors.

**Source**

- **Paper:** Molinaro, D. D., Scherpereel, K. L., Schonhaut, E. B., Evangelopoulos, G., Shepherd, M. K., & Young, A. J. "Task-agnostic exoskeleton control via biological joint moment estimation." _Nature_ 635, 337-344 (2024). [doi:10.1038/s41586-024-08157-7](https://doi.org/10.1038/s41586-024-08157-7)
- **Dataset:** "Dataset for Task-Agnostic Exoskeleton Control via Biological Joint Moment Estimation", [Georgia Tech repository](https://repository.gatech.edu/entities/publication/a9341fbd-33c4-43e8-878d-a44cf9e99c75) (2024).

**Data used here**

- **Participants:** 15 for training and evaluation (Phases 1 and 2 of the dataset). The dataset's Phase 3 is used once, as an external test: 7 new people and 3 returning ones.
- **No EMG:** the files used in this project contain no muscle-activity (EMG) signals.
- **Recordings:** 947 participant/trial recordings at 200 Hz (976 raw trials, of which 29 are shorter than 2 s). Known data problems are listed in [docs/data_quality.md](docs/data_quality.md).
- **Windows:** 2-second windows (400 samples) with 50% overlap.

| Activity    | Windows (all) | Windows used (`features_v2`) |
| ----------- | ------------: | ---------------------------: |
| normal_walk |         3,078 |                        3,078 |
| lift_weight |         3,300 |                        3,168 |
| jump        |         3,211 |                        2,942 |
| cutting     |         2,467 |                          976 |
| ball_toss   |         1,301 |                          843 |
| squats      |           685 |                          645 |
| stairs      |           462 |                          462 |
| **Total**   |    **14,504** |                   **12,114** |

The dataset is not stored in this repository. See [docs/protocol/data_access.md](docs/protocol/data_access.md) to set it up.

---

## Pipeline

```mermaid
flowchart LR
    A[Raw IMU recordings<br/>200 Hz, 36 channels] --> B[Quality checks<br/>and windowing<br/>2 s, 50% overlap]
    B --> C[Feature extraction<br/>378 features]
    C --> D[features_v1<br/>14,504 windows]
    D --> E[Active-window filter<br/>D14]
    E --> F[features_v2<br/>12,114 windows]
    F --> G[Classification<br/>LR, RF]
    F --> H[PCA]
    F --> I[Clustering]
    F --> J[Association rules]
    F --> K[Novelty detection]
```

**Features (378 per window), computed on each 2-second window:**

- **Per channel:** mean, standard deviation, min, max, range, RMS.
- **Frequency domain:** dominant frequency, spectral energy, spectral entropy.
- **Acceleration magnitude** per sensor.
- **Correlations** between accelerometer axes.

Full definitions are in [docs/protocol/feature_dictionary.md](docs/protocol/feature_dictionary.md).

**Active-window filter (`features_v2`).** Each trial contains moments where the person is not doing the labelled activity, such as standing between throws or jogging back after a cut. The dataset's activity flag marks when the movement is happening. We keep a window when at least 25% of it (0.5 s) is flagged active. Feature values are unchanged; only rows are removed. The reasoning and evidence are in decision [D14](docs/decisions.md).

---

## Evaluation protocol

- **Outer loop: leave-one-participant-out (LOPO).** 15 folds, each holding out one participant for testing.
- **Inner loop:** 5-fold cross-validation grouped by participant, on the 14 training participants, to choose hyperparameters.
- **Inside the folds:** imputation, scaling and PCA are fitted on training participants only.
- **Metrics:** macro-F1 (main metric) and balanced accuracy, reported per held-out participant and pooled over all predictions.
- **Leakage checks** are enforced in code (`src/leakage_checks.py`) and covered by tests.

Details: [docs/protocol/evaluation_protocol.md](docs/protocol/evaluation_protocol.md) and [docs/protocol/leakage_checklist.md](docs/protocol/leakage_checklist.md).

---

## Results at a glance

| Task | Setting | Main result |
| ---- | ------- | ----------- |
| **Classification** (15 people, LOPO) | Logistic Regression, all features | macro-F1 **0.897** |
| | Random Forest, all features | macro-F1 **0.883** |
| | LR / RF with PCA, 95% variance | macro-F1 0.874 / 0.828 (significantly lower) |
| **External test** (7 new people) | Logistic Regression / Random Forest | macro-F1 **0.875** / **0.845** |
| **Clustering** | K-means, k = 4 | stable groups, partial match with activities (ARI 0.355) |
| **Association rules** | up to 3 rules per activity | precision on unseen people from 0.27 (stairs) to 0.90 (jump) |
| **Novelty** (7 activities, LOPO) | PCA error, k = 20 \* | mean AUROC **0.651**, sensitivity 0.238 |
| | Isolation Forest, all features | mean AUROC 0.599, sensitivity 0.127 |
| **External novelty** (19 new activities, 7 new people) | PCA error, 95% variance \* | mean AUROC 0.550, close to chance |
| **Extension:** class-weighted RF (LOPO) | balanced weights | macro-F1 0.883 → 0.897, squats F1 0.536 → 0.591 |
| **Extension:** 5-window novelty (LOPO) | PCA error, 95% variance | AUROC 0.632 → 0.641, sensitivity 0.241 → 0.266 |

Macro-F1 values are means over participants.

\* Both PCA error settings appear for a reason. k = 20 has the best mean AUROC in the LOPO evaluation. 95% variance was chosen in advance for the comparison with Isolation Forest ([D18](docs/decisions.md)) and for the multi-window tests ([D20b](extensions/multiwindow_novelty/D20b_rules.md)). The external test ran all six novelty settings, as preregistered ([D19](results/external_validation/D19_preregistration.md)); the table shows 95% variance, which also had the highest mean AUROC there.

### Main findings

- **The classifiers work on people they have never seen**, with only a small loss on the external test.
- **Squats is the hardest activity** (F1 about 0.54 to 0.62). It is mostly confused with lift_weight: picking a bag up from the floor looks like a squat to leg sensors.
- **PCA costs accuracy:** even with 95% of the variance, both models score below the full feature set.
- **Unknown activities are detected only when they differ clearly from the known ones.** Jump is easy (AUROC above 0.95), while ball_toss and squats are below chance. The external test shows the same pattern. The two preregistered hypotheses about movement intensity were not supported. A [post-hoc analysis](results/external_validation/similarity_analysis/README.md) (done after seeing the results) showed that detection is largely explained by how close a new activity is to the known activities (Spearman rho = 0.99 for PCA reconstruction error with 95% variance, 19 Phase 3 activities). Walking variants that lie closer to the training data than the known activities themselves, such as weighted_walk and obstacle_walk, are not detected, while clearly different movements (step-ups, lunges, tug of war) are.

### All classification results

The v1 column is a sensitivity run on all 14,504 windows, without the active-window filter.

| Model | Macro-F1, mean per participant (v2) | Pooled macro-F1 (v2) | Pooled macro-F1 (v1, all windows) |
| ----- | ----------------------------------: | -------------------: | --------------------------------: |
| Logistic Regression, all features | 0.897 | 0.899 | 0.871 |
| Random Forest, all features | 0.883 | 0.889 | 0.877 |
| LR + PCA, 95% variance | 0.874 | 0.881 | - |
| LR + PCA, k = 20 | 0.841 | 0.852 | 0.814 |
| LR + PCA, k = 10 | 0.788 | 0.800 | 0.755 |
| LR + PCA, k = 5 | 0.671 | 0.689 | 0.619 |
| RF + PCA, 95% variance | 0.828 | 0.840 | - |
| RF + PCA, k = 20 | 0.839 | 0.849 | - |
| RF + PCA, k = 10 | 0.826 | 0.838 | - |
| RF + PCA, k = 5 | 0.780 | 0.791 | - |

Tables: [`results/pca/clf_pca_sweep_summary.csv`](results/pca/clf_pca_sweep_summary.csv), [`results/sensitivity/sensitivity_v1_vs_v2.csv`](results/sensitivity/sensitivity_v1_vs_v2.csv). Figures: [`results/figures/report/`](results/figures/report/).

---

## External validation

The final models were frozen and tested once on the dataset's Phase 3, with hypotheses written in advance ([D19](results/external_validation/D19_preregistration.md)). Results are reported separately for the 7 new people, who form the real external test, and the 3 returning people. See [notebook 11](notebooks/11_external_validation.ipynb).

## Extensions

Both have adoption rules written in advance and use the training participants only. See [notebook 12](notebooks/12_extensions.ipynb).

- **[Class-weighted Random Forest](extensions/class_weighting/REPORT.md)** (D20a): adopted. The gain is a trend, not statistically significant. Balanced Logistic Regression was also tested and not adopted; the Holm correction covers both models.
- **[Multi-window novelty scores](extensions/multiwindow_novelty/REPORT.md)** (D20b): averaging 5 neighbouring windows was adopted. The gains are small.

**Which Random Forest is the main one?** The D20a rule makes the balanced version the main model once adopted. The PCA comparison, the statistical tests and the external test were all run with the unweighted version, so the main table keeps it. The balanced version was not tested on Phase 3.

---

## Repository structure

```text
├── data/                          # not in Git: raw/, processed/, features/
├── docs/
│   ├── data_inventory.md          # first step: the 26 activities and the choice of 7
│   ├── data_inventory_decisions.md # inventory decisions (I1-I13)
│   ├── decisions.md               # every methodological decision
│   ├── data_quality.md            # known data problems
│   ├── protocol/                  # evaluation, leakage, novelty, data access, features
│   └── results/                   # detailed result notes per analysis
├── notebooks/                     # 01 to 12, listed below
├── results/
│   ├── data_inventory/            # activity tables and list of kept trials
│   ├── classification/            # full-feature models (LOPO)
│   ├── pca/                       # explained variance and PCA sweep
│   ├── clustering/
│   ├── association_rules/
│   ├── novelty/
│   ├── statistics/
│   ├── sensitivity/               # all-windows run and the original pipeline
│   ├── external_validation/       # test on the dataset's Phase 3
│   ├── data_quality/
│   ├── figures/                   # report/ and data_quality/
│   └── logs/                      # console logs of the runs (old paths kept)
├── extensions/
│   ├── class_weighting/
│   └── multiwindow_novelty/
├── scripts/                       # dataset inventory, window building, LOPO clustering, v1/v2 comparison, checksums
├── src/                           # all reusable code
└── tests/                         # 261 tests
```

### Notebooks

The notebooks read saved results and never train a model. Notebooks 01, 02 and 03 describe the data, and 04 and 05 check the predictions against it, so these five also need the local dataset files.

| Notebook | Content |
| -------- | ------- |
| [01_data_inventory](notebooks/01_data_inventory.ipynb) | Participants, trials and sensor files |
| [02_quality_checks](notebooks/02_quality_checks.ipynb) | Checks on the windows |
| [03_features_eda](notebooks/03_features_eda.ipynb) | Feature exploration |
| [04_classification](notebooks/04_classification.ipynb) | LR and RF results, confusion matrices |
| [05_pca](notebooks/05_pca.ipynb) | Explained variance and PCA sweep |
| [06_clustering](notebooks/06_clustering.ipynb) | Choice of k, comparison with activities |
| [07_association_rules](notebooks/07_association_rules.ipynb) | Rules and their stability |
| [08_novelty](notebooks/08_novelty.ipynb) | Detection of unknown activities |
| [09_statistics](notebooks/09_statistics.ipynb) | Wilcoxon tests, effect sizes, Holm correction |
| [10_report_figures](notebooks/10_report_figures.ipynb) | Rebuilds all report figures |
| [11_external_validation](notebooks/11_external_validation.ipynb) | New people and 19 new activities |
| [12_extensions](notebooks/12_extensions.ipynb) | Class weighting and multi-window scores |

---

## How to run

**Setup**

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q
```

Point the project to the dataset (see [docs/protocol/data_access.md](docs/protocol/data_access.md)):

```bash
export DATA_DIR=/path/to/dataset        # PowerShell: $env:DATA_DIR="C:\path\to\dataset"
```

**Look at the results:** open the notebooks, or run one from top to bottom:

```bash
python -m nbconvert --to notebook --execute --inplace notebooks/08_novelty.ipynb
```

**Reproduce everything** (run from the repository root, in this order)

| Step | Command | Output |
| ---- | ------- | ------ |
| Dataset inventory (optional; `DATA_DIR` = original dataset folder, with `Phase 1 and 2/`) | `python scripts/investigate_dataset.py` | `results/data_inventory/` (except `folders_to_keep.csv`) |
| Windowing | `python scripts/build_windows.py --force` | `data/processed/windowed_v2/` |
| Features | `src.features.extract_windowed_feature_dataset` | `data/features/features_v1.csv` |
| Active-window filter (needs `data/raw`) | `python -m src.active_filter` | `data/features/features_v2.csv`, `results/data_quality/` |
| Classification | `python -m src.models --model all` | `results/classification/` |
| PCA | `python -m src.pca_pipeline` | `results/pca/` |
| PCA sweep (LR and RF) | `python -m src.pca_sweep` | `results/pca/clf_pca_sweep*.csv` |
| Clustering per fold | `python scripts/run_clustering_lopo.py` | `results/clustering/` |
| Clustering stability | `python -m src.clustering_stability` | `results/clustering/clustering_stability*` |
| Association rules | `python -m src.association_rules` | `results/association_rules/arm_*` |
| Rule stability | `python -m src.rules_stability` | `results/association_rules/rules_stability.csv` |
| Novelty, Isolation Forest | `python -m src.novelty` | `results/novelty/novelty_if_*.csv` |
| Novelty, PCA error | `python -m src.novelty --detector pca_error` | `results/novelty/novelty_pca_error.csv` |
| Novelty summary | `python -m src.novelty --summarize pca_error` | `results/novelty/novelty_summary_pca.csv` |
| Novelty comparison | `python -m src.novelty_figures` | `results/novelty/novelty_comparison.csv` and figure |
| Statistical tests | `python -m src.stats` and `python -m src.novelty_stats` | `results/statistics/` |
| v1 / v2 comparison | `python scripts/compare_v1_v2.py` | `results/sensitivity/` |
| External validation | `run_phase3.py`, `parts2_5.py`, then `finalize.py` in `results/external_validation/code/` | `results/external_validation/` |
| Extensions | see the README of each folder in `extensions/` | `extensions/*/results/` |

To reproduce the all-windows run, add `--features data/features/features_v1.csv` to `src.models` and `src.pca_pipeline`, with an output folder of `results/sensitivity/v1_all_windows` so the main results are not overwritten (`--output-dir` and `--results-dir`).

The nested LOPO runs are long: about 35–60 minutes each for the models and for PCA on a laptop.

**Dataset checksums (SHA-256)**

- `features_v1.csv`: `9130bc0c11eb72c5b1dc5bb8dac9e3bafb7e100fc2517e9f28d6ec0ae2aa301e`
- `features_v2.csv`: `788f26ba78f188b0f7fe9746e75f184722bd91f08d1c1bb4b2329739c3aa66df`

Content fingerprint (run `python scripts/dataset_fingerprint.py <file>`):

- `features_v1.csv`: `137d3f71d2e8217b4c2360cdb3f2bd9247ac4d059e133fc9949dbe0fdaf3142f`
- `features_v2.csv`: `8c9be0cb0847fc597e5563626be932b5f7d939f8bb0f834fcf8f8782777a2c6e`

Byte-level SHA-256 can differ between machines because of CSV serialization, while the content fingerprint must match for semantically equivalent datasets processed with the same procedure.

---

## Key decisions

All methodological decisions are recorded in [docs/decisions.md](docs/decisions.md). The most important:

- **P2: windowing and data rules.** 2-second windows with 50% overlap at 200 Hz; incomplete tails dropped; at most 2-sample gaps interpolated.
- **D14: active windows.** Keep a window when at least 25% of it is flagged active by the dataset.
- **D15: one classifier definition.** The full-feature and PCA runs use the same Logistic Regression, so their comparison only reflects PCA.
- **D19, D20a, D20b: preregistrations.** The rules of the external test and of both extensions were written before the runs.

---

## Limitations

- The 2-second windows overlap, so neighbouring windows are not independent.
- `features_v2` measures movements while they happen. Idle and transition moments, which a real system would also see, are excluded; `features_v1` results are kept to show their effect.
- The external test has only 7 new people, recorded by the same laboratory with the same sensors.
- One participant (BT01) has a faulty gyroscope signal in cutting and stairs; these windows are kept in the main results.
- During fast walking (1.8 to 2.5 m/s), shank gyroscopes exceed their +/-400 deg/s range, so peak shank rotation speeds are clipped ([docs/data_quality.md](docs/data_quality.md)).

---

## Future work

- Deep learning on the raw signals.
- Using the joint-angle signals available in the dataset.
- Testing the two extensions on the Phase 3 participants.
- More participants, other laboratories and other sensor setups.

---

## Built with

Python · NumPy · pandas · SciPy · scikit-learn · mlxtend · Matplotlib · seaborn · Jupyter · pytest
