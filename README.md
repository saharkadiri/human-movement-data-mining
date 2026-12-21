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
5. **Detect unknown activities** that were left out of training (novelty detection, Phase 5).

Every step is evaluated **participant-independently**: the person used for testing is never used for training, scaling, PCA, feature selection or hyperparameter tuning.

---

## Dataset

We use the Georgia Tech EPIC Lab exoskeleton dataset (_Dataset for Task-Agnostic Exoskeleton Control via Biological Joint Moment Estimation_). Only the **36 real IMU channels** are used as signals: thigh, shank and foot × left and right × accelerometer and gyroscope × x, y and z. Simulated signals, joint angles, moments, torques and insoles are excluded. Participant, trial and activity identifiers are never used as predictors.

- **Participants:** 15 (Phase 1 and 2 data). The Phase 3 participants are kept aside and are not used.
- **Recordings:** 947 participant/trial recordings at 200 Hz.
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

The dataset is not stored in this repository. See [docs/data_access.md](docs/data_access.md) to set it up.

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

Full definitions are in [docs/feature_dictionary.md](docs/feature_dictionary.md).

**Active-window filter (`features_v2`).** Each trial contains moments where the person is not doing the labelled activity, such as standing between throws or jogging back after a cut. The dataset's activity flag marks when the movement is happening. We keep a window when at least 25% of it (0.5 s) is flagged active. Feature values are unchanged; only rows are removed. The reasoning and evidence are in decision [D14](docs/decisions.md) and [`results/inspection_flags/`](results/inspection_flags/).

---

## Evaluation protocol

- **Outer loop: leave-one-participant-out (LOPO).** 15 folds, each holding out one participant for testing.
- **Inner loop:** 5-fold cross-validation grouped by participant, on the 14 training participants, to choose hyperparameters.
- **Inside the folds:** imputation, scaling and PCA are fitted on training participants only.
- **Metrics:** macro-F1 (main metric) and balanced accuracy, reported per held-out participant and pooled over all predictions.
- **Leakage checks** are enforced in code (`src/leakage_checks.py`) and covered by tests.

Details: [docs/evaluation_protocol.md](docs/evaluation_protocol.md) and [docs/leakage_checklist.md](docs/leakage_checklist.md).

---

## Results so far

Classification on `features_v2`. The v1 column is the sensitivity run on all 14,504 windows, using the same code.

| Model                             | Macro-F1, mean per participant (v2) | Pooled macro-F1 (v2) | Pooled macro-F1 (v1, all windows) |
| --------------------------------- | ----------------------------------: | -------------------: | --------------------------------: |
| Logistic Regression, all features |                               0.897 |                0.899 |                             0.871 |
| Random Forest, all features       |                               0.883 |                0.889 |                             0.877 |
| LR + PCA, k = 20                  |                               0.841 |                0.852 |                             0.814 |
| LR + PCA, k = 10                  |                               0.788 |                0.800 |                             0.755 |
| LR + PCA, k = 5                   |                               0.671 |                0.689 |                             0.619 |
| LR + PCA, 95% variance            |                               0.874 |                0.881 |                                 — |
| RF + PCA, k = 20                  |                               0.839 |                0.849 |                                 — |
| RF + PCA, k = 10                  |                               0.826 |                0.838 |                                 — |
| RF + PCA, k = 5                   |                               0.780 |                0.791 |                                 — |
| RF + PCA, 95% variance            |                               0.828 |                0.840 |                                 — |

**Main findings**

- **LR and RF perform similarly.** Both reach macro-F1 of about 0.88–0.90 on people they have never seen.
- **PCA costs accuracy:** more components score higher, and even k = 20 stays below the full feature set.
- **Squats is the hardest activity** (F1 ≈ 0.54–0.62). It is mostly confused with lift_weight: picking a bag up from the floor looks like a squat to leg sensors.
- **The conclusions hold on both datasets** (all windows and active windows only).

Tables: [`results/tables/sensitivity_v1_vs_v2.csv`](results/tables/sensitivity_v1_vs_v2.csv), [`per_class_f1_v1_vs_v2.csv`](results/tables/per_class_f1_v1_vs_v2.csv). Confusion matrices: [`results/figures/`](results/figures/).

---

## Project status

| Phase | Content                                                                           | Status                                                  |
| ----- | --------------------------------------------------------------------------------- | ------------------------------------------------------- |
| 1     | Planning, dataset access                                                          | ✅ Done                                                 |
| 2     | Data inventory, quality checks, windowing, feature extraction                     | ✅ Done                                                 |
| 3     | Classification, PCA, first clustering and association rules                       | ✅ Done (classification and PCA rerun on `features_v2`) |
| 4     | PCA grid, clustering stability, association rules with the activity as consequent | 🔄 In progress                                          |
| 5     | Novelty detection, statistical tests, final report figures                        | ⏳ Planned                                              |

Clustering and association rules still have their results on all windows (`features_v1`); their rerun on `features_v2` is part of Phase 4.

---

## Repository structure

```text
├── data/                  # not in git: raw/, processed/, features/
├── docs/                  # protocol, decisions, feature dictionary, method notes
├── notebooks/
│   ├── 01_data_inventory.ipynb
│   ├── 02_quality_checks.ipynb      # quality audit and windowing
│   ├── 03_features_eda.ipynb        # feature exploration
│   ├── 04_classification.ipynb      # summaries and confusion matrices
│   ├── 05_pca.ipynb
│   ├── 06_clustering.ipynb
│   ├── 07_association_rules.ipynb
│   └── 08–10                        # Phase 5 (novelty, statistics, report figures)
├── reports/               # report drafts per member
├── results/
│   ├── tables/            # result tables (v2), v1_all_windows/, phase3_original/
│   ├── figures/
│   ├── logs/              # console logs of every model run
│   └── inspection_flags/  # evidence for decision D14
├── scripts/compare_v1_v2.py
├── src/
│   ├── io.py, preprocessing.py, windowing.py   # loading, cleaning, windowing
│   ├── features.py                             # 378 features per window
│   ├── active_filter.py                        # builds features_v2
│   ├── splitting.py, model_selection.py        # LOPO and nested validation
│   ├── leakage_checks.py                       # leakage guards
│   ├── classifiers.py, models.py, evaluation.py
│   ├── pca_pipeline.py
│   ├── clustering_stability.py                 # clustering stability and k choice (P4-05)
│   └── association_rules.py                    # activity-consequent association rules (D16)
└── tests/                 # 197 tests
```

---

## How to run

**Setup**

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q
```

Point the project to the dataset (see [docs/data_access.md](docs/data_access.md)):

```bash
export DATA_DIR=/path/to/dataset        # PowerShell: $env:DATA_DIR="C:\path\to\dataset"
```

**Steps**

| Step                                    | Command                                         | Output                                                                                     |
| --------------------------------------- | ----------------------------------------------- | ------------------------------------------------------------------------------------------ |
| Windowing                               | `notebooks/02_quality_checks.ipynb`             | `data/processed/windowed_v2/`                                                              |
| Features                                | `src.features.extract_windowed_feature_dataset` | `data/features/features_v1.csv`                                                            |
| Active-window filter (needs `data/raw`) | `python -m src.active_filter`                   | `data/features/features_v2.csv`                                                            |
| Classification                          | `python -m src.models --model all`              | `results/tables/clf_*`                                                                     |
| PCA                                     | `python -m src.pca_pipeline`                    | `results/tables/clf_lr_pca_k*`                                                             |
| PCA sweep (LR and RF)                   | `python -m src.pca_sweep`                       | `results/tables/clf_pca_sweep*.csv`                                                        |
| Clustering stability (P4-05)            | `python -m src.clustering_stability`            | `results/tables/clustering_stability*` and `results/figures/clustering_stability_vs_k.png` |
| Activity-consequent association rules   | `python -m src.association_rules`               | `results/tables/arm_*` and `results/figures/arm_*`                                         |
| Novelty Isolation Forest (P5-02/P5-03)   | `python -m src.novelty`                         | `results/tables/novelty_if_*.csv` and `novelty_summary_if.csv`                             |
| Novelty PCA reconstruction error (P5-05) | `python -m src.novelty --detector pca_error`     | `results/tables/novelty_pca_error.csv`                                                     |
| Novelty PCA reconstruction summary (P5-06) | `python -m src.novelty --summarize pca_error` | `results/tables/novelty_summary_pca.csv`                                                   |
| Novelty comparison table and figure (P5-07) | `python -m src.novelty_figures`               | `results/tables/novelty_comparison.csv` and `results/figures/fig_novelty_comparison.png`    |
| ARM rules stability (P5-10)             | `python -m src.rules_stability`                 | `results/tables/rules_stability.csv`                                                       |
| Summaries and confusion matrices        | `notebooks/04_classification.ipynb`             | `results/figures/`                                                                         |
| v1 vs v2 comparison                     | `python scripts/compare_v1_v2.py`               | `results/tables/sensitivity_v1_vs_v2.csv`                                                  |

To reproduce the all-windows run, add `--features data/features/features_v1.csv` to `src.models` and `src.pca_pipeline`.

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

---

## Limitations

- The 2-second windows overlap, so neighbouring windows are not independent.
- `features_v2` measures movements while they happen. Idle and transition moments, which a real system would also see, are excluded; `features_v1` results are kept to show their effect.

---

## Built with

Python · NumPy · pandas · SciPy · scikit-learn · mlxtend · Matplotlib · seaborn · Jupyter · pytest
