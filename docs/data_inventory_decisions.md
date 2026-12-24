# Dataset Investigation Decision Log

The prefix **I** stands for **inventory**: I1-I13 are the decisions of the dataset inventory, the first step of the project. They are separate from the D-numbered decisions in [decisions.md](decisions.md). The full report is [data_inventory.md](data_inventory.md).

## I1. Dataset structure
- **Decision:** Use the extracted `Phase 1 and 2/Parsed` directory as the core Phase 1–2 analysis corpus.
- **Evidence:** It contains 15 participant directories (BT01-BT03, BT06-BT17), 1,669 trial folders, and per-trial CSV families. The directory and `Phase 1 and 2/Phase1And2_Parsed.zip` both contain parsed data.
- **Reasoning:** Parsed trials are explicitly separated and easier to load than complete recordings. No original files were modified.
- **Impact on the project:** Participants and trials can be inventoried reproducibly before feature extraction.

## I2. Participant set
- **Decision:** Treat the 15 IDs present in `Phase 1 and 2/Parsed` as the Phase 1–2 participant set used in this investigation.
- **Evidence:** The participant directories are BT01, BT02, BT03, BT06, BT07, BT08, BT09, BT10, BT11, BT12, BT13, BT14, BT15, BT16, and BT17. The documentation explains that some codes can be absent; this sample has no BT04 or BT05 directory.
- **Reasoning:** Presence of parsed directories is stronger evidence than participant counts stated only in prose.
- **Impact on the project:** Coverage calculations use a denominator of 15 rather than assuming 17 or 12 participants.

## I3. Core signal selection
- **Decision:** Use real IMU columns in `_exo.csv` as the core signal source. Treat `_imu_sim.csv` as supporting data. No EMG channels were found; joint variables are kept as an extension.
- **Evidence:** `exo.csv` sample columns contain 36 names matching the documented thigh/shank/foot, left/right, acceleration/gyroscope, X/Y/Z convention. The project proposal explicitly requires IMU recognition as the initial scope.
- **Reasoning:** `_exo.csv` contains real exoskeleton/IMU measurements, while `_imu_sim.csv` is explicitly simulated.
- **Impact on the project:** Core completeness and quality checks are based on 36 real-IMU channels.

## I4. Sampling and duration calculation
- **Decision:** Calculate duration from the `time` column in each `_exo.csv` as the last-minus-first value, and use 200 Hz as a documentation-supported context rather than a directly assumed interpolation rule.
- **Evidence:** Sample `_exo.csv` files contain a `time` column at 0.005-second steps, and the dataset guide states 200 Hz alignment.
- **Reasoning:** Measured `time` values provide an evidence-based duration for every readable trial.
- **Impact on the project:** Trial and participant duration summaries are comparable and reproducible.

## I5. Activity normalization
- **Decision:** Normalize trial-folder names to 26 actual movement families, using prefixes documented in the folder names (for example, `normal_walk`, `sit_to_stand`, and `lift_weight`).
- **Evidence:** Folder names combine a base activity, trial identifier, condition, and exoskeleton state. The same base activity has many variants.
- **Reasoning:** The task asks for actual activities; merging condition variants avoids counting a speed or exoskeleton state as a separate movement.
- **Impact on the project:** Matrix and summary tables represent activity coverage rather than variant-folder counts.

## I6. Trial counting
- **Decision:** Count one trial as one participant-specific trial folder containing a readable `_exo.csv` file.
- **Evidence:** The script found 1,669 trial folders and 1,669 `_exo.csv` records with matching real-IMU data in this parsed Phase 1–2 set.
- **Reasoning:** Folder count is an inventory fact, while usable-trial count is based on readable real-IMU `_exo.csv`.
- **Impact on the project:** `total_trials` and `usable_trials` are kept distinct and auditable.

## I7. Participant × activity availability
- **Decision:** Create a complete participant × activity matrix for all 15 participants and 26 normalized activities.
- **Evidence:** The inventory was calculated across every participant directory and every activity folder.
- **Reasoning:** Missing combinations must be represented as `0` trials and `Not available`, not silently omitted.
- **Impact on the project:** Absent combinations are visible for subject-level splits and future validation.

## I8. Segmentation status
- **Decision:** Use `_activity_flag.csv` to determine segmentation evidence. Do not infer segmentation solely from activity-folder separation.
- **Evidence:** 15 participant directories contain trial folders and `_activity_flag.csv` files. Statuses were computed by detecting flag values and transitions.
- **Reasoning:** A dedicated flag can indicate when an activity is active, while separate parsed folders do not prove cycle segmentation.
- **Impact on the project:** Segmentation is reported as Yes, Partial, or Unknown per participant/activity rather than assumed for the whole dataset.

## I9. Data quality criteria
- **Decision:** Mark an `_exo.csv` trial Good if all 36 real-IMU columns exist and missing/invalid values are below material thresholds; Flagged for a small missing/invalid proportion or mixed trial quality; Poor for unreadable, undersized, or substantially incomplete recordings.
- **Evidence:** The script checked 36 documented real-IMU columns, missing values, finite values, and row count for every trial.
- **Reasoning:** Completeness and readability are necessary before considering duration or diversity.
- **Impact on the project:** Trials are retained or reported explicitly instead of silently discarded.

## I10. Measured data quality findings
- **Decision:** Report the dataset as generally readable and reliable, while retaining known exceptions.
- **Evidence:** Most 26 activity summaries are Good or Flagged; `jump` has 175 trials and 174 usable trials. No broad file-corruption pattern was observed in `_exo.csv`.
- **Reasoning:** A one-trial shortfall in jump does not invalidate the activity, but it must remain visible.
- **Impact on the project:** The final table distinguishes Good activities from activities containing Flagged trials.

## I11. Movement categories
- **Decision:** Classify the 26 normalized activity names using categories supported by their actual names and by the dataset guide.
- **Evidence:** The guide describes walking/running, stairs/obstacles, strength/everyday movements, jumping/direction change, and balance/interaction families.
- **Reasoning:** Category names describe the measured movement pattern rather than inventing novel activities.
- **Impact on the project:** Movement diversity can be considered after coverage and quality.

## I12. Selection criteria
- **Decision:** Prioritize participant coverage, usable trial count, measured duration, and quality, then apply movement diversity to avoid selecting four near-replicate walking variants.
- **Evidence:** All 15 participants perform most top candidates; full coverage alone does not identify the best seven. Walking variants dominate raw trial rankings.
- **Reasoning:** The project needs sufficient participant and trial coverage, but a balanced set better represents different movement patterns.
- **Impact on the project:** Diversity removes redundant walking variants while preserving high-coverage functional and dynamic movements.

## I13. Final seven selection
- **Decision:** Select stairs, lift_weight, jump, normal_walk, ball_toss, squats, and cutting.
- **Evidence:** Each has 15-participant coverage and respectively 254, 200, 174 usable, 162, 75, 50, and 60 usable trials in `_exo.csv`. Quality is Good except jump, which is Flagged due to one total trial not being usable.
- **Reasoning:** This set combines dynamic stepping, load handling, explosive movement, cyclic gait, manipulative upper-body movement, lower-body functional movement, and change of direction.
- **Impact on the project:** It provides exactly seven diverse, evidence-supported activities for next-stage windowing and participant-level validation. Incline_walk, dynamic_walk, and backward walking remain strong alternatives but were not selected to reduce gait redundancy.
