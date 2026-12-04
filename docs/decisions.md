# Phase 2 decisions and items requiring team confirmation

This file distinguishes decisions supported by the supplied project materials from decisions that still require team approval.

1. **Real IMU channels (D4):** Use the real thigh, shank, and foot accelerometer and gyroscope axes from the exoskeleton sensor files. Exclude simulated IMUs, joint variables, and insole variables from the predictor array. The dataset read-me identifies the real signals in `exo.csv` and simulated signals separately in `exo_sim.csv` / `imu_sim.csv`.

2. **Sampling rate and windowing (D3):** The dataset read-me documents the exoskeleton sensor data at 200 Hz. The project workspace proposes approximately 2-second windows and 50% overlap, with sample count derived from the sampling rate. Therefore, 200 Hz gives 400 samples per window and a 200-sample step. The pipeline checks timestamps when available and records whether the rate was measured or taken from the documented 200 Hz fallback.

3. **Incomplete windows:** Keep complete fixed-length windows only. Discard the incomplete tail of each recording; do not pad short windows. This is the default and is enforced by the implementation.

4. **Left/right activity flags:** Preserve the dataset's `left` and `right` activity flags as separate window-level labels using majority voting. A tie, missing flag column, missing activity file, or window with no valid votes is represented as missing/unknown, not as inactive (`0`). These flags are not substituted for the movement-class label.

5. **Movement class and segmentation (D5):** The movement category is provisionally derived from the task/trial identifier. The proposal says segmentation is provided for some activities and D5 requires the team to either use it consistently or ignore it for all activities. The supplied project materials do not record a final team decision. This implementation does not invent a segmentation policy; confirm D5 with the team before freezing `features_v1`.

6. **Missing values (D6):** Convert nonnumeric real-IMU values to missing. Interpolate only complete internal gaps of at most two consecutive samples. Do not interpolate edge gaps or any part of a longer gap. Windows that still contain non-finite sensor values are rejected and counted in the per-recording log. A trial with no usable windows must be reported rather than silently omitted.

7. **Channel consistency:** Use one stable channel order for the complete window tensor. Every recording must contain the selected channels; otherwise generation stops with the participant/trial and missing channel names. Do not silently fill absent channels with zeros.

8. **Existing outputs:** Reuse existing windowed files only if all three files exist and their dimensions, row counts, metadata schema, channel order, window length, and sampling rate match the current pipeline. Regeneration remains opt-in and must be explicitly authorized.
