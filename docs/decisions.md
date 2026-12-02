# Phase 2 decisions requiring team confirmation

The following items are proposed implementation decisions, not confirmed team policies:

1. **Default windowing:** 200 Hz, 2-second windows (400 samples), and 50% overlap (200-sample step). This is implemented as the default until the team confirms or changes it.
2. **Incomplete windows:** incomplete recording tails are discarded rather than padded or included partially.
3. **Mixed activity windows:** a window is discarded if its left/right or activity-label values are not constant across the window. This prevents a window from combining multiple activities.
4. **Short-gap interpolation:** linear interpolation is allowed for gaps of at most 2 consecutive samples only in real IMU channels.
5. **Activity identity:** for the mounted dataset, `left` and `right` activity flags are represented as an `activity_id` pair. The team may decide whether a separate semantic activity name is available or should be derived elsewhere.
6. **Existing-window compatibility:** the existing mounted output was found to use `windowed_metadata.csv` columns `participant_id`, `trial_id`, `window_index`, `start_time`, and `end_time`, so it does not have the complete compatibility schema required by the implementation. It must not be silently treated as verified; regeneration requires explicit authorization.
