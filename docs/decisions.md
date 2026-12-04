
# Phase 2 decisions requiring team confirmation

The following items are proposed implementation decisions, not confirmed team policies.

1. **Default windowing:** 200 Hz, 2-second windows (400 samples), and 50% overlap (200-sample step). This is implemented as the default until the team confirms or changes it.

2. **Incomplete windows:** Incomplete recording tails are discarded rather than padded or included partially.

3. **Left/right activity flags:** Use majority voting independently for the `left` and `right` binary flags in each window. Changes in these flags do not automatically make a window invalid. Ties and windows without valid votes are assigned 0.

4. **Short-gap interpolation:** Linear interpolation is allowed for gaps of at most 2 consecutive samples only in real IMU channels.

5. **Activity identity and segmentation (D5):** Derive the movement category from the trial ID. Proposed default: ignore the provided segmentation for all activities and use the same fixed-window approach throughout the dataset. This must be confirmed by the team. Left/right activity flags remain separate labels and are not treated as different movement classes.

6. **Existing-window compatibility:** Existing outputs must not be silently treated as verified. Reuse them only when all expected files exist and pass compatibility validation. Regeneration requires explicit authorization.
