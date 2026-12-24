# Decisions

- D20b preregistered rules apply unchanged. D20b_rules.md SHA-256:
  `7A1A8A60E660A6E35FDD1B51107B35C2A86AD9A2A176A1290C10221EAB540324`.
- Adopted R-a settings: IF full and PCA error 95%.
- Both checked settings passed, so R-a extends m=5 to all six existing settings.
  Saved m=5 results exist for IF full, IF PCA95, PCA error 95% and PCA error k20;
  PCA error k5 and k10 were not run with m=5.
- The m=5 multi-window evidence was adopted for IF full and PCA error 95%
  under the preregistered checks.
- MSP and Mahalanobis comparisons were recorded in the source run only and are
  excluded from this reorganized extension.
- The corrected F2 BT01 check uses 88 matched feature windows.
- Correction (2026-12-24, text only): the scan counted |value| >= 399 deg/s on every
  gyroscope channel, including foot channels, which are not limited to 400 deg/s. Of the
  55 "clipped-not-faulty" trials, only 10 were flagged for a shank channel (real
  clipping); 45 were flagged only for foot channels (fast movement). No CSV, rule or
  result changed.
