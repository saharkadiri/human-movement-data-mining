import pandas as pd
from pathlib import Path

FILE = Path("data/features/features_v1.csv")

if not FILE.exists():
    raise FileNotFoundError(f"Dataset not found: {FILE}")

df = pd.read_csv(FILE)

required = ["left_active", "right_active", "activity_label"]
missing = [c for c in required if c not in df.columns]

if missing:
    raise ValueError(f"Missing columns: {missing}")

participant_candidates = [
    "subject_id", "participant_id", "participant",
    "subject", "participant_code"
]
participant_col = next(
    (c for c in participant_candidates if c in df.columns), None
)

flags = df[["left_active", "right_active"]].apply(
    pd.to_numeric, errors="coerce"
)
valid = flags.isin([0, 1]).all(axis=1)

audit = df.loc[valid].copy()
audit["left_active"] = flags.loc[valid, "left_active"]
audit["right_active"] = flags.loc[valid, "right_active"]
audit["both_inactive"] = (
    (audit["left_active"] == 0) & (audit["right_active"] == 0)
)

print("\n" + "=" * 65)
print("ACTIVITY FLAG AUDIT")
print("=" * 65)

print("\nSTEP 1 — OVERALL")
print("Total windows:", len(df))
print("Valid windows:", len(audit))
print("Invalid/missing flag windows:", len(df) - len(audit))
print("Both inactive:", audit["both_inactive"].sum())
print(f"Both inactive (%): {100 * audit['both_inactive'].mean():.2f}%")

print("\nSTEP 2 — BY ACTIVITY")
activity = audit.groupby("activity_label").agg(
    total_windows=("both_inactive", "size"),
    both_inactive_windows=("both_inactive", "sum"),
    both_inactive_pct=("both_inactive", "mean")
)
activity["both_inactive_pct"] *= 100
print(activity.round(2).to_string())

if participant_col:
    print("\nSTEP 3 — BY PARTICIPANT")
    participant = audit.groupby(participant_col).agg(
        total_windows=("both_inactive", "size"),
        both_inactive_windows=("both_inactive", "sum"),
        both_inactive_pct=("both_inactive", "mean")
    )
    participant["both_inactive_pct"] *= 100
    print(participant.round(2).to_string())

    print("\nSTEP 4 — BY PARTICIPANT AND ACTIVITY")
    combined = audit.groupby(
        [participant_col, "activity_label"]
    ).agg(
        total_windows=("both_inactive", "size"),
        both_inactive_windows=("both_inactive", "sum"),
        both_inactive_pct=("both_inactive", "mean")
    )
    combined["both_inactive_pct"] *= 100
    print(combined.round(2).to_string())
    combined.to_csv("activity_flags_by_participant_and_activity.csv")
else:
    print("\nParticipant column not found.")
    print("Available columns:", df.columns.tolist())

print("\nSTEP 5 — FLAG COMBINATIONS")
combinations = audit.groupby(
    ["left_active", "right_active"]
).size().to_frame("windows")
combinations["percentage"] = 100 * combinations["windows"] / len(audit)
print(combinations.round(2).to_string())

print("\nAUDIT FINISHED — ORIGINAL DATA NOT MODIFIED")
