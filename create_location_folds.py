
from pathlib import Path
import pandas as pd

# --------------------------------------------------
# 1. Paths
# --------------------------------------------------

INPUT_CSV = Path("outputs/location_groups.csv")
OUTPUT_DIR = Path("outputs/location_folds")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# 2. Load and validate metadata
# --------------------------------------------------

df = pd.read_csv(INPUT_CSV)

required_columns = [
    "spectrum_name",
    "evaluation_class",
    "mineral_class",
    "Location",
    "location_group"
]

missing = [c for c in required_columns if c not in df.columns]

if missing:
    raise ValueError(f"Missing columns: {missing}")

if df["spectrum_name"].duplicated().any():
    raise ValueError("Duplicate spectrum names found.")

# --------------------------------------------------
# 3. Separate Part A and Part B
# --------------------------------------------------

part_a = df[df["evaluation_class"].isin(
    ["lithium_mineral", "TA"]
)].copy()

part_b = df[df["evaluation_class"] == "SC"].copy()

# --------------------------------------------------
# 4. Identify eligible Part A locations
# --------------------------------------------------

locations = sorted(part_a["location_group"].unique())

print("\nPART A: LOCATION FOLD SUMMARY")
print("--------------------------------")

print("Eligible locations:", len(locations))
print("Part A spectra:", len(part_a))
print("Part B SC spectra:", len(part_b))

# --------------------------------------------------
# 5. Create one fold per location
# --------------------------------------------------

fold_summaries = []

for fold_number, test_location in enumerate(locations, start=1):

    train = part_a[
        part_a["location_group"] != test_location
    ].copy()

    test = part_a[
        part_a["location_group"] == test_location
    ].copy()

    # Verify no location leakage
    train_locations = set(train["location_group"])
    test_locations = set(test["location_group"])

    if train_locations.intersection(test_locations):
        raise ValueError(
            f"Location leakage in fold {fold_number}"
        )

    # Save train and test records
    train["fold"] = fold_number
    train["partition"] = "train"

    test["fold"] = fold_number
    test["partition"] = "test"

    fold_data = pd.concat([train, test], ignore_index=True)

    fold_data.to_csv(
        OUTPUT_DIR / f"fold_{fold_number}.csv",
        index=False
    )

    # Class counts
    train_counts = train["mineral_class"].value_counts().to_dict()
    test_counts = test["mineral_class"].value_counts().to_dict()

    fold_summaries.append({
        "fold": fold_number,
        "held_out_location": test_location,
        "train_samples": len(train),
        "test_samples": len(test),
        "train_locations": len(train_locations),
        "test_locations": len(test_locations),
        "train_classes": str(train_counts),
        "test_classes": str(test_counts)
    })

# --------------------------------------------------
# 6. Save fold summary
# --------------------------------------------------

summary = pd.DataFrame(fold_summaries)

summary.to_csv(
    OUTPUT_DIR / "fold_summary.csv",
    index=False
)

# --------------------------------------------------
# 7. Save separate SC challenge set
# --------------------------------------------------

part_b.to_csv(
    OUTPUT_DIR / "part_b_spectral_confusion.csv",
    index=False
)

# --------------------------------------------------
# 8. Print summary
# --------------------------------------------------

print("\nFOLD DETAILS")
print("--------------------------------")

for _, row in summary.iterrows():

    print(
        f"\nFold {row['fold']}: "
        f"Held-out location = {row['held_out_location']}"
    )

    print("Training samples:", row["train_samples"])
    print("Testing samples :", row["test_samples"])
    print("Training classes:", row["train_classes"])
    print("Testing classes :", row["test_classes"])

print("\n--------------------------------")
print("Fold files saved in:", OUTPUT_DIR)
print("Part B SC file saved successfully.")
print("Total folds created:", len(summary))
