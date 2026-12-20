
from pathlib import Path
import pandas as pd

FOLD_DIR = Path("outputs/location_folds")

fold_files = sorted(
    [
        p for p in FOLD_DIR.glob("fold_*.csv")
        if p.stem.split("_")[1].isdigit()
    ],
    key=lambda p: int(p.stem.split("_")[1])
)
results = []

print("\n========== LOCATION FOLD AUDIT ==========")

for file in fold_files:

    df = pd.read_csv(file)

    train = df[df["partition"] == "train"]
    test = df[df["partition"] == "test"]

    # Check geographic separation
    train_locations = set(train["location_group"])
    test_locations = set(test["location_group"])

    leakage = bool(train_locations.intersection(test_locations))

    # Counts by evaluation class
    train_eval = train["evaluation_class"].value_counts().to_dict()
    test_eval = test["evaluation_class"].value_counts().to_dict()

    # Counts by mineral subtype
    train_minerals = (
        train["mineral_class"].dropna().value_counts().to_dict()
    )

    test_minerals = (
        test["mineral_class"].dropna().value_counts().to_dict()
    )

    held_out = ", ".join(sorted(test_locations))

    results.append({
        "fold": file.stem,
        "held_out_location": held_out,
        "train_samples": len(train),
        "test_samples": len(test),
        "train_Li": train_eval.get("lithium_mineral", 0),
        "train_TA": train_eval.get("TA", 0),
        "test_Li": test_eval.get("lithium_mineral", 0),
        "test_TA": test_eval.get("TA", 0),
        "train_lepidolite": train_minerals.get("lepidolite", 0),
        "train_petalite": train_minerals.get("petalite", 0),
        "train_spodumene": train_minerals.get("spodumene", 0),
        "test_lepidolite": test_minerals.get("lepidolite", 0),
        "test_petalite": test_minerals.get("petalite", 0),
        "test_spodumene": test_minerals.get("spodumene", 0),
        "location_leakage": leakage
    })

    print(f"\n{file.stem.upper()} - {held_out}")

    print("Training:", train_eval)
    print("Testing :", test_eval)

    print("Training mineral subtypes:", train_minerals)
    print("Testing mineral subtypes :", test_minerals)

    print("Location leakage:", leakage)

summary = pd.DataFrame(results)

output_path = FOLD_DIR / "fold_audit_summary.csv"
summary.to_csv(output_path, index=False)

print("\n========== FINAL AUDIT ==========")

print("Number of folds:", len(summary))
print("Total training/test records per fold are listed above.")
print("Any location leakage:", summary["location_leakage"].any())

print("\nSaved:", output_path)

if summary["location_leakage"].any():
    print("WARNING: Location leakage detected!")
else:
    print("SUCCESS: No location leakage detected.")
