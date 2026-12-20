
from pathlib import Path
import pandas as pd

# --------------------------------------------------
# 1. Define paths
# --------------------------------------------------

DATA_DIR = Path("data/reference_spectra")
GROUPS_CSV = Path("outputs/location_groups.csv")
OUTPUT_CSV = Path("outputs/filename_matching_report.csv")


# --------------------------------------------------
# 2. Normalize filenames
# --------------------------------------------------

def normalize_filename(name):
    """
    Make workbook spectrum names comparable
    with actual .txt filenames.

    Example:
    L.Lep.AL.481.1.asd.txt
    becomes:
    l.lep.al.481.1.asd
    """

    name = str(name).strip().lower()

    if name.endswith(".txt"):
        name = name[:-4]

    return name


# --------------------------------------------------
# 3. Load location grouping metadata
# --------------------------------------------------

if not DATA_DIR.exists():
    raise FileNotFoundError(f"Data folder not found: {DATA_DIR}")

if not GROUPS_CSV.exists():
    raise FileNotFoundError(f"CSV file not found: {GROUPS_CSV}")

groups = pd.read_csv(GROUPS_CSV)

required_columns = [
    "spectrum_name",
    "evaluation_class",
    "location_group"
]

for column in required_columns:
    if column not in groups.columns:
        raise ValueError(f"Missing required CSV column: {column}")

groups["normalized_name"] = (
    groups["spectrum_name"].apply(normalize_filename)
)


# --------------------------------------------------
# 4. Find all actual spectrum files
# --------------------------------------------------

actual_files = list(DATA_DIR.rglob("*.txt"))

# Ignore README and other non-spectrum text files.
actual_files = [
    file for file in actual_files
    if file.name.lower() != "readme.txt"
]

actual_df = pd.DataFrame({
    "actual_filename": [f.name for f in actual_files],
    "actual_path": [str(f) for f in actual_files],
})

actual_df["normalized_name"] = (
    actual_df["actual_filename"].apply(normalize_filename)
)


# --------------------------------------------------
# 5. Check duplicate names
# --------------------------------------------------

metadata_duplicates = groups[
    groups["normalized_name"].duplicated(keep=False)
]

actual_duplicates = actual_df[
    actual_df["normalized_name"].duplicated(keep=False)
]


# --------------------------------------------------
# 6. Match workbook records with actual files
# --------------------------------------------------

report = groups.merge(
    actual_df,
    on="normalized_name",
    how="left",
    validate="many_to_many"
)

report["match_status"] = report["actual_path"].apply(
    lambda x: "MATCHED" if pd.notna(x) else "NOT_FOUND"
)


# --------------------------------------------------
# 7. Print verification summary
# --------------------------------------------------

total_records = len(groups)
matched = (report["match_status"] == "MATCHED").sum()
unmatched = (report["match_status"] == "NOT_FOUND").sum()

print("\n========== FILENAME MATCHING REPORT ==========")

print(f"Workbook records       : {total_records}")
print(f"Actual .txt files      : {len(actual_df)}")
print(f"Matched records        : {matched}")
print(f"Unmatched records      : {unmatched}")

print("\nMetadata duplicate names:", len(metadata_duplicates))
print("Actual duplicate names  :", len(actual_duplicates))


# --------------------------------------------------
# 8. Display unmatched records
# --------------------------------------------------

if unmatched > 0:
    print("\nUNMATCHED SPECTRA:")

    print(
        report.loc[
            report["match_status"] == "NOT_FOUND",
            ["spectrum_name", "evaluation_class", "location_group"]
        ].to_string(index=False)
    )


# --------------------------------------------------
# 9. Save detailed report
# --------------------------------------------------

report.to_csv(OUTPUT_CSV, index=False)

print(f"\nDetailed report saved to: {OUTPUT_CSV}")


# --------------------------------------------------
# 10. Final status
# --------------------------------------------------

print("\n========== FINAL STATUS ==========")

if matched == total_records and unmatched == 0:
    print("SUCCESS: Every workbook record has a matching spectrum file.")
else:
    print("WARNING: Filename matching needs investigation.")

if len(metadata_duplicates) > 0:
    print("WARNING: Duplicate spectrum names found in metadata.")

if len(actual_duplicates) > 0:
    print("WARNING: Duplicate normalized filenames found in data.")


# --------------------------------------------------
# 11. Investigate the unmatched spectrum
# --------------------------------------------------

print("\n========== INVESTIGATING UNMATCHED FILE ==========")

target = "TA.G.453_A1.02248"

print("\nFiles containing '453':")

for file in actual_files:
    if "453" in file.name:
        print(file.name)

print("\nFiles containing '02248':")

for file in actual_files:
    if "02248" in file.name:
        print(file.name)

print("\nFiles beginning with 'TA.G':")

for file in actual_files:
    if file.name.upper().startswith("TA.G"):
        print(file.name)
