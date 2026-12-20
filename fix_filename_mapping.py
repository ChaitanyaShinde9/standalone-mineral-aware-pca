
from pathlib import Path
import pandas as pd

csv_path = Path("outputs/location_groups.csv")
backup_path = Path(
    "outputs/location_groups_before_filename_correction.csv"
)

# Read metadata
df = pd.read_csv(csv_path)

wrong_name = "TA.G.453_A1.02248.sr"
correct_name = "TA.G.453_A1.0248.sr"

# Check that the incorrect name occurs exactly once
matches = df["spectrum_name"] == wrong_name

if matches.sum() != 1:
    raise ValueError(
        f"Expected exactly one incorrect record, found {matches.sum()}"
    )

# Confirm that the corrected name is not already present
if (df["spectrum_name"] == correct_name).any():
    raise ValueError("Correct filename already exists in metadata.")

# Confirm the actual spectrum file exists
actual_file = Path(
    "data/reference_spectra/TA"
) / f"{correct_name}.txt"

if not actual_file.exists():
    raise FileNotFoundError(
        f"Actual spectrum file not found: {actual_file}"
    )

# Preserve original CSV as backup
df.to_csv(backup_path, index=False)

# Preserve original metadata name for traceability
df["original_spectrum_name"] = df["spectrum_name"]

# Correct only the mapping
df.loc[matches, "spectrum_name"] = correct_name

# Save corrected mapping
df.to_csv(csv_path, index=False)

print("Filename mapping corrected successfully.")
print(f"Original name : {wrong_name}")
print(f"Corrected name: {correct_name}")
print(f"Backup saved  : {backup_path}")
