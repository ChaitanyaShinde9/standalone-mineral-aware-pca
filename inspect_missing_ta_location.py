import pandas as pd
from pathlib import Path

workbook = Path(
    r"data\lithium_spectra\Database\Spectra_list_complete_fixed.xlsx"
)

target_names = ["TA.G.453_A1.0248.sr", "TA.G.453_A1.02248.sr"]

xls = pd.ExcelFile(workbook)

print("=" * 75)
print("MISSING TA SPECTRUM — WORKBOOK METADATA INVESTIGATION")
print("=" * 75)

for sheet in xls.sheet_names:
    df = pd.read_excel(workbook, sheet_name=sheet)

    filename_columns = [
        col for col in df.columns
        if any(word in str(col).lower()
               for word in ["spectrum name", "filename", "file name"])
    ]

    if not filename_columns:
        continue

    for col in filename_columns:
        values = df[col].astype(str)

        mask = values.str.contains(
            r"TA\.G\.453_A1\.0?2248|TA\.G\.453_A1\.0248",
            case=False,
            regex=True,
            na=False
        )

        if mask.any():
            print(f"\nSHEET: {sheet}")
            print(f"MATCHING COLUMN: {col}")
            print(df.loc[mask].to_string(index=False))

print("\nInvestigation complete. No workbook changes made.")