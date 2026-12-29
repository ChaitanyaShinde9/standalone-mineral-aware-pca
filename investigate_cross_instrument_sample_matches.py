
from pathlib import Path
from collections import defaultdict
from difflib import SequenceMatcher
import re

import pandas as pd


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent

DATA_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "normalized_lab_spectra"
    / "TA"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "cross_instrument_matching"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# SETTINGS
# ============================================================

# Similarity threshold for listing possible filename matches.
# These are candidates only, NOT confirmed specimen matches.
FUZZY_THRESHOLD = 0.75

# Maximum possible matches printed per SR-6500 file.
MAX_FUZZY_CANDIDATES = 3


# ============================================================
# IDENTIFY INSTRUMENT
# ============================================================

def identify_instrument(filename):

    name = filename.lower()

    if ".sr." in name or name.endswith(".sr.txt"):
        return "SR-6500"

    if ".asd." in name or name.endswith(".asd.txt"):
        return "ASD"

    return "Unknown"


# ============================================================
# NORMALIZE SAMPLE IDENTIFIER
# ============================================================

def normalize_sample_id(filename):

    name = filename.lower().strip()

    # Remove text file extension.
    if name.endswith(".txt"):
        name = name[:-4]

    # Remove instrument-specific extension.
    for suffix in [".sr", ".asd"]:
        if name.endswith(suffix):
            name = name[:-len(suffix)]
            break

    # Remove common separators at the end.
    name = name.rstrip("._- ")

    return name


# ============================================================
# LOAD FILE INVENTORY
# ============================================================

def load_inventory():

    if not DATA_DIR.exists():
        raise FileNotFoundError(
            f"Normalized data directory not found: {DATA_DIR}"
        )

    rows = []

    for path in sorted(DATA_DIR.iterdir()):

        if not path.is_file():
            continue

        instrument = identify_instrument(path.name)

        if instrument == "Unknown":
            continue

        sample_id = normalize_sample_id(path.name)

        rows.append({
            "filename": path.name,
            "sample_id": sample_id,
            "instrument": instrument,
            "path": str(path)
        })

    return pd.DataFrame(rows)


# ============================================================
# EXACT MATCHES
# ============================================================

def find_exact_matches(inventory):

    sr = inventory[
        inventory["instrument"] == "SR-6500"
    ]

    asd = inventory[
        inventory["instrument"] == "ASD"
    ]

    sr_groups = defaultdict(list)
    asd_groups = defaultdict(list)

    for _, row in sr.iterrows():
        sr_groups[row["sample_id"]].append(row["filename"])

    for _, row in asd.iterrows():
        asd_groups[row["sample_id"]].append(row["filename"])

    rows = []

    common_ids = sorted(
        set(sr_groups.keys()) & set(asd_groups.keys())
    )

    for sample_id in common_ids:

        for sr_file in sr_groups[sample_id]:

            for asd_file in asd_groups[sample_id]:

                rows.append({
                    "sample_id": sample_id,
                    "sr6500_filename": sr_file,
                    "asd_filename": asd_file,
                    "match_type": "Exact normalized filename ID",
                    "status": "Candidate - verify specimen identity"
                })

    return pd.DataFrame(rows)


# ============================================================
# FUZZY MATCH CANDIDATES
# ============================================================

def find_fuzzy_candidates(inventory, exact_matches):

    sr = inventory[
        inventory["instrument"] == "SR-6500"
    ]

    asd = inventory[
        inventory["instrument"] == "ASD"
    ]

    exact_sr_files = set()
    exact_asd_files = set()

    if not exact_matches.empty:
        exact_sr_files = set(
            exact_matches["sr6500_filename"]
        )
        exact_asd_files = set(
            exact_matches["asd_filename"]
        )

    rows = []

    for _, sr_row in sr.iterrows():

        sr_file = sr_row["filename"]
        sr_id = sr_row["sample_id"]

        # Exact matches are already listed separately.
        if sr_file in exact_sr_files:
            continue

        candidates = []

        for _, asd_row in asd.iterrows():

            asd_file = asd_row["filename"]

            if asd_file in exact_asd_files:
                continue

            asd_id = asd_row["sample_id"]

            similarity = SequenceMatcher(
                None,
                sr_id,
                asd_id
            ).ratio()

            if similarity >= FUZZY_THRESHOLD:

                candidates.append({
                    "sr6500_filename": sr_file,
                    "asd_filename": asd_file,
                    "sr6500_sample_id": sr_id,
                    "asd_sample_id": asd_id,
                    "similarity": similarity,
                    "status": "Unverified filename candidate"
                })

        candidates.sort(
            key=lambda x: x["similarity"],
            reverse=True
        )

        for candidate in candidates[:MAX_FUZZY_CANDIDATES]:
            rows.append(candidate)

    return pd.DataFrame(rows)


# ============================================================
# DUPLICATE ID AUDIT
# ============================================================

def find_duplicate_ids(inventory):

    rows = []

    for instrument in ["SR-6500", "ASD"]:

        selected = inventory[
            inventory["instrument"] == instrument
        ]

        counts = selected["sample_id"].value_counts()

        for sample_id, count in counts.items():

            if count > 1:

                matching_files = selected[
                    selected["sample_id"] == sample_id
                ]["filename"].tolist()

                rows.append({
                    "instrument": instrument,
                    "sample_id": sample_id,
                    "file_count": count,
                    "filenames": " | ".join(matching_files)
                })

    return pd.DataFrame(rows)


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("CROSS-INSTRUMENT SAMPLE MATCHING INVESTIGATION")
    print("=" * 70)

    print(f"\nInput directory:\n{DATA_DIR}")

    inventory = load_inventory()

    sr_count = (
        inventory["instrument"] == "SR-6500"
    ).sum()

    asd_count = (
        inventory["instrument"] == "ASD"
    ).sum()

    print("\nDATASET INVENTORY")
    print("-" * 70)

    print(f"Total instrument files : {len(inventory)}")
    print(f"SR-6500 files          : {sr_count}")
    print(f"ASD files              : {asd_count}")

    # Save complete inventory.
    inventory_path = OUTPUT_DIR / "instrument_file_inventory.csv"

    inventory.to_csv(
        inventory_path,
        index=False
    )

    # --------------------------------------------------------
    # Exact matches
    # --------------------------------------------------------

    exact_matches = find_exact_matches(inventory)

    exact_path = OUTPUT_DIR / "exact_match_candidates.csv"

    exact_matches.to_csv(
        exact_path,
        index=False
    )

    print("\nEXACT NORMALIZED SAMPLE-ID MATCHES")
    print("-" * 70)

    print(f"Matching sample IDs : {exact_matches['sample_id'].nunique() if not exact_matches.empty else 0}")
    print(f"Candidate file pairs: {len(exact_matches)}")

    if not exact_matches.empty:

        print("\nCandidate pairs:")

        print(
            exact_matches[
                [
                    "sample_id",
                    "sr6500_filename",
                    "asd_filename"
                ]
            ].head(20).to_string(index=False)
        )

        print(
            "\nIMPORTANT: Matching IDs are candidates. "
            "Confirm physical specimen identity using metadata."
        )

    else:
        print("No exact normalized sample-ID matches found.")

    # --------------------------------------------------------
    # Fuzzy matches
    # --------------------------------------------------------

    fuzzy_matches = find_fuzzy_candidates(
        inventory,
        exact_matches
    )

    fuzzy_path = OUTPUT_DIR / "fuzzy_match_candidates.csv"

    fuzzy_matches.to_csv(
        fuzzy_path,
        index=False
    )

    print("\nFUZZY FILENAME MATCH CANDIDATES")
    print("-" * 70)

    print(f"Possible filename pairs: {len(fuzzy_matches)}")

    if not fuzzy_matches.empty:

        print("\nTop candidates:")

        print(
            fuzzy_matches.nlargest(
                20,
                "similarity"
            )[
                [
                    "sr6500_filename",
                    "asd_filename",
                    "similarity"
                ]
            ].to_string(
                index=False,
                float_format=lambda x: f"{x:.3f}"
            )
        )

        print(
            "\nWARNING: Similar filenames do not prove "
            "that files belong to the same specimen."
        )

    else:
        print("No fuzzy candidates above the configured threshold.")

    # --------------------------------------------------------
    # Duplicate IDs
    # --------------------------------------------------------

    duplicates = find_duplicate_ids(inventory)

    duplicate_path = OUTPUT_DIR / "duplicate_sample_ids.csv"

    duplicates.to_csv(
        duplicate_path,
        index=False
    )

    print("\nDUPLICATE SAMPLE-ID AUDIT")
    print("-" * 70)

    print(f"Duplicate ID records: {len(duplicates)}")

    if not duplicates.empty:

        print(
            duplicates.head(15).to_string(index=False)
        )

    # --------------------------------------------------------
    # Final summary
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("INVESTIGATION COMPLETED")
    print("=" * 70)

    print(f"\nSR-6500 files              : {sr_count}")
    print(f"ASD files                  : {asd_count}")

    print(
        "Exact matching candidate pairs : "
        f"{len(exact_matches)}"
    )

    print(
        "Fuzzy matching candidate pairs : "
        f"{len(fuzzy_matches)}"
    )

    print(
        "Duplicate sample-ID records   : "
        f"{len(duplicates)}"
    )

    print("\nOUTPUT FILES")
    print("-" * 70)

    print("1. instrument_file_inventory.csv")
    print("2. exact_match_candidates.csv")
    print("3. fuzzy_match_candidates.csv")
    print("4. duplicate_sample_ids.csv")

    print(f"\nOutput directory:\n{OUTPUT_DIR}")

    print("\nSCIENTIFIC CAUTION")
    print("-" * 70)

    print(
        "Do not calculate paired instrument calibration errors "
        "until matching files are verified as measurements of "
        "the same physical specimen under comparable conditions."
    )


if __name__ == "__main__":
    main()
