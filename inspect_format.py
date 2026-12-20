
from pathlib import Path

folder = Path("data/reference_spectra")

files = list(folder.rglob("*.asd.txt"))
sr_files = list(folder.rglob("*.sr.txt"))

selected = []

if files:
    selected.append(files[0])

if sr_files:
    selected.append(sr_files[0])

for path in selected:
    print("\n" + "=" * 65)
    print("FILE:", path.name)

    lines = path.read_text(
        encoding="utf-8",
        errors="replace"
    ).splitlines()

    header_index = None

    for i, line in enumerate(lines):
        s = line.strip().lower()

        if s.startswith("wavelength") or s.startswith("wvl"):
            header_index = i
            break

    if header_index is None:
        print("Header not found")
        continue

    print("\nHeader:")
    print(lines[header_index])

    print("\nFirst 5 data rows:")

    for line in lines[header_index + 1:header_index + 6]:
        print(repr(line))

    print("\nLast 3 data rows:")

    for line in lines[-3:]:
        print(repr(line))
