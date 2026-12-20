
import pandas as pd

df = pd.read_csv("outputs/wavelength_importance.csv")

print("\n--- COLUMN SUMMARY ---")
print(df.describe().to_string())

print("\n--- TOP 15 WAVELENGTHS BY COMBINED IMPORTANCE ---")
print(
    df.nlargest(15, "combined_importance")[
        ["wavelength_nm", "variance", "fisher_score",
         "combined_importance", "weight"]
    ].to_string(index=False)
)

print("\n--- TOP 15 WAVELENGTHS BY FISHER SCORE ---")
print(
    df.nlargest(15, "fisher_score")[
        ["wavelength_nm", "variance", "fisher_score",
         "combined_importance", "weight"]
    ].to_string(index=False)
)

print("\n--- TOP 15 WAVELENGTHS BY VARIANCE ---")
print(
    df.nlargest(15, "variance")[
        ["wavelength_nm", "variance", "fisher_score",
         "combined_importance", "weight"]
    ].to_string(index=False)
)
