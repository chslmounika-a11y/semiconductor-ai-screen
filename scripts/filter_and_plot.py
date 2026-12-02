import pandas as pd
import matplotlib.pyplot as plt
from pymatgen.core import Composition

df = pd.read_csv("data/wide_bandgap_candidates.csv")

# Elements to exclude: radioactive (Z >= 84, Tc, Pm) + highly toxic/restricted
BAD_ELEMENTS = {
    "Tc", "Pm", "Po", "At", "Rn", "Fr", "Ra", "Ac", "Th", "Pa", "U",
    "Np", "Pu", "Am", "Cm", "Bk", "Cf", "Es", "Fm", "Md", "No", "Lr",
    "Cd", "Hg", "Pb", "Tl", "As", "Be"
}

def is_practical(formula):
    elements = {el.symbol for el in Composition(formula).elements}
    return elements.isdisjoint(BAD_ELEMENTS)

df["practical"] = df["formula"].apply(is_practical)
clean_df = df[df["practical"]].drop(columns=["practical"]).copy()
clean_df.to_csv("data/clean_semiconductors.csv", index=False)

print(f"Original candidates: {len(df)}")
print(f"After chemical filtering: {len(clean_df)}")

# Sanity check: see if famous wide-bandgap semiconductors are in our dataset
famous = clean_df[clean_df["formula"].isin(["GaN", "SiC", "AlN", "ZnO", "Ga2O3"])]
print("\nKnown industry benchmarks found:")
print(famous[["mp_id", "formula", "band_gap_eV", "e_above_hull_eV", "direct_gap"]].head(10))

# Plot Band Gap vs. Formation Energy
plt.figure(figsize=(8, 5))
direct = clean_df[clean_df["direct_gap"] == True]
indirect = clean_df[clean_df["direct_gap"] == False]

plt.scatter(indirect["formation_energy_eV"], indirect["band_gap_eV"], alpha=0.35, s=12, label="Indirect Gap", color="#4C72B0")
plt.scatter(direct["formation_energy_eV"], direct["band_gap_eV"], alpha=0.45, s=12, label="Direct Gap", color="#DD8452")

plt.xlabel("Formation Energy (eV/atom)")
plt.ylabel("Band Gap (eV)")
plt.title(f"Practical Wide-Bandgap Semiconductors (n = {len(clean_df)})")
plt.legend()
plt.grid(True, linestyle="--", alpha=0.4)
plt.tight_layout()
plt.savefig("data/bandgap_vs_formation_energy.png", dpi=200)
print("\nSaved plot to data/bandgap_vs_formation_energy.png")
