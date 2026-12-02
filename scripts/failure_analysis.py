import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pymatgen.core import Composition
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor

df = pd.read_csv("data/clean_semiconductors.csv")

def featurize(formula):
    comp = Composition(formula)
    elems = list(comp.elements)
    weights = [comp.get_atomic_fraction(el) for el in elems]
    z_vals = [el.Z for el in elems]
    en_vals = [el.X if el.X is not None else 0.0 for el in elems]
    mass_vals = [float(el.atomic_mass) for el in elems]
    row_vals = [el.row for el in elems]
    group_vals = [el.group for el in elems]

    return pd.Series({
        "mean_Z": np.average(z_vals, weights=weights),
        "std_Z": np.std(z_vals),
        "mean_EN": np.average(en_vals, weights=weights),
        "diff_EN": max(en_vals) - min(en_vals),
        "mean_mass": np.average(mass_vals, weights=weights),
        "mean_row": np.average(row_vals, weights=weights),
        "mean_group": np.average(group_vals, weights=weights),
        "num_elements": len(elems),
    })

X = df["formula"].apply(featurize)
X["formation_energy_eV"] = df["formation_energy_eV"]
X["density"] = df["density"]
y = df["band_gap_eV"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)
model.fit(X_train, y_train)

# Attach predictions and errors back to the test metadata
results = df.loc[X_test.index, ["mp_id", "formula", "band_gap_eV", "density", "direct_gap"]].copy()
results["predicted_gap_eV"] = np.round(model.predict(X_test), 3)
results["abs_error_eV"] = np.round(np.abs(results["band_gap_eV"] - results["predicted_gap_eV"]), 3)

# Flag transition metals (d-block)
def has_transition_metal(formula):
    return any(el.is_transition_metal for el in Composition(formula).elements)

results["has_TM"] = results["formula"].apply(has_transition_metal)

# Top 15 worst predictions
worst = results.sort_values("abs_error_eV", ascending=False).head(15)
print("=== TOP 15 WORST ML PREDICTIONS ===")
print(worst[["mp_id", "formula", "band_gap_eV", "predicted_gap_eV", "abs_error_eV", "has_TM"]].to_string(index=False))

# Compare MAE: Transition-metal compounds vs Main-group compounds
tm_mae = results[results["has_TM"]]["abs_error_eV"].mean()
mg_mae = results[~results["has_TM"]]["abs_error_eV"].mean()
print(f"\nMAE on Transition-Metal compounds: {tm_mae:.3f} eV")
print(f"MAE on Main-Group compounds:       {mg_mae:.3f} eV")

# Save full error table
results.sort_values("abs_error_eV", ascending=False).to_csv("data/ml_error_analysis.csv", index=False)

# Plot Error Distribution
plt.figure(figsize=(8, 5))
plt.hist(results["abs_error_eV"], bins=40, color="#C44E52", edgecolor="white", alpha=0.85)
plt.axvline(results["abs_error_eV"].mean(), color="black", linestyle="--", label=f"Mean Error = {results['abs_error_eV'].mean():.3f} eV")
plt.xlabel("Absolute Prediction Error |DFT - ML| (eV)")
plt.ylabel("Number of Materials")
plt.title("Error Distribution: Where Composition-Only ML Fails")
plt.legend()
plt.grid(True, linestyle="--", alpha=0.4)
plt.tight_layout()
plt.savefig("data/error_distribution.png", dpi=300)
print("\nSaved error table to data/ml_error_analysis.csv and plot to data/error_distribution.png")
