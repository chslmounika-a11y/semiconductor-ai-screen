import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pymatgen.core import Composition
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

df = pd.read_csv("data/clean_semiconductors.csv")

# Feature engineering: extract physical/chemical descriptors from each formula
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
        "formation_energy_eV": None,  # placeholder filled below
        "density": None,
    })

print("Generating chemical descriptors for 6,519 materials...")
X = df["formula"].apply(featurize)
X["formation_energy_eV"] = df["formation_energy_eV"]
X["density"] = df["density"]
y = df["band_gap_eV"]

# Split into 80% training, 20% testing
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train Random Forest model
print("Training Random Forest Regressor...")
model = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)
model.fit(X_train, y_train)

# Evaluate
y_pred = model.predict(X_test)
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"\nModel Performance on Test Set ({len(y_test)} unseen materials):")
print(f"  Mean Absolute Error (MAE): {mae:.3f} eV")
print(f"  R² Score:                  {r2:.3f}")

# Feature importance
importances = pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=False)
print("\nTop 5 Most Important Features:")
print(importances.head(5))

# Parity Plot: Actual DFT vs ML Predicted
plt.figure(figsize=(7, 7))
plt.scatter(y_test, y_pred, alpha=0.4, s=15, color="#2E86AB")
plt.plot([2.0, 5.0], [2.0, 5.0], "r--", lw=2, label="Perfect Prediction")
plt.xlabel("Actual DFT Band Gap (eV)")
plt.ylabel("ML Predicted Band Gap (eV)")
plt.title(f"Random Forest Band Gap Prediction (MAE = {mae:.3f} eV, R² = {r2:.3f})")
plt.legend()
plt.grid(True, linestyle="--", alpha=0.4)
plt.tight_layout()
plt.savefig("data/ml_parity_plot.png", dpi=300)
print("\nSaved parity plot to data/ml_parity_plot.png")
