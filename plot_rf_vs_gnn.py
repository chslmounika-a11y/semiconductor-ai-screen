import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

df = pd.read_csv("data/rf_vs_gnn_benchmark.csv")
labels = [f"{f}\n({m})" for f, m in zip(df["formula"], df["mp_id"])]
x = np.arange(len(df))
w = 0.38

plt.figure(figsize=(12, 5.5))
plt.bar(x - w/2, df["abs_error_eV"], w, label="Random Forest (Composition)", color="#C44E52")
plt.bar(x + w/2, df["gnn_error_eV"], w, label="MEGNet (3D GNN)", color="#2E86AB")
plt.xticks(x, labels, rotation=45, ha="right", fontsize=8.5)
plt.ylabel("Absolute Band-Gap Error (eV)")
plt.title("Composition-Only RF vs. 3D GNN (MEGNet) on Top 15 Failure Cases")
plt.legend()
plt.grid(axis="y", linestyle="--", alpha=0.4)
plt.tight_layout()
plt.savefig("data/rf_vs_gnn_comparison.png", dpi=300)
print("Saved data/rf_vs_gnn_comparison.png")
