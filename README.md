## High-Throughput Screening & ML Band-Gap Prediction of Wide-Bandgap Semiconductors

An end-to-end materials informatics pipeline that queries DFT data from the Materials Project, applies chemistry-driven filtering for practical wide-bandgap (WBG) semiconductors, trains a Random Forest band-gap predictor, and diagnoses physical-chemistry failure modes.

## Pipeline Overview
1. **Data Acquisition (`scripts/fetch_semiconductors.py`):** Queried **7,673** stable binary and ternary compounds (Eg between 2.0 and 5.0 eV, E_hull <= 0.05 eV/atom) via the Materials Project API.
2. **Chemical Filtering (`scripts/filter_and_plot.py`):** Removed radioactive (Z >= 84, Tc, Pm) and highly toxic/fab-restricted elements (Cd, Hg, Pb, Tl, As, Be), leaving **6,519** viable candidates.
   * *Domain Note:* Standard PBE-DFT underestimates band gaps by 30–50% (e.g., AlN at 4.05 eV vs. ~6.2 eV exp; Ga2O3 at 2.02 eV vs. ~4.8 eV exp; GaN falls below the 2.0 eV PBE cutoff).
3. **ML Band-Gap Prediction (`scripts/train_ml_model.py`):** Engineered composition-based physical descriptors using `pymatgen` and trained a Random Forest Regressor (80/20 split, 1,304 unseen test materials).
   * **MAE:** `0.325 eV` | **R²:** `0.706`
   * **Top Features:** `formation_energy_eV` (18.4%), `diff_EN` (14.0%), `mean_row` (12.3%) — recovering the physical link between bond strength, ionicity, and band gap.
4. **Failure Analysis (`scripts/failure_analysis.py`):** Identified where composition-only ML breaks down:
   * **Localized d/f-orbital systems** (e.g., Rb2TiCl6, Li4MnF6, EuB4O7, errors > 1.7 eV).
   * **Molecular solids** (e.g., CCl4, error 1.67 eV) misclassified as extended covalent/ionic networks.
   * **Polymorphs** (e.g., Gd2Si2O7), motivating 3D structure-aware Graph Neural Networks (GNNs) as the next iteration.

## Key Visualizations
| Screening Space | ML Parity Plot | Error Distribution |
| :---: | :---: | :---: |
| ![Screening](data/bandgap_vs_formation_energy.png) | ![Parity](data/ml_parity_plot.png) | ![Errors](data/error_distribution.png) |
## Phase 2: 3D Graph Neural Network Benchmark (MEGNet vs. Random Forest)
To test whether 3D crystal structure resolves the composition-only failure modes, the 15 worst RF predictions were benchmarked using a pretrained 3D GNN (`MEGNet-MP-2019.4.1-BandGap-mfi`, PBE fidelity) on their CIF structures (`scripts/benchmark_gnn.py`).

* **Overall Improvement:** Mean absolute error on the 15 hardest compounds dropped by **37%** (from **1.572 eV** with RF to **0.989 eV** with MEGNet).
* **Resolved by 3D Structure:** Molecular solids (`CCl4`: 1.674 eV → **0.004 eV**; `WOF4`: 1.366 eV → **0.174 eV**) and complex halides/borates (`Rb2TiCl6`, `BaSbF7`, `CsGaCl4`, `ZnB4O7`) saw errors collapse to 0.03–0.23 eV.
* **Remaining GNN Blind Spot:** Strongly correlated lanthanides and magnetic transition-metal compounds (`Gd2Si2O7` polymorphs, `LiFeF4`, `EuB4O7`) were mispredicted as metallic (~0 eV) or severely underestimated, highlighting the need for explicit spin-polarization and magnetic-ordering representations in GNNs.
  
![RF vs GNN Comparison](rf_vs_gnn_comparison.png)
## How to Run
```bash
pip install -r requirements.txt
export MP_API_KEY="your_materials_project_api_key"
python3 scripts/fetch_semiconductors.py
python3 scripts/filter_and_plot.py
python3 scripts/train_ml_model.py
python3 scripts/failure_analysis.py
```
