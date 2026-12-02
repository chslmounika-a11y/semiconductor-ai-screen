import typing
import typing_extensions
for attr in ("NotRequired", "Required", "Self"):
    if not hasattr(typing, attr):
        setattr(typing, attr, getattr(typing_extensions, attr))

import pandas as pd
from mp_api.client import MPRester

import os
API_KEY = os.environ.get("MP_API_KEY")

with MPRester(API_KEY) as mpr:
    docs = mpr.materials.summary.search(
        band_gap=(2.0, 5.0),
        energy_above_hull=(0, 0.05),
        nelements=(2, 3),
        fields=[
            "material_id",
            "formula_pretty",
            "band_gap",
            "energy_above_hull",
            "formation_energy_per_atom",
            "density",
            "is_gap_direct",
        ],
    )

records = [
    {
        "mp_id": d.material_id,
        "formula": d.formula_pretty,
        "band_gap_eV": round(d.band_gap, 3),
        "e_above_hull_eV": round(d.energy_above_hull, 4),
        "formation_energy_eV": round(d.formation_energy_per_atom, 3),
        "density": round(d.density, 3),
        "direct_gap": d.is_gap_direct,
    }
    for d in docs
]

df = pd.DataFrame(records)
df.to_csv("data/wide_bandgap_candidates.csv", index=False)
print(f"Downloaded {len(df)} candidate materials!")
print(df.head(10))
