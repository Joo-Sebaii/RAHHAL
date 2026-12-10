import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = ROOT / "data/processed/transportation/cairo_walking_distance_matrix.parquet"
OUTPUT_FILE = ROOT / "logs/walking_distance_matrix_validation.json"

df = pd.read_parquet(INPUT_FILE)

# Basic checks
negative = int((df["walking_distance_m"] < 0).sum())
zero = int((df["walking_distance_m"] == 0).sum())
missing = int(df["walking_distance_m"].isna().sum())
non_finite = int(
    (~np.isfinite(df["walking_distance_m"])).sum()
)

# Self-route validation
self_routes = df[
    df["origin_place_id"] == df["destination_place_id"]
]

# Symmetry validation
reverse = df.rename(columns={
    "origin_place_id": "destination_place_id",
    "destination_place_id": "origin_place_id",
    "walking_distance_m": "reverse_distance_m"
})

symmetry = df.merge(
    reverse,
    on=["origin_place_id", "destination_place_id"],
    how="left"
)

symmetry["difference"] = (
    symmetry["walking_distance_m"] -
    symmetry["reverse_distance_m"]
).abs()

report = {
    "total_pairs": len(df),
    "unique_origins": int(df["origin_place_id"].nunique()),
    "unique_destinations": int(df["destination_place_id"].nunique()),
    "negative_distances": negative,
    "zero_distances": zero,
    "missing_distances": missing,
    "non_finite_distances": non_finite,
    "self_routes": len(self_routes),
    "self_routes_all_zero": bool(
        len(self_routes) == df["origin_place_id"].nunique()
        and (self_routes["walking_distance_m"] == 0).all()
    ),
    "missing_reverse_routes": int(
        symmetry["reverse_distance_m"].isna().sum()
    ),
    "max_symmetry_difference_m": float(
        symmetry["difference"].max()
    ),
    "distance_min_m": float(df["walking_distance_m"].min()),
    "distance_median_m": float(df["walking_distance_m"].median()),
    "distance_mean_m": float(df["walking_distance_m"].mean()),
    "distance_max_m": float(df["walking_distance_m"].max()),
    "validation_passed": bool(
        negative == 0
        and missing == 0
        and non_finite == 0
        and len(self_routes) == df["origin_place_id"].nunique()
        and (self_routes["walking_distance_m"] == 0).all()
        and symmetry["reverse_distance_m"].notna().all()
        and symmetry["difference"].max() < 0.01
    )
}

OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
    json.dump(report, f, indent=4)

print("\n========== WALKING MATRIX VALIDATION ==========")
print(json.dumps(report, indent=4))
