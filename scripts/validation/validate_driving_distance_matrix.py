import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = ROOT / "data/processed/transportation/cairo_driving_distance_matrix.parquet"
OUTPUT_FILE = ROOT / "logs/driving_distance_matrix_validation.json"

df = pd.read_parquet(INPUT_FILE)

distance = df["driving_network_distance_m"]

# Basic validation
negative = int((distance < 0).sum())
zero = int((distance == 0).sum())
missing = int(distance.isna().sum())
non_finite = int((~np.isfinite(distance)).sum())

# Self-route validation
self_routes = df[
    df["origin_place_id"] == df["destination_place_id"]
]

# Reverse-route comparison
reverse = df[[
    "origin_place_id",
    "destination_place_id",
    "driving_network_distance_m"
]].rename(columns={
    "origin_place_id": "destination_place_id",
    "destination_place_id": "origin_place_id",
    "driving_network_distance_m": "reverse_distance_m"
})

comparison = df.merge(
    reverse,
    on=["origin_place_id", "destination_place_id"],
    how="left"
)

reverse_available = comparison["reverse_distance_m"].notna()

difference = (
    comparison.loc[reverse_available, "driving_network_distance_m"]
    - comparison.loc[reverse_available, "reverse_distance_m"]
).abs()

asymmetric_pairs = int((difference > 0.01).sum())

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
        and (self_routes["driving_network_distance_m"] == 0).all()
    ),
    "missing_reverse_routes": int((~reverse_available).sum()),
    "asymmetric_pairs": asymmetric_pairs,
    "max_reverse_distance_difference_m": (
        float(difference.max()) if len(difference) else None
    ),
    "distance_min_m": float(distance.min()),
    "distance_median_m": float(distance.median()),
    "distance_mean_m": float(distance.mean()),
    "distance_max_m": float(distance.max()),
    "validation_passed": bool(
        negative == 0
        and missing == 0
        and non_finite == 0
        and len(self_routes) == df["origin_place_id"].nunique()
        and (self_routes["driving_network_distance_m"] == 0).all()
    )
}

OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
    json.dump(report, f, indent=4)

print("\n========== DRIVING MATRIX VALIDATION ==========")
print(json.dumps(report, indent=4))
