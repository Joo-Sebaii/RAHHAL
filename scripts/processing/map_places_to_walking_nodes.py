import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[2]

PLACES_FILE = ROOT / "data/processed/places/cairo_places_enriched_v2.parquet"
NODES_FILE = ROOT / "data/processed/transportation/cairo_walking_node_index.npz"

OUTPUT_DIR = ROOT / "data/processed/transportation"
REPORT_DIR = ROOT / "logs"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

EARTH_RADIUS_M = 6_371_000


def to_xyz(lat, lon):
    lat = np.radians(lat)
    lon = np.radians(lon)

    x = np.cos(lat) * np.cos(lon)
    y = np.cos(lat) * np.sin(lon)
    z = np.sin(lat)

    return np.column_stack([x, y, z])


def main():
    print("Loading places...")

    places = pd.read_parquet(PLACES_FILE)

    print("Places:", len(places))

    print("Loading walking node index...")

    with np.load(NODES_FILE) as data:
        node_ids = data["osm_node_id"].copy()
        node_lon = data["longitude"].copy()
        node_lat = data["latitude"].copy()

    print("Walking nodes:", len(node_ids))

    print("Building spatial index...")

    node_xyz = to_xyz(node_lat, node_lon)
    tree = cKDTree(node_xyz)

    print("Finding nearest walking nodes...")

    place_xyz = to_xyz(
        places["latitude"].to_numpy(),
        places["longitude"].to_numpy(),
    )

    chord_distances, indices = tree.query(
        place_xyz,
        k=1,
        workers=2,
    )

    # Convert spherical chord distance into approximate
    # great-circle distance in metres.
    distances_m = (
        2 * EARTH_RADIUS_M
        * np.arcsin(np.clip(chord_distances / 2, 0, 1))
    )

    result = places[["place_id", "name", "category"]].copy()

    result["nearest_node_id"] = node_ids[indices]
    result["nearest_node_lat"] = node_lat[indices]
    result["nearest_node_lon"] = node_lon[indices]
    result["snap_distance_m"] = distances_m

    result["mapping_status"] = np.select(
        [
            distances_m <= 50,
            distances_m <= 100,
            distances_m <= 250,
        ],
        [
            "CLOSE",
            "ACCEPTABLE",
            "REVIEW",
        ],
        default="FAR",
    )

    output_path = OUTPUT_DIR / "cairo_places_walking_node_mapping.parquet"
    result.to_parquet(output_path, index=False)

    report = {
        "total_places": len(result),
        "mapped_places": int(result["nearest_node_id"].notna().sum()),
        "distance_mean_m": float(distances_m.mean()),
        "distance_median_m": float(np.median(distances_m)),
        "distance_max_m": float(distances_m.max()),
        "status_distribution": {
            str(k): int(v)
            for k, v in result["mapping_status"].value_counts().items()
        },
        "output": str(output_path.relative_to(ROOT)),
    }

    report_path = REPORT_DIR / "walking_node_mapping_report.json"

    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=4, ensure_ascii=False)

    print("\n========== PLACE-NODE MAPPING ==========")
    print(json.dumps(report, indent=4, ensure_ascii=False))

    print("\nFarthest 10 places:")
    print(
        result.nlargest(10, "snap_distance_m")[
            ["name", "category", "snap_distance_m", "mapping_status"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
