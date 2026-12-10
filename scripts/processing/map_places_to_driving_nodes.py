import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[2]

PLACES_FILE = ROOT / "data/processed/places/cairo_places_enriched_v2.parquet"
NODES_FILE = ROOT / "data/raw/transportation/cairo_driving_nodes.parquet"
NODE_INDEX_FILE = ROOT / "data/processed/transportation/cairo_driving_node_index.npz"

OUTPUT_FILE = ROOT / "data/processed/transportation/cairo_places_driving_node_mapping.parquet"
REPORT_FILE = ROOT / "logs/driving_node_mapping_report.json"

EARTH_RADIUS_M = 6_371_000


def coordinates_to_xyz(lat, lon):
    lat = np.radians(lat)
    lon = np.radians(lon)

    x = np.cos(lat) * np.cos(lon)
    y = np.cos(lat) * np.sin(lon)
    z = np.sin(lat)

    return np.column_stack((x, y, z))


def main():
    print("Loading places...")
    places = pd.read_parquet(PLACES_FILE)

    print("Loading driving nodes...")
    nodes = pd.read_parquet(
        NODES_FILE,
        columns=["id", "lon", "lat"]
    )

    with np.load(NODE_INDEX_FILE) as data:
        node_ids = data["osm_node_id"]

    # Match coordinates to the sorted node index.
    nodes = (
        nodes.drop_duplicates("id")
        .set_index("id")
        .reindex(node_ids)
        .reset_index()
    )

    tree = cKDTree(
        coordinates_to_xyz(
            nodes["lat"].to_numpy(),
            nodes["lon"].to_numpy()
        )
    )

    place_xyz = coordinates_to_xyz(
        places["latitude"].to_numpy(),
        places["longitude"].to_numpy()
    )

    chord_distances, indices = tree.query(place_xyz, k=1)

    # Convert spherical chord distance to great-circle distance.
    angular_distances = 2 * np.arcsin(
        np.clip(chord_distances / 2, 0, 1)
    )

    snap_distances = angular_distances * EARTH_RADIUS_M

    result = places[["place_id", "name", "category", "latitude", "longitude"]].copy()

    result["nearest_node_id"] = node_ids[indices]
    result["nearest_node_latitude"] = nodes["lat"].to_numpy()[indices]
    result["nearest_node_longitude"] = nodes["lon"].to_numpy()[indices]
    result["snap_distance_m"] = snap_distances

    result["mapping_status"] = np.select(
        [
            result["snap_distance_m"] <= 50,
            result["snap_distance_m"] <= 100,
            result["snap_distance_m"] <= 250
        ],
        [
            "CLOSE",
            "ACCEPTABLE",
            "REVIEW"
        ],
        default="FAR"
    )

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)

    result.to_parquet(OUTPUT_FILE, index=False)

    report = {
        "total_places": len(result),
        "mapped_places": int(result["nearest_node_id"].notna().sum()),
        "mean_snap_distance_m": float(result["snap_distance_m"].mean()),
        "median_snap_distance_m": float(result["snap_distance_m"].median()),
        "max_snap_distance_m": float(result["snap_distance_m"].max()),
        "mapping_status": {
            str(k): int(v)
            for k, v in result["mapping_status"].value_counts().items()
        },
        "output": str(OUTPUT_FILE.relative_to(ROOT))
    }

    with open(REPORT_FILE, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=4)

    print("\n========== DRIVING NODE MAPPING ==========")
    print(json.dumps(report, indent=4))


if __name__ == "__main__":
    main()
