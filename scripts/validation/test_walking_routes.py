import json
from pathlib import Path

import numpy as np
import pandas as pd

from scipy.sparse import load_npz
from scipy.sparse.csgraph import dijkstra

ROOT = Path(__file__).resolve().parents[2]

GRAPH_FILE = ROOT / "data/processed/transportation/cairo_walking_graph.npz"
NODE_INDEX_FILE = ROOT / "data/processed/transportation/cairo_walking_node_index.npz"
MAPPING_FILE = ROOT / "data/processed/transportation/cairo_places_walking_node_mapping.parquet"

OUTPUT_FILE = ROOT / "data/processed/transportation/walking_route_test.csv"
REPORT_FILE = ROOT / "logs/walking_route_test.json"

EARTH_RADIUS_M = 6_371_000
WALKING_SPEED_KMH = 4.5


def haversine(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = np.radians(
        [lat1, lon1, lat2, lon2]
    )

    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = (
        np.sin(dlat / 2) ** 2
        + np.cos(lat1)
        * np.cos(lat2)
        * np.sin(dlon / 2) ** 2
    )

    return 2 * EARTH_RADIUS_M * np.arcsin(np.sqrt(a))


def main():
    print("Loading graph...")
    graph = load_npz(GRAPH_FILE)

    print("Loading node index...")
    with np.load(NODE_INDEX_FILE) as data:
        node_ids = data["osm_node_id"].copy()

    node_id_to_index = {
        int(node_id): i
        for i, node_id in enumerate(node_ids)
    }

    print("Loading place mappings...")
    places = pd.read_parquet(MAPPING_FILE)

    places = places[
        places["mapping_status"].isin(["CLOSE", "ACCEPTABLE"])
    ].copy()

    places["graph_index"] = places["nearest_node_id"].map(
        lambda x: node_id_to_index.get(int(x))
    )

    places = places.dropna(subset=["graph_index"])
    places["graph_index"] = places["graph_index"].astype(int)

    # Select 20 places distributed across the dataset.
    sample = places.sample(
        n=min(20, len(places)),
        random_state=42
    ).reset_index(drop=True)

    print("Selected places:", len(sample))

    results = []

    for i in range(len(sample)):
        source = sample.iloc[i]

        print(f"Processing source {i + 1}/{len(sample)}: {source['name']}")

        distances = dijkstra(
            graph,
            directed=False,
            indices=int(source["graph_index"]),
            return_predecessors=False,
        )

        for j in range(i + 1, len(sample)):
            destination = sample.iloc[j]

            network_distance = float(
                distances[int(destination["graph_index"])]
            )

            straight_distance = haversine(
                source["nearest_node_lat"],
                source["nearest_node_lon"],
                destination["nearest_node_lat"],
                destination["nearest_node_lon"],
            )

            reachable = np.isfinite(network_distance)

            walking_time = (
                network_distance / 1000 / WALKING_SPEED_KMH * 60
                if reachable else None
            )

            detour_ratio = (
                network_distance / straight_distance
                if reachable and straight_distance > 0
                else None
            )

            results.append({
                "origin_place_id": source["place_id"],
                "origin_name": source["name"],
                "destination_place_id": destination["place_id"],
                "destination_name": destination["name"],
                "reachable": bool(reachable),
                "straight_distance_m": straight_distance,
                "walking_distance_m": (
                    network_distance if reachable else None
                ),
                "walking_time_min": walking_time,
                "detour_ratio": detour_ratio,
            })

    result_df = pd.DataFrame(results)

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    result_df.to_csv(OUTPUT_FILE, index=False)

    reachable = result_df[result_df["reachable"]]

    report = {
        "sample_places": len(sample),
        "total_route_pairs": len(result_df),
        "reachable_pairs": len(reachable),
        "unreachable_pairs": int((~result_df["reachable"]).sum()),
        "reachability_pct": round(
            len(reachable) / len(result_df) * 100, 2
        ) if len(result_df) else 0,
        "mean_walking_distance_m": (
            float(reachable["walking_distance_m"].mean())
            if len(reachable) else None
        ),
        "mean_detour_ratio": (
            float(reachable["detour_ratio"].mean())
            if len(reachable) else None
        ),
        "output": str(OUTPUT_FILE.relative_to(ROOT)),
    }

    with open(REPORT_FILE, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=4)

    print("\n========== WALKING ROUTE TEST ==========")
    print(json.dumps(report, indent=4))

    print("\nSample routes:")
    print(
        result_df.head(10).to_string(index=False)
    )


if __name__ == "__main__":
    main()
