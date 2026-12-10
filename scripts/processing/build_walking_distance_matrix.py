import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from scipy.sparse import load_npz
from scipy.sparse.csgraph import dijkstra

ROOT = Path(__file__).resolve().parents[2]

GRAPH_FILE = ROOT / "data/processed/transportation/cairo_walking_graph.npz"
NODE_FILE = ROOT / "data/processed/transportation/cairo_walking_node_index.npz"
ACCESS_FILE = ROOT / "data/processed/transportation/cairo_places_routing_access.parquet"

OUTPUT_FILE = ROOT / "data/processed/transportation/cairo_walking_distance_matrix.parquet"
REPORT_FILE = ROOT / "logs/walking_distance_matrix_report.json"

WALKING_SPEED_KMH = 4.5
BATCH_SIZE = 25

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)


def main():
    logging.info("Loading walking graph...")
    graph = load_npz(GRAPH_FILE)

    logging.info("Loading node index...")
    with np.load(NODE_FILE) as data:
        node_ids = data["osm_node_id"].copy()

    node_id_to_index = {
        int(node_id): i
        for i, node_id in enumerate(node_ids)
    }

    logging.info("Loading place routing access...")
    places = pd.read_parquet(ACCESS_FILE)

    places["graph_index"] = places["nearest_node_id"].map(
        lambda x: node_id_to_index.get(int(x))
    )

    places = places.dropna(subset=["graph_index"]).copy()
    places["graph_index"] = places["graph_index"].astype(int)

    # Keep all places, including separate components.
    places = places.drop_duplicates(
        subset=["place_id"]
    ).reset_index(drop=True)

    logging.info("Places available: %s", len(places))

    records = []
    target_graph_indices = places["graph_index"].to_numpy()

    for start in range(0, len(places), BATCH_SIZE):
        batch = places.iloc[start:start + BATCH_SIZE]

        logging.info(
            "Processing source places %s-%s of %s",
            start + 1,
            start + len(batch),
            len(places)
        )

        source_indices = batch["graph_index"].to_numpy()

        distances = dijkstra(
            graph,
            directed=False,
            indices=source_indices,
            return_predecessors=False
        )

        for local_idx, (_, source) in enumerate(batch.iterrows()):
            source_distances = distances[local_idx]

            # Get distances only to the actual place nodes.
            place_distances = source_distances[target_graph_indices]

            reachable_positions = np.flatnonzero(
                np.isfinite(place_distances)
            )

            for target_idx in reachable_positions:
                target = places.iloc[target_idx]
                distance_m = float(place_distances[target_idx])

                records.append({
                    "origin_place_id": source["place_id"],
                    "destination_place_id": target["place_id"],
                    "walking_distance_m": distance_m,
                    "walking_time_min": (
                        distance_m / 1000 / WALKING_SPEED_KMH * 60
                    ),
                    "routing_status": "REACHABLE"
                })

        del distances

    logging.info("Creating distance matrix table...")
    result = pd.DataFrame(records)

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    result.to_parquet(OUTPUT_FILE, index=False)

    report = {
        "total_places": len(places),
        "reachable_pairs_including_self": len(result),
        "unique_origin_places": int(
            result["origin_place_id"].nunique()
        ),
        "unique_destination_places": int(
            result["destination_place_id"].nunique()
        ),
        "walking_speed_kmh": WALKING_SPEED_KMH,
        "batch_size": BATCH_SIZE,
        "output": str(OUTPUT_FILE.relative_to(ROOT))
    }

    REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)

    with open(REPORT_FILE, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=4)

    logging.info("Completed successfully.")
    print("\n========== WALKING DISTANCE MATRIX ==========")
    print(json.dumps(report, indent=4))


if __name__ == "__main__":
    main()
