import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from scipy.sparse import load_npz
from scipy.sparse.csgraph import dijkstra

ROOT = Path(__file__).resolve().parents[2]

GRAPH_FILE = ROOT / "data/processed/transportation/cairo_driving_graph.npz"
NODE_FILE = ROOT / "data/processed/transportation/cairo_driving_node_index.npz"
ACCESS_FILE = ROOT / "data/processed/transportation/cairo_places_driving_routing_access.parquet"

OUTPUT_FILE = ROOT / "data/processed/transportation/cairo_driving_distance_matrix.parquet"
REPORT_FILE = ROOT / "logs/driving_distance_matrix_report.json"

BATCH_SIZE = 25

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)


def main():
    logging.info("Loading directed driving graph...")
    graph = load_npz(GRAPH_FILE)

    logging.info("Loading node index...")
    with np.load(NODE_FILE) as data:
        node_ids = data["osm_node_id"].copy()

    node_id_to_index = {
        int(node_id): i
        for i, node_id in enumerate(node_ids)
    }

    logging.info("Loading eligible places...")
    places = pd.read_parquet(ACCESS_FILE)

    places = places[
        places["routing_eligible"]
    ].copy()

    places["graph_index"] = places["nearest_node_id"].map(
        lambda x: node_id_to_index.get(int(x))
    )

    places = places.dropna(subset=["graph_index"]).copy()
    places["graph_index"] = places["graph_index"].astype(int)

    places = places.drop_duplicates(
        subset=["place_id"]
    ).reset_index(drop=True)

    logging.info("Eligible places: %s", len(places))

    target_graph_indices = places["graph_index"].to_numpy()

    records = []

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
            directed=True,
            indices=source_indices,
            return_predecessors=False
        )

        for local_idx, (_, source) in enumerate(batch.iterrows()):
            source_distances = distances[local_idx]

            place_distances = source_distances[
                target_graph_indices
            ]

            reachable_positions = np.flatnonzero(
                np.isfinite(place_distances)
            )

            for target_idx in reachable_positions:
                target = places.iloc[target_idx]

                distance_m = float(
                    place_distances[target_idx]
                )

                records.append({
                    "origin_place_id": source["place_id"],
                    "destination_place_id": target["place_id"],
                    "driving_network_distance_m": distance_m,
                    "routing_status": "REACHABLE"
                })

        del distances

    logging.info("Creating driving distance matrix...")
    result = pd.DataFrame(records)

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    result.to_parquet(OUTPUT_FILE, index=False)

    report = {
        "total_eligible_places": len(places),
        "reachable_directed_pairs_including_self": len(result),
        "unique_origins": int(result["origin_place_id"].nunique()),
        "unique_destinations": int(result["destination_place_id"].nunique()),
        "batch_size": BATCH_SIZE,
        "directed": True,
        "outputs": {
            "matrix": str(OUTPUT_FILE.relative_to(ROOT))
        }
    }

    with open(REPORT_FILE, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=4)

    logging.info("Completed successfully.")

    print("\n========== DRIVING DISTANCE MATRIX ==========")
    print(json.dumps(report, indent=4))


if __name__ == "__main__":
    main()
