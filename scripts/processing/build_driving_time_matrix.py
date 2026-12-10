import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import load_npz
from scipy.sparse.csgraph import dijkstra
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data/processed/transportation"

GRAPH_FILE = DATA_DIR / "cairo_driving_time_graph.npz"
NODE_INDEX_FILE = DATA_DIR / "cairo_driving_node_index.npz"
MAPPING_FILE = DATA_DIR / "cairo_places_driving_node_mapping.parquet"

OUTPUT_FILE = DATA_DIR / "cairo_driving_time_matrix.parquet"
REPORT_FILE = ROOT / "logs/driving_time_matrix_report.json"

BATCH_SIZE = 25

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)


def find_column(df, candidates, description):
    for column in candidates:
        if column in df.columns:
            return column

    raise ValueError(
        f"Cannot identify {description}. "
        f"Available columns: {df.columns.tolist()}"
    )


def main():
    logging.info("Loading time graph...")

    graph = load_npz(GRAPH_FILE).tocsr()

    node_data = np.load(NODE_INDEX_FILE)
    node_ids = node_data["osm_node_id"]

    logging.info("Graph shape: %s", graph.shape)

    logging.info("Loading place mapping...")

    mapping = pd.read_parquet(MAPPING_FILE)

    place_col = find_column(
        mapping,
        ["place_id"],
        "place ID column"
    )

    node_col = find_column(
        mapping,
        [
            "nearest_node_id",
            "driving_node_id",
            "nearest_osm_node_id",
            "node_id",
            "osm_node_id"
        ],
        "nearest driving node ID column"
    )

    status_col = next(
        (
            c for c in [
                "mapping_status",
                "snap_status",
                "routing_status"
            ]
            if c in mapping.columns
        ),
        None
    )

    if status_col:
        eligible = mapping[
            mapping[status_col]
            .astype(str)
            .str.upper()
            .isin(["CLOSE", "ACCEPTABLE", "REVIEW"])
        ].copy()
    else:
        eligible = mapping.copy()

    eligible = eligible.dropna(
        subset=[place_col, node_col]
    ).copy()

    eligible[node_col] = eligible[node_col].astype(np.int64)

    # Map OSM node IDs to graph indices.
    sorted_positions = np.searchsorted(
        node_ids,
        eligible[node_col].to_numpy()
    )

    valid_positions = sorted_positions < len(node_ids)

    valid_positions[valid_positions] &= (
        node_ids[sorted_positions[valid_positions]]
        == eligible[node_col].to_numpy()[valid_positions]
    )

    eligible = eligible.loc[valid_positions].copy()
    eligible["graph_node_index"] = sorted_positions[valid_positions]

    eligible = eligible.drop_duplicates(
        subset=[place_col]
    ).reset_index(drop=True)

    logging.info("Eligible places: %s", len(eligible))

    place_ids = eligible[place_col].to_numpy()
    graph_indices = eligible["graph_node_index"].to_numpy(
        dtype=np.int64
    )

    total_possible = len(eligible) ** 2
    total_reachable = 0
    writer = None

    logging.info("Calculating shortest travel times...")

    for start in range(0, len(eligible), BATCH_SIZE):
        end = min(start + BATCH_SIZE, len(eligible))

        batch_indices = graph_indices[start:end]

        distances = dijkstra(
            graph,
            directed=True,
            indices=batch_indices,
            return_predecessors=False
        )

        destination_distances = distances[:, graph_indices]

        origin_positions, destination_positions = np.where(
            np.isfinite(destination_distances)
        )

        travel_times_s = destination_distances[
            origin_positions,
            destination_positions
        ]

        batch_df = pd.DataFrame({
            "origin_place_id": place_ids[
                start + origin_positions
            ],
            "destination_place_id": place_ids[
                destination_positions
            ],
            "driving_network_time_s": travel_times_s,
            "driving_network_time_min": travel_times_s / 60,
            "routing_status": "REACHABLE"
        })

        table = pa.Table.from_pandas(
            batch_df,
            preserve_index=False
        )

        if writer is None:
            writer = pq.ParquetWriter(
                OUTPUT_FILE,
                table.schema,
                compression="snappy"
            )

        writer.write_table(table)

        total_reachable += len(batch_df)

        logging.info(
            "Processed origins %s/%s | Reachable pairs: %s",
            end,
            len(eligible),
            total_reachable
        )

    if writer is not None:
        writer.close()

    report = {
        "eligible_places": int(len(eligible)),
        "total_possible_pairs": int(total_possible),
        "reachable_pairs": int(total_reachable),
        "unreachable_pairs": int(total_possible - total_reachable),
        "reachability_percentage": round(
            total_reachable / total_possible * 100,
            2
        ) if total_possible else 0,
        "batch_size": BATCH_SIZE,
        "graph_weight_unit": "seconds",
        "outputs": {
            "matrix": str(OUTPUT_FILE.relative_to(ROOT))
        }
    }

    REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)

    with open(REPORT_FILE, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=4)

    print("\n========== DRIVING TIME MATRIX ==========")
    print(json.dumps(report, indent=4))


if __name__ == "__main__":
    main()
