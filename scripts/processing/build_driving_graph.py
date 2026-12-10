import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix, save_npz

ROOT = Path(__file__).resolve().parents[2]

NODES_FILE = ROOT / "data/raw/transportation/cairo_driving_nodes.parquet"
EDGES_FILE = ROOT / "data/raw/transportation/cairo_driving_edges.parquet"

OUTPUT_DIR = ROOT / "data/processed/transportation"

GRAPH_FILE = OUTPUT_DIR / "cairo_driving_graph.npz"
NODE_INDEX_FILE = OUTPUT_DIR / "cairo_driving_node_index.npz"
REPORT_FILE = ROOT / "logs/driving_graph_report.json"

BATCH_SIZE = 200_000

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)


def is_blocked(value):
    if pd.isna(value):
        return False

    return str(value).strip().lower() in {"no", "private"}


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    logging.info("Loading driving nodes...")

    nodes = pd.read_parquet(
        NODES_FILE,
        columns=["id"]
    )

    node_ids = np.sort(nodes["id"].dropna().astype(np.int64).unique())

    node_id_to_index = {
        int(node_id): i
        for i, node_id in enumerate(node_ids)
    }

    logging.info("Unique driving nodes: %s", len(node_ids))

    logging.info("Loading driving edges...")

    edges = pd.read_parquet(EDGES_FILE)

    total_edges = len(edges)

    # Exclude roads explicitly inaccessible to cars.
    blocked = (
        edges["access"].apply(is_blocked)
        | edges["motor_vehicle"].apply(is_blocked)
    )

    edges = edges.loc[~blocked].copy()

    # Map OSM node IDs to compact graph indices.
    edges["source"] = edges["u"].map(node_id_to_index)
    edges["target"] = edges["v"].map(node_id_to_index)

    edges = edges.dropna(
        subset=["source", "target", "length"]
    ).copy()

    edges["source"] = edges["source"].astype(np.int64)
    edges["target"] = edges["target"].astype(np.int64)

    edges = edges[
        (edges["length"] > 0)
        & np.isfinite(edges["length"])
    ].copy()

    logging.info("Valid road segments: %s", len(edges))

    # Interpret OSM one-way values.
    oneway = (
        edges["oneway"]
        .fillna("")
        .astype(str)
        .str.strip()
        .str.lower()
    )

    reverse_only = oneway.isin({"-1", "reverse"})
    forward_only = oneway.isin({"yes", "true", "1"})

    # Roundabouts are normally one-way in OSM.
    roundabout = (
        edges["junction"]
        .fillna("")
        .astype(str)
        .str.lower()
        .eq("roundabout")
    )

    forward_only = forward_only | (
        roundabout & ~reverse_only
    )

    bidirectional = ~(forward_only | reverse_only)

    source = edges["source"].to_numpy()
    target = edges["target"].to_numpy()
    weights = edges["length"].to_numpy(dtype=np.float64)

    # Forward direction.
    rows = [source]
    cols = [target]
    data = [weights]

    # Reverse direction only for two-way roads.
    rows.append(target[bidirectional])
    cols.append(source[bidirectional])
    data.append(weights[bidirectional])

    # Reverse-only OSM segments.
    rows.append(source[reverse_only])
    cols.append(target[reverse_only])
    data.append(weights[reverse_only])

    # Correct reverse-only direction.
    rows[-1] = target[reverse_only]
    cols[-1] = source[reverse_only]

    row = np.concatenate(rows)
    col = np.concatenate(cols)
    weight = np.concatenate(data)

    logging.info("Building directed sparse graph...")

    # Sort directed pairs and keep minimum duplicate edge weight.
    order = np.lexsort((col, row))

    row = row[order]
    col = col[order]
    weight = weight[order]

    starts = np.r_[
        0,
        np.flatnonzero(
            (row[1:] != row[:-1]) |
            (col[1:] != col[:-1])
        ) + 1
    ]

    unique_weights = np.minimum.reduceat(weight, starts)

    unique_rows = row[starts]
    unique_cols = col[starts]

    graph = coo_matrix(
        (
            unique_weights,
            (unique_rows, unique_cols)
        ),
        shape=(len(node_ids), len(node_ids))
    ).tocsr()

    logging.info("Saving graph...")

    save_npz(GRAPH_FILE, graph)

    np.savez_compressed(
        NODE_INDEX_FILE,
        osm_node_id=node_ids
    )

    report = {
        "total_nodes": int(len(node_ids)),
        "input_edges": int(total_edges),
        "blocked_edges": int(total_edges - len(edges)),
        "valid_road_segments": int(len(edges)),
        "forward_only_segments": int(forward_only.sum()),
        "reverse_only_segments": int(reverse_only.sum()),
        "bidirectional_segments": int(bidirectional.sum()),
        "directed_connections": int(graph.nnz),
        "graph_shape": list(graph.shape),
        "weight_min_m": float(graph.data.min()),
        "weight_max_m": float(graph.data.max()),
        "weight_mean_m": float(graph.data.mean()),
        "outputs": {
            "graph": str(GRAPH_FILE.relative_to(ROOT)),
            "node_index": str(NODE_INDEX_FILE.relative_to(ROOT))
        }
    }

    with open(REPORT_FILE, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=4)

    print("\n========== DRIVING GRAPH ==========")
    print(json.dumps(report, indent=4))


if __name__ == "__main__":
    main()
