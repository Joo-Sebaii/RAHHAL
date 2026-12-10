import logging
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from scipy.sparse import coo_matrix, save_npz

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data/raw/transportation"
OUTPUT_DIR = ROOT / "data/processed/transportation"

NODES_FILE = DATA_DIR / "cairo_walking_nodes.parquet"
EDGES_FILE = DATA_DIR / "cairo_walking_edges.parquet"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)


def read_parquet_columns(path, columns):
    parquet = pq.ParquetFile(path)
    frames = []

    for i in range(parquet.metadata.num_row_groups):
        logging.info(
            "Reading %s: row group %s/%s",
            path.name,
            i + 1,
            parquet.metadata.num_row_groups,
        )

        frames.append(
            parquet.read_row_group(i, columns=columns).to_pandas()
        )

    return pd.concat(frames, ignore_index=True)


def main():
    logging.info("Loading node coordinates...")

    nodes = read_parquet_columns(
        NODES_FILE,
        ["id", "lon", "lat"],
    )

    nodes = nodes.dropna(subset=["id", "lon", "lat"])
    nodes = nodes.drop_duplicates(subset=["id"])

    node_ids = nodes["id"].to_numpy(dtype=np.int64)
    longitude = nodes["lon"].to_numpy(dtype=np.float64)
    latitude = nodes["lat"].to_numpy(dtype=np.float64)

    logging.info("Loaded %s unique nodes", f"{len(node_ids):,}")

    # Sort IDs so edge endpoints can be mapped efficiently.
    order = np.argsort(node_ids)

    sorted_ids = node_ids[order]
    longitude = longitude[order]
    latitude = latitude[order]

    del nodes, node_ids, order

    logging.info("Loading walking edges...")

    edges = read_parquet_columns(
        EDGES_FILE,
        ["u", "v", "length", "foot", "access"],
    )

    edges = edges.dropna(subset=["u", "v", "length"])

    # Remove invalid lengths.
    edges = edges[edges["length"] > 0]

    # Exclude explicitly prohibited pedestrian access.
    foot = edges["foot"].fillna("").str.lower().str.strip()
    access = edges["access"].fillna("").str.lower().str.strip()

    allowed = (
        (foot != "no")
        & (~access.isin(["no", "private"]))
    )

    edges = edges.loc[allowed].copy()

    logging.info("Edges after access filtering: %s", f"{len(edges):,}")

    u_ids = edges["u"].to_numpy(dtype=np.int64)
    v_ids = edges["v"].to_numpy(dtype=np.int64)
    lengths = edges["length"].to_numpy(dtype=np.float64)

    del edges

    logging.info("Mapping OSM IDs to compact graph indices...")

    u = np.searchsorted(sorted_ids, u_ids)
    v = np.searchsorted(sorted_ids, v_ids)

    valid_u = u < len(sorted_ids)
    valid_v = v < len(sorted_ids)

    valid = valid_u & valid_v

    valid[valid] = (
        (sorted_ids[u[valid]] == u_ids[valid])
        & (sorted_ids[v[valid]] == v_ids[valid])
    )

    u = u[valid]
    v = v[valid]
    lengths = lengths[valid]

    del u_ids, v_ids, valid, valid_u, valid_v

    logging.info("Valid connected edge records: %s", f"{len(u):,}")

    if len(u) == 0:
        raise RuntimeError("No valid edges found; cannot build graph.")

    # ------------------------------------------------------------------
    # Build bidirectional graph, keeping the MINIMUM weight for parallel
    # edges (instead of summing them, which would inflate distances).
    # ------------------------------------------------------------------
    logging.info("Creating bidirectional edge arrays...")

    row = np.concatenate([u, v])
    col = np.concatenate([v, u])
    weights = np.concatenate([lengths, lengths])

    del u, v, lengths

    logging.info("Sorting edges to handle parallel connections...")

    order = np.lexsort((col, row))

    row = row[order]
    col = col[order]
    weights = weights[order]

    del order

    logging.info("Keeping minimum weight per node pair...")

    group_start = np.empty(len(row), dtype=bool)
    group_start[0] = True
    group_start[1:] = (
        (row[1:] != row[:-1])
        | (col[1:] != col[:-1])
    )

    starts = np.flatnonzero(group_start)

    unique_weights = np.minimum.reduceat(weights, starts)
    unique_row = row[starts]
    unique_col = col[starts]

    del row, col, weights, group_start, starts

    logging.info("Building corrected CSR graph...")

    graph = coo_matrix(
        (
            unique_weights,
            (unique_row, unique_col),
        ),
        shape=(len(sorted_ids), len(sorted_ids)),
        dtype=np.float64,
    ).tocsr()

    del unique_row, unique_col, unique_weights

    logging.info(
        "Graph created: %s nodes, %s unique directed connections",
        f"{graph.shape[0]:,}",
        f"{graph.nnz:,}",
    )

    graph_path = OUTPUT_DIR / "cairo_walking_graph.npz"
    nodes_path = OUTPUT_DIR / "cairo_walking_node_index.npz"

    logging.info("Saving sparse graph...")
    save_npz(graph_path, graph, compressed=True)

    logging.info("Saving node index...")
    np.savez_compressed(
        nodes_path,
        osm_node_id=sorted_ids,
        longitude=longitude,
        latitude=latitude,
    )

    print("\n========== WALKING GRAPH ==========")
    print(f"Nodes: {graph.shape[0]:,}")
    print(f"Unique directed connections: {graph.nnz:,}")
    print(f"Graph file: {graph_path}")
    print(f"Node index: {nodes_path}")

    logging.info("Completed successfully.")


if __name__ == "__main__":
    main()
