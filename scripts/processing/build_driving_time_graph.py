import json
import logging
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix, save_npz

ROOT = Path(__file__).resolve().parents[2]

EDGES_FILE = ROOT / "data/raw/transportation/cairo_driving_edges.parquet"
NODE_INDEX_FILE = ROOT / "data/processed/transportation/cairo_driving_node_index.npz"

OUTPUT_DIR = ROOT / "data/processed/transportation"

GRAPH_FILE = OUTPUT_DIR / "cairo_driving_time_graph.npz"
REPORT_FILE = ROOT / "logs/driving_time_graph_report.json"

# Initial urban travel-speed assumptions (km/h).
DEFAULT_SPEEDS = {
    "motorway": 60,
    "motorway_link": 40,
    "trunk": 45,
    "trunk_link": 35,
    "primary": 40,
    "primary_link": 35,
    "secondary": 35,
    "secondary_link": 30,
    "tertiary": 30,
    "tertiary_link": 25,
    "residential": 25,
    "unclassified": 25,
    "living_street": 15,
    "road": 20,
}

MIN_VALID_MAXSPEED = 10
MAX_VALID_MAXSPEED = 130

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)


def is_blocked(value):
    if pd.isna(value):
        return False

    return str(value).strip().lower() in {"no", "private"}


def parse_maxspeed(value):
    """Parse an OSM speed value and return km/h."""

    if pd.isna(value):
        return None

    text = str(value).strip().lower()

    match = re.search(r"\d+(?:\.\d+)?", text)

    if not match:
        return None

    speed = float(match.group())

    if "mph" in text:
        speed *= 1.60934

    if not MIN_VALID_MAXSPEED <= speed <= MAX_VALID_MAXSPEED:
        return None

    return speed


def get_default_speed(highway):
    if pd.isna(highway):
        return None

    highway = str(highway).strip().lower()

    return DEFAULT_SPEEDS.get(highway)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    logging.info("Loading existing node index...")

    node_data = np.load(NODE_INDEX_FILE)
    node_ids = node_data["osm_node_id"]

    node_id_to_index = {
        int(node_id): i
        for i, node_id in enumerate(node_ids)
    }

    logging.info("Existing graph nodes: %s", len(node_ids))

    logging.info("Loading existing driving edges...")

    edges = pd.read_parquet(EDGES_FILE)

    total_edges = len(edges)

    # Keep the same accessibility filtering as the original graph.
    blocked = (
        edges["access"].apply(is_blocked)
        | edges["motor_vehicle"].apply(is_blocked)
    )

    edges = edges.loc[~blocked].copy()

    edges["source"] = edges["u"].map(node_id_to_index)
    edges["target"] = edges["v"].map(node_id_to_index)

    edges = edges.dropna(
        subset=["source", "target", "length", "highway"]
    ).copy()

    edges["source"] = edges["source"].astype(np.int64)
    edges["target"] = edges["target"].astype(np.int64)

    edges = edges[
        (edges["length"] > 0)
        & np.isfinite(edges["length"])
    ].copy()

    # Assign estimated urban speeds.
    default_speeds = edges["highway"].apply(get_default_speed)

    parsed_maxspeeds = edges["maxspeed"].apply(parse_maxspeed)

    edges["default_speed_kmh"] = default_speeds
    edges["parsed_maxspeed_kmh"] = parsed_maxspeeds

    # Roads without a supported highway class are excluded.
    edges = edges.dropna(subset=["default_speed_kmh"]).copy()

    # Use maxspeed as an upper bound, not actual traffic speed.
    edges["estimated_speed_kmh"] = np.minimum(
        edges["default_speed_kmh"],
        edges["parsed_maxspeed_kmh"].fillna(
            edges["default_speed_kmh"]
        )
    )

    # Convert road length and estimated speed into seconds.
    edges["travel_time_s"] = (
        edges["length"] / (edges["estimated_speed_kmh"] / 3.6)
    )

    logging.info("Valid road segments: %s", len(edges))

    # Preserve exactly the same one-way interpretation.
    oneway = (
        edges["oneway"]
        .fillna("")
        .astype(str)
        .str.strip()
        .str.lower()
    )

    reverse_only = oneway.isin({"-1", "reverse"})
    forward_only = oneway.isin({"yes", "true", "1"})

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

    weights = edges["travel_time_s"].to_numpy(
        dtype=np.float64
    )

    # Forward direction.
    rows = [source]
    cols = [target]
    data = [weights]

    # Reverse direction for two-way roads.
    rows.append(target[bidirectional])
    cols.append(source[bidirectional])
    data.append(weights[bidirectional])

    # Reverse-only roads.
    rows.append(target[reverse_only])
    cols.append(source[reverse_only])
    data.append(weights[reverse_only])

    row = np.concatenate(rows)
    col = np.concatenate(cols)
    weight = np.concatenate(data)

    logging.info("Building sparse time graph...")

    # Keep minimum travel time for duplicate directed edges.
    order = np.lexsort((col, row))

    row = row[order]
    col = col[order]
    weight = weight[order]

    starts = np.r_[
        0,
        np.flatnonzero(
            (row[1:] != row[:-1])
            | (col[1:] != col[:-1])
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

    logging.info("Saving driving time graph...")

    save_npz(GRAPH_FILE, graph)

    speed_distribution = {
        str(k): int(v)
        for k, v in edges["estimated_speed_kmh"]
        .value_counts()
        .sort_index()
        .items()
    }

    report = {
        "total_nodes": int(len(node_ids)),
        "input_edges": int(total_edges),
        "valid_road_segments": int(len(edges)),
        "forward_only_segments": int(forward_only.sum()),
        "reverse_only_segments": int(reverse_only.sum()),
        "bidirectional_segments": int(bidirectional.sum()),
        "directed_connections": int(graph.nnz),
        "graph_shape": list(graph.shape),
        "speed_source": (
            "category_based_estimate_capped_by_valid_osm_maxspeed"
        ),
        "valid_maxspeed_range_kmh": [
            MIN_VALID_MAXSPEED,
            MAX_VALID_MAXSPEED
        ],
        "estimated_speed_distribution_kmh": speed_distribution,
        "travel_time_min_s": float(graph.data.min()),
        "travel_time_max_s": float(graph.data.max()),
        "travel_time_mean_s": float(graph.data.mean()),
        "outputs": {
            "graph": str(GRAPH_FILE.relative_to(ROOT))
        }
    }

    REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)

    with open(REPORT_FILE, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=4)

    print("\n========== DRIVING TIME GRAPH ==========")
    print(json.dumps(report, indent=4))


if __name__ == "__main__":
    main()
