import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import load_npz
from scipy.sparse.csgraph import connected_components

ROOT = Path(__file__).resolve().parents[2]

GRAPH_FILE = ROOT / "data/processed/transportation/cairo_driving_graph.npz"
NODE_FILE = ROOT / "data/processed/transportation/cairo_driving_node_index.npz"
MAPPING_FILE = ROOT / "data/processed/transportation/cairo_places_driving_node_mapping.parquet"

OUTPUT_FILE = ROOT / "data/processed/transportation/cairo_places_driving_routing_access.parquet"
REPORT_FILE = ROOT / "logs/driving_routing_access_report.json"


def main():
    print("Loading directed driving graph...")
    graph = load_npz(GRAPH_FILE)

    print("Loading node index...")
    with np.load(NODE_FILE) as data:
        node_ids = data["osm_node_id"]

    node_id_to_index = {
        int(node_id): i
        for i, node_id in enumerate(node_ids)
    }

    print("Calculating weakly connected components...")

    component_count, labels = connected_components(
        graph,
        directed=True,
        connection="weak",
        return_labels=True
    )

    component_sizes = np.bincount(labels)

    print("Loading place mappings...")
    places = pd.read_parquet(MAPPING_FILE)

    places["graph_index"] = places["nearest_node_id"].map(
        lambda x: node_id_to_index.get(int(x))
    )

    places["component_id"] = places["graph_index"].map(
        lambda x: int(labels[int(x)]) if pd.notna(x) else None
    )

    places["component_size"] = places["component_id"].map(
        lambda x: int(component_sizes[int(x)]) if pd.notna(x) else 0
    )

    places["routing_eligible"] = (
        places["mapping_status"].isin(
            ["CLOSE", "ACCEPTABLE", "REVIEW"]
        )
        & places["graph_index"].notna()
    )

    places["routing_status"] = np.where(
        places["mapping_status"].eq("FAR"),
        "EXCLUDED_FAR_MAPPING",
        np.where(
            places["routing_eligible"],
            "ELIGIBLE_PENDING_ROUTE_CHECK",
            "NOT_ELIGIBLE"
        )
    )

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    places.to_parquet(OUTPUT_FILE, index=False)

    eligible = places[places["routing_eligible"]]

    report = {
        "total_graph_nodes": int(graph.shape[0]),
        "weakly_connected_components": int(component_count),
        "largest_component_size": int(component_sizes.max()),
        "total_places": len(places),
        "eligible_places": len(eligible),
        "excluded_far_places": int(
            (places["routing_status"] == "EXCLUDED_FAR_MAPPING").sum()
        ),
        "eligible_places_in_largest_component": int(
            (eligible["component_size"] == component_sizes.max()).sum()
        ),
        "eligible_places_in_other_components": int(
            (eligible["component_size"] != component_sizes.max()).sum()
        ),
        "outputs": {
            "routing_access": str(OUTPUT_FILE.relative_to(ROOT))
        }
    }

    with open(REPORT_FILE, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=4)

    print("\n========== DRIVING ROUTING ACCESS ==========")
    print(json.dumps(report, indent=4))


if __name__ == "__main__":
    main()
