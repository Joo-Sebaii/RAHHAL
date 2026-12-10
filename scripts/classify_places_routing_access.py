import json
from pathlib import Path

import numpy as np
import pandas as pd

from scipy.sparse import load_npz
from scipy.sparse.csgraph import connected_components

ROOT = Path(__file__).resolve().parents[2]

GRAPH_FILE = ROOT / "data/processed/transportation/cairo_walking_graph.npz"
NODE_FILE = ROOT / "data/processed/transportation/cairo_walking_node_index.npz"
MAPPING_FILE = ROOT / "data/processed/transportation/cairo_places_walking_node_mapping.parquet"

OUTPUT_FILE = ROOT / "data/processed/transportation/cairo_places_routing_access.parquet"
REPORT_FILE = ROOT / "logs/places_routing_access_report.json"

print("Loading graph...")
graph = load_npz(GRAPH_FILE)

print("Calculating connected components...")
n_components, labels = connected_components(
    graph,
    directed=False,
    return_labels=True
)

component_sizes = np.bincount(labels)
main_component = int(np.argmax(component_sizes))

print("Connected components:", n_components)
print("Largest component:", main_component)
print("Largest component nodes:", int(component_sizes[main_component]))

print("\nLoading node index...")
with np.load(NODE_FILE) as data:
    node_ids = data["osm_node_id"].copy()

node_id_to_index = {
    int(node_id): i for i, node_id in enumerate(node_ids)
}

print("Loading place mappings...")
places = pd.read_parquet(MAPPING_FILE)

places["graph_index"] = places["nearest_node_id"].map(
    lambda x: node_id_to_index.get(int(x))
)

places["component_id"] = places["graph_index"].map(
    lambda x: int(labels[int(x)]) if pd.notna(x) else -1
)

places["component_size"] = places["component_id"].map(
    lambda x: int(component_sizes[x]) if x >= 0 else 0
)

places["routing_status"] = np.where(
    places["component_id"] == main_component,
    "CONNECTED_TO_MAIN_NETWORK",
    "DISCONNECTED_COMPONENT"
)

places["routing_eligible"] = (
    places["routing_status"] == "CONNECTED_TO_MAIN_NETWORK"
)

places.to_parquet(OUTPUT_FILE, index=False)

status_counts = places["routing_status"].value_counts().to_dict()

report = {
    "total_places": len(places),
    "main_component_id": main_component,
    "main_component_nodes": int(component_sizes[main_component]),
    "total_components": int(n_components),
    "routing_eligible_places": int(places["routing_eligible"].sum()),
    "disconnected_places": int((~places["routing_eligible"]).sum()),
    "routing_status_distribution": {
        str(k): int(v) for k, v in status_counts.items()
    },
    "disconnected_places_list": places.loc[
        ~places["routing_eligible"],
        ["place_id", "name", "category", "component_id",
         "component_size", "snap_distance_m"]
    ].to_dict(orient="records"),
    "output": str(OUTPUT_FILE.relative_to(ROOT))
}

REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)

with open(REPORT_FILE, "w", encoding="utf-8") as f:
    json.dump(report, f, indent=4, ensure_ascii=False)

print("\n========== PLACE ROUTING ACCESS ==========")
print(json.dumps(report, indent=4, ensure_ascii=False))

print("\nSaved:", OUTPUT_FILE)
