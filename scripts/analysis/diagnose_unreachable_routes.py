import pandas as pd
import numpy as np

from pathlib import Path
from scipy.sparse import load_npz
from scipy.sparse.csgraph import connected_components

ROOT = Path(__file__).resolve().parents[2]

GRAPH_FILE = ROOT / "data/processed/transportation/cairo_walking_graph.npz"
NODE_INDEX_FILE = ROOT / "data/processed/transportation/cairo_walking_node_index.npz"
MAPPING_FILE = ROOT / "data/processed/transportation/cairo_places_walking_node_mapping.parquet"
ROUTES_FILE = ROOT / "data/processed/transportation/walking_route_test.csv"

print("Loading graph...")
graph = load_npz(GRAPH_FILE)

print("Loading node index...")
with np.load(NODE_INDEX_FILE) as data:
    node_ids = data["osm_node_id"].copy()

node_id_to_index = {
    int(node_id): i
    for i, node_id in enumerate(node_ids)
}

print("Calculating connected components...")
n_components, labels = connected_components(
    graph,
    directed=False,
    return_labels=True
)

print("Loading mappings and route results...")
places = pd.read_parquet(MAPPING_FILE)
routes = pd.read_csv(ROUTES_FILE)

places["graph_index"] = places["nearest_node_id"].map(
    lambda x: node_id_to_index.get(int(x))
)

places["component_id"] = places["graph_index"].map(
    lambda x: labels[int(x)] if pd.notna(x) else -1
)

lookup = places.set_index("place_id")

unreachable = routes[~routes["reachable"]].copy()

diagnosis = []

for _, route in unreachable.iterrows():
    origin = lookup.loc[route["origin_place_id"]]
    destination = lookup.loc[route["destination_place_id"]]

    diagnosis.append({
        "origin": origin["name"],
        "destination": destination["name"],
        "origin_component": int(origin["component_id"]),
        "destination_component": int(destination["component_id"]),
        "same_component": (
            origin["component_id"] == destination["component_id"]
        ),
        "origin_snap_distance_m": float(origin["snap_distance_m"]),
        "destination_snap_distance_m": float(destination["snap_distance_m"]),
        "straight_distance_km": route["straight_distance_m"] / 1000,
    })

result = pd.DataFrame(diagnosis)

print("\n========== UNREACHABLE ROUTE DIAGNOSIS ==========")
print(result.to_string(index=False))

print("\nDifferent component pairs:", int((~result["same_component"]).sum()))
print("Same component pairs:", int(result["same_component"].sum()))

output = ROOT / "data/processed/transportation/unreachable_route_diagnosis.csv"
result.to_csv(output, index=False)

print("\nSaved:", output)
