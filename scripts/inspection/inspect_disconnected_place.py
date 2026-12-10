import numpy as np
import pandas as pd

from pathlib import Path
from scipy.spatial import cKDTree
from scipy.sparse import load_npz

ROOT = Path(__file__).resolve().parents[2]

PLACES_FILE = ROOT / "data/processed/places/cairo_places_enriched_v2.parquet"
MAPPING_FILE = ROOT / "data/processed/transportation/cairo_places_walking_node_mapping.parquet"
NODES_FILE = ROOT / "data/processed/transportation/cairo_walking_node_index.npz"
GRAPH_FILE = ROOT / "data/processed/transportation/cairo_walking_graph.npz"

TARGET_NAME = "Ø§Ù„Ø¨Ø±Ø¬ Ø§Ù„Ø±ÙˆÙ…Ø§Ù†ÙŠ"

print("Loading place data...")
places = pd.read_parquet(PLACES_FILE)
place = places[places["name"] == TARGET_NAME].iloc[0]

print("\nPlace information:")
print(place.to_string())

print("\nLoading place mapping...")
mapping = pd.read_parquet(MAPPING_FILE)
mapped = mapping[mapping["name"] == TARGET_NAME].iloc[0]

print("\nCurrent mapping:")
print(mapped.to_string())

print("\nLoading walking nodes...")
with np.load(NODES_FILE) as data:
    node_ids = data["osm_node_id"].copy()
    node_lon = data["longitude"].copy()
    node_lat = data["latitude"].copy()

graph = load_npz(GRAPH_FILE)

# Find nearby nodes using geographic coordinates.
lat0 = float(place["latitude"])
lon0 = float(place["longitude"])

lat_scale = 111_320
lon_scale = 111_320 * np.cos(np.radians(lat0))

xy = np.column_stack([
    (node_lon - lon0) * lon_scale,
    (node_lat - lat0) * lat_scale
])

tree = cKDTree(xy)

distances, indices = tree.query(
    [0, 0],
    k=30
)

component_labels = None

from scipy.sparse.csgraph import connected_components

_, component_labels = connected_components(
    graph,
    directed=False,
    return_labels=True
)

rows = []

for distance, idx in zip(distances, indices):
    rows.append({
        "node_id": int(node_ids[idx]),
        "latitude": float(node_lat[idx]),
        "longitude": float(node_lon[idx]),
        "distance_from_place_m": float(distance),
        "component_id": int(component_labels[idx]),
        "graph_degree": int(graph.indptr[idx + 1] - graph.indptr[idx]),
    })

nearby = pd.DataFrame(rows)

print("\n========== 30 NEAREST WALKING NODES ==========")
print(nearby.to_string(index=False))

output = ROOT / "data/processed/transportation/roman_tower_nearby_nodes.csv"
nearby.to_csv(output, index=False)

print("\nSaved:", output)
