import json
from pathlib import Path

import numpy as np
from scipy.sparse import load_npz
from scipy.sparse.csgraph import connected_components

ROOT = Path(__file__).resolve().parents[2]

GRAPH_FILE = ROOT / "data/processed/transportation/cairo_walking_graph.npz"
REPORT_FILE = ROOT / "logs/walking_graph_validation.json"

print("Loading walking graph...")
graph = load_npz(GRAPH_FILE)

print("Graph shape:", graph.shape)
print("Connections:", graph.nnz)

print("\nChecking edge weights...")

weights = graph.data

weight_report = {
    "total_weights": len(weights),
    "non_finite": int((~np.isfinite(weights)).sum()),
    "zero_or_negative": int((weights <= 0).sum()),
    "minimum_m": float(weights.min()),
    "maximum_m": float(weights.max()),
    "mean_m": float(weights.mean()),
}

print(json.dumps(weight_report, indent=4))

print("\nChecking graph symmetry...")

asymmetry = (graph != graph.T).nnz

print("Asymmetric entries:", asymmetry)

print("\nCalculating connected components...")

component_count, labels = connected_components(
    graph,
    directed=False,
    return_labels=True,
)

sizes = np.bincount(labels)

largest = int(sizes.max())
isolated = int((sizes == 1).sum())

report = {
    "nodes": int(graph.shape[0]),
    "directed_connections": int(graph.nnz),
    "connected_components": int(component_count),
    "largest_component_nodes": largest,
    "largest_component_percentage": round(
        largest / graph.shape[0] * 100, 4
    ),
    "isolated_nodes": isolated,
    "components_over_100_nodes": int((sizes > 100).sum()),
    "components_over_1000_nodes": int((sizes > 1000).sum()),
    "asymmetric_entries": int(asymmetry),
    "weight_validation": weight_report,
}

REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)

with open(REPORT_FILE, "w", encoding="utf-8") as f:
    json.dump(report, f, indent=4)

print("\n========== GRAPH VALIDATION ==========")
print(json.dumps(report, indent=4))

print("\nSaved:", REPORT_FILE)
