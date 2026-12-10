import json
import logging
from pathlib import Path

import osmnx as ox
import pandas as pd
from pyrosm import OSM

ROOT = Path(__file__).resolve().parents[2]

PBF_FILE = ROOT / "data/raw/transportation/egypt-latest.osm.pbf"
PLACES_FILE = ROOT / "data/processed/places/cairo_places_enriched_v2.parquet"

OUTPUT_DIR = ROOT / "data/raw/transportation"
LOG_DIR = ROOT / "logs"

NODES_FILE = OUTPUT_DIR / "cairo_driving_nodes.parquet"
EDGES_FILE = OUTPUT_DIR / "cairo_driving_edges.parquet"
REPORT_FILE = LOG_DIR / "driving_network_report.json"

BUFFER = 0.03

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    logging.info("Loading places...")
    places = pd.read_parquet(PLACES_FILE)

    west = places["longitude"].min() - BUFFER
    east = places["longitude"].max() + BUFFER
    south = places["latitude"].min() - BUFFER
    north = places["latitude"].max() + BUFFER

    bbox = (west, south, east, north)

    logging.info("Driving network bounding box: %s", bbox)
    logging.info("Loading Egypt OSM PBF...")

    osm = OSM(str(PBF_FILE), bounding_box=bbox)

    logging.info("Extracting driving network...")
    nodes, edges = osm.get_network(
        network_type="driving",
        nodes=True
    )

    logging.info("Saving driving nodes...")
    nodes.to_parquet(NODES_FILE, index=False)

    logging.info("Saving driving edges...")
    edges.to_parquet(EDGES_FILE, index=False)

    report = {
        "network_type": "driving",
        "source": "Geofabrik Egypt OSM PBF",
        "total_places": len(places),
        "nodes": len(nodes),
        "edges": len(edges),
        "bounding_box": {
            "west": west,
            "south": south,
            "east": east,
            "north": north
        },
        "node_columns": list(nodes.columns),
        "edge_columns": list(edges.columns),
        "outputs": {
            "nodes": str(NODES_FILE.relative_to(ROOT)),
            "edges": str(EDGES_FILE.relative_to(ROOT))
        }
    }

    with open(REPORT_FILE, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=4)

    print("\n========== DRIVING NETWORK ==========")
    print(json.dumps(report, indent=4))


if __name__ == "__main__":
    main()
