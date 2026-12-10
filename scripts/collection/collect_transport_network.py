import json
from pathlib import Path

import osmnx as ox
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]

PLACES_FILE = ROOT / "data/processed/places/cairo_places_enriched_v2.parquet"
OUTPUT_DIR = ROOT / "data/raw/transportation"
REPORT_DIR = ROOT / "logs"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)


def main():
    print("=" * 65)
    print("RAHHAL - TRANSPORT NETWORK COLLECTION")
    print("=" * 65)

    # 1. Load places
    places = pd.read_parquet(PLACES_FILE)

    print(f"\nPlaces loaded: {len(places):,}")

    # 2. Validate coordinates
    places = places.dropna(subset=["latitude", "longitude"]).copy()

    if places.empty:
        raise ValueError("No valid place coordinates found.")

    # 3. Define network boundaries
    # Approximately 1 km buffer around the places' bounding box.
    buffer = 0.01

    north = places["latitude"].max() + buffer
    south = places["latitude"].min() - buffer
    east = places["longitude"].max() + buffer
    west = places["longitude"].min() - buffer

    bbox = (west, south, east, north)

    print("\nNetwork boundaries:")
    print(f"North: {north:.5f}")
    print(f"South: {south:.5f}")
    print(f"East:  {east:.5f}")
    print(f"West:  {west:.5f}")

    # 4. Configure OSMnx
    ox.settings.use_cache = True
    ox.settings.log_console = True
    ox.settings.requests_timeout = 300

    results = {}

    # 5. Download walking and driving networks
    for mode in ["walk"]:

        print("\n" + "-" * 65)
        print(f"Downloading {mode.upper()} network...")
        print("-" * 65)

        try:
            graph = ox.graph_from_bbox(
                bbox=bbox,
                network_type=mode,
                simplify=True,
                retain_all=False
            )

            output_file = OUTPUT_DIR / f"cairo_{mode}_network.graphml"

            ox.save_graphml(graph, filepath=output_file)

            edge_count = graph.number_of_edges()
            node_count = graph.number_of_nodes()

            results[mode] = {
                "status": "SUCCESS",
                "nodes": node_count,
                "edges": edge_count,
                "file": str(output_file.relative_to(ROOT))
            }

            print(f"\n{mode.upper()} network collected successfully.")
            print(f"Nodes: {node_count:,}")
            print(f"Edges: {edge_count:,}")
            print(f"Saved: {output_file}")

        except Exception as error:

            results[mode] = {
                "status": "FAILED",
                "error": str(error)
            }

            print(f"\nERROR collecting {mode} network:")
            print(error)

    # 6. Save report
    report = {
        "project": "RAHHAL",
        "source": "OpenStreetMap",
        "source_license": "ODbL",
        "places_used": len(places),
        "bounding_box": {
            "west": west,
            "south": south,
            "east": east,
            "north": north
        },
        "networks": results
    }

    report_file = REPORT_DIR / "transport_network_report.json"

    with open(report_file, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4, ensure_ascii=False)

    print("\n" + "=" * 65)
    print("COLLECTION SUMMARY")
    print("=" * 65)

    for mode, result in results.items():
        print(f"\n{mode.upper()}: {result['status']}")

        if result["status"] == "SUCCESS":
            print(f"Nodes: {result['nodes']:,}")
            print(f"Edges: {result['edges']:,}")

    print(f"\nReport saved: {report_file}")


if __name__ == "__main__":
    main()
