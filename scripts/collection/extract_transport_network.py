import json
import logging
from pathlib import Path

import networkx as nx
import pandas as pd
from pyrosm import OSM


ROOT = Path(__file__).resolve().parents[2]

PBF_PATH = ROOT / "data/raw/transportation/egypt-latest.osm.pbf"
PLACES_PATH = ROOT / "data/processed/places/cairo_places_enriched_v2.parquet"

OUTPUT_DIR = ROOT / "data/raw/transportation"
LOG_DIR = ROOT / "logs"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)

BUFFER_DEGREES = 0.03

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)


def make_graphml_compatible(graph):
    """Convert complex attributes into GraphML-compatible values."""

    def convert(value):
        if value is None:
            return None

        if hasattr(value, "wkt"):
            return value.wkt

        if isinstance(value, (str, int, float, bool)):
            return value

        if hasattr(value, "item"):
            try:
                return value.item()
            except (ValueError, TypeError):
                pass

        if isinstance(value, (list, tuple, set, dict)):
            return json.dumps(value, ensure_ascii=False, default=str)

        return str(value)

    for _, attrs in graph.nodes(data=True):
        for key, value in list(attrs.items()):
            converted = convert(value)
            if converted is None:
                attrs.pop(key)
            else:
                attrs[key] = converted

    for _, _, _, attrs in graph.edges(keys=True, data=True):
        for key, value in list(attrs.items()):
            converted = convert(value)
            if converted is None:
                attrs.pop(key)
            else:
                attrs[key] = converted

    for key, value in list(graph.graph.items()):
        converted = convert(value)
        if converted is None:
            graph.graph.pop(key)
        else:
            graph.graph[key] = converted

    return graph


def main():
    if not PBF_PATH.exists():
        raise FileNotFoundError(f"PBF file not found: {PBF_PATH}")

    if not PLACES_PATH.exists():
        raise FileNotFoundError(f"Places file not found: {PLACES_PATH}")

    logging.info("Loading Cairo places...")
    places = pd.read_parquet(PLACES_PATH)

    west = float(places["longitude"].min()) - BUFFER_DEGREES
    east = float(places["longitude"].max()) + BUFFER_DEGREES
    south = float(places["latitude"].min()) - BUFFER_DEGREES
    north = float(places["latitude"].max()) + BUFFER_DEGREES

    bbox = (west, south, east, north)

    logging.info("Extraction bounding box: %s", bbox)
    logging.info("Opening Egypt PBF file...")

    osm = OSM(str(PBF_PATH), bounding_box=bbox)

    report = {
        "source": str(PBF_PATH),
        "places_source": str(PLACES_PATH),
        "bounding_box": {
            "west": west,
            "south": south,
            "east": east,
            "north": north,
        },
        "buffer_degrees": BUFFER_DEGREES,
        "networks": {},
    }

    for network_type in ["walking", "driving"]:
        logging.info("Extracting %s network...", network_type)

        try:
            nodes, edges = osm.get_network(
                network_type=network_type,
                nodes=True,
            )

            if nodes is None or edges is None or edges.empty:
                raise RuntimeError(f"No edges returned for {network_type}")

            logging.info(
                "%s raw network: %s nodes, %s edges",
                network_type,
                len(nodes),
                len(edges),
            )

            # Save original extracted geographic data.
            nodes_path = OUTPUT_DIR / f"cairo_{network_type}_nodes.parquet"
            edges_path = OUTPUT_DIR / f"cairo_{network_type}_edges.parquet"

            nodes.to_parquet(nodes_path, index=False)
            edges.to_parquet(edges_path, index=False)

            logging.info("Building routable graph...")

            graph = osm.to_graph(
                nodes,
                edges,
                graph_type="networkx",
                retain_all=True,
                simplify=True,
            )

            if graph is None or graph.number_of_edges() == 0:
                raise RuntimeError(f"Empty graph for {network_type}")

            graph.graph["network_type"] = network_type
            graph.graph["source"] = "OpenStreetMap Geofabrik Egypt Extract"
            graph.graph["buffer_degrees"] = BUFFER_DEGREES

            graphml_path = OUTPUT_DIR / f"cairo_{network_type}.graphml"

            graph = make_graphml_compatible(graph)
            nx.write_graphml(graph, graphml_path)

            report["networks"][network_type] = {
                "status": "SUCCESS",
                "nodes": graph.number_of_nodes(),
                "edges": graph.number_of_edges(),
                "raw_nodes": len(nodes),
                "raw_edges": len(edges),
                "nodes_file": str(nodes_path.relative_to(ROOT)),
                "edges_file": str(edges_path.relative_to(ROOT)),
                "graphml_file": str(graphml_path.relative_to(ROOT)),
            }

            logging.info(
                "%s graph saved: %s nodes, %s edges",
                network_type,
                graph.number_of_nodes(),
                graph.number_of_edges(),
            )

            del graph, nodes, edges

        except Exception as error:
            logging.exception("Failed to extract %s network", network_type)

            report["networks"][network_type] = {
                "status": "FAILED",
                "error": str(error),
            }

    report_path = LOG_DIR / "transport_network_report.json"

    with open(report_path, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4, ensure_ascii=False)

    logging.info("Report saved to: %s", report_path)

    print("\n========== TRANSPORT NETWORK REPORT ==========")

    for network, result in report["networks"].items():
        print(f"\n{network.upper()}: {result['status']}")

        if result["status"] == "SUCCESS":
            print(f"Nodes: {result['nodes']:,}")
            print(f"Edges: {result['edges']:,}")
        else:
            print(f"Error: {result['error']}")

    print("\nReport:", report_path)


if __name__ == "__main__":
    main()
