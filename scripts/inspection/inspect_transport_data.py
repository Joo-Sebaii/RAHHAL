from pathlib import Path

import pyarrow.parquet as pq
import pandas as pd
from shapely import from_wkb

BASE = Path("data/raw/transportation")

FILES = {
    "nodes": BASE / "cairo_walking_nodes.parquet",
    "edges": BASE / "cairo_walking_edges.parquet",
}


def inspect_nodes():
    print("\n========== NODES ==========")

    pf = pq.ParquetFile(FILES["nodes"])

    print("Total rows:", f"{pf.metadata.num_rows:,}")

    table = pf.read_row_group(
        0,
        columns=["id", "lon", "lat"]
    )

    df = table.to_pandas()

    print("\nCoordinate ranges:")
    print(df[["lon", "lat"]].describe().round(5))

    print("\nMissing coordinates:")
    print(df[["lon", "lat"]].isna().sum())


def inspect_edges():
    print("\n========== EDGES ==========")

    pf = pq.ParquetFile(FILES["edges"])

    print("Total rows:", f"{pf.metadata.num_rows:,}")

    columns = [
        "u", "v", "length",
        "highway", "oneway",
        "foot", "access", "surface",
        "geometry"
    ]

    table = pf.read_row_group(0, columns=columns)

    df = table.to_pandas()

    print("\nMissing values:")
    print(
        df.drop(columns=["geometry"])
        .isna()
        .sum()
    )

    print("\nRoad categories:")
    print(df["highway"].value_counts().head(15))

    print("\nOne-way distribution:")
    print(df["oneway"].value_counts(dropna=False))

    print("\nLength statistics (metres):")
    print(df["length"].describe().round(2))

    print("\nGeometry sample:")

    for value in df["geometry"].dropna().head(3):
        geom = from_wkb(value)
        print(
            "Type:", geom.geom_type,
            "| Bounds:", tuple(round(x, 5) for x in geom.bounds)
        )


if __name__ == "__main__":
    inspect_nodes()
    inspect_edges()