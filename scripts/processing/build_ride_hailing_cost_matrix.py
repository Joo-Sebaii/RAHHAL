import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data/processed/transportation"
CONFIG_FILE = ROOT / "config/transportation/ride_hailing_config.json"

DISTANCE_FILE = DATA_DIR / "cairo_driving_distance_matrix.parquet"
TIME_FILE = DATA_DIR / "cairo_driving_time_matrix.parquet"

OUTPUT_FILE = DATA_DIR / "cairo_ride_hailing_cost_matrix.parquet"
REPORT_FILE = ROOT / "logs/ride_hailing_cost_report.json"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)


def main():
    logging.info("Loading pricing configuration...")

    with open(CONFIG_FILE, "r", encoding="utf-8-sig") as file:
        config = json.load(file)

    base_fare = float(config["base_fare"])
    cost_per_km = float(config["cost_per_km"])
    cost_per_minute = float(config["cost_per_minute"])
    minimum_fare = float(config["minimum_fare"])
    multiplier = float(config["surge_multiplier"])

    if min(base_fare, cost_per_km, cost_per_minute, minimum_fare) < 0:
        raise ValueError("Pricing parameters cannot be negative.")

    if multiplier <= 0:
        raise ValueError("Surge multiplier must be positive.")

    logging.info("Loading driving distance matrix...")

    distance = pd.read_parquet(DISTANCE_FILE)

    logging.info("Loading driving time matrix...")

    time = pd.read_parquet(TIME_FILE)

    keys = [
        "origin_place_id",
        "destination_place_id"
    ]

    distance_required = keys + [
        "driving_network_distance_m"
    ]

    time_required = keys + [
        "driving_network_time_s"
    ]

    distance = distance[distance_required]
    time = time[time_required]

    logging.info("Joining distance and time matrices...")

    df = distance.merge(
        time,
        on=keys,
        how="inner",
        validate="one_to_one"
    )

    if df.empty:
        raise ValueError("No matching driving distance/time pairs.")

    if not np.isfinite(
        df["driving_network_distance_m"]
    ).all():
        raise ValueError("Invalid driving distances detected.")

    if not np.isfinite(
        df["driving_network_time_s"]
    ).all():
        raise ValueError("Invalid driving times detected.")

    if (
        (df["driving_network_distance_m"] < 0).any()
        or (df["driving_network_time_s"] < 0).any()
    ):
        raise ValueError("Negative distance or time detected.")

    # Convert units.
    df["driving_distance_km"] = (
        df["driving_network_distance_m"] / 1000
    )

    df["driving_time_min"] = (
        df["driving_network_time_s"] / 60
    )

    # Calculate estimated fare.
    raw_fare = (
        base_fare
        + df["driving_distance_km"] * cost_per_km
        + df["driving_time_min"] * cost_per_minute
    )

    df["estimated_fare_egp"] = (
        raw_fare * multiplier
    ).clip(lower=minimum_fare)

    # Same-place journeys should have zero cost.
    same_place = (
        df["origin_place_id"]
        == df["destination_place_id"]
    )

    df.loc[same_place, "estimated_fare_egp"] = 0.0

    df["currency"] = config["currency"]
    df["pricing_model"] = config["pricing_model"]
    df["pricing_status"] = config["pricing_status"]
    df["fare_status"] = "ESTIMATED"
    df["routing_status"] = "REACHABLE"

    df["includes_live_traffic"] = False
    df["includes_pickup_dropoff_connectors"] = False

    df["estimated_fare_egp"] = (
        df["estimated_fare_egp"].round(2)
    )

    output_columns = [
        "origin_place_id",
        "destination_place_id",
        "driving_distance_km",
        "driving_time_min",
        "estimated_fare_egp",
        "currency",
        "pricing_model",
        "pricing_status",
        "fare_status",
        "routing_status",
        "includes_live_traffic",
        "includes_pickup_dropoff_connectors"
    ]

    result = df[output_columns].copy()

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    result.to_parquet(
        OUTPUT_FILE,
        index=False,
        compression="snappy"
    )

    report = {
        "total_pairs": int(len(result)),
        "unique_origins": int(result["origin_place_id"].nunique()),
        "unique_destinations": int(result["destination_place_id"].nunique()),
        "same_place_pairs": int(same_place.sum()),
        "currency": config["currency"],
        "pricing_status": config["pricing_status"],
        "pricing_parameters": config,
        "fare_statistics_egp": {
            "min": float(result["estimated_fare_egp"].min()),
            "median": float(result["estimated_fare_egp"].median()),
            "mean": float(result["estimated_fare_egp"].mean()),
            "max": float(result["estimated_fare_egp"].max())
        },
        "outputs": {
            "matrix": str(OUTPUT_FILE.relative_to(ROOT))
        }
    }

    REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)

    with open(REPORT_FILE, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    print("\n========== RIDE-HAILING COST MATRIX ==========")
    print(json.dumps(report, indent=4))


if __name__ == "__main__":
    main()