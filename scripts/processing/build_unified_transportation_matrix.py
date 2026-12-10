import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data/processed/transportation"
LOG_DIR = ROOT / "logs"

INPUTS = {
    "walking": DATA_DIR / "cairo_walking_distance_matrix.parquet",
    "driving": DATA_DIR / "cairo_driving_distance_matrix.parquet",
    "driving_time": DATA_DIR / "cairo_driving_time_matrix.parquet",
    "ride_hailing": DATA_DIR / "cairo_ride_hailing_cost_matrix.parquet",
}

OUTPUT_FILE = DATA_DIR / "cairo_transportation_matrix.parquet"
REPORT_FILE = LOG_DIR / "transportation_matrix_report.json"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)


def load_matrix(path, mode):
    if not path.exists():
        raise FileNotFoundError(f"Missing input file: {path}")

    df = pd.read_parquet(path)

    required = {"origin_place_id", "destination_place_id"}
    if not required.issubset(df.columns):
        raise ValueError(f"{path.name} is missing required ID columns.")

    if df.duplicated(["origin_place_id", "destination_place_id"]).any():
        raise ValueError(f"Duplicate route pairs found in {path.name}")

    logger.info("%s matrix: %s rows, %s columns", mode, len(df), len(df.columns))

    return df


def find_column(df, candidates, keywords):
    for candidate in candidates:
        if candidate in df.columns:
            return candidate

    for column in df.columns:
        name = column.lower()
        if all(keyword in name for keyword in keywords):
            return column

    raise ValueError(
        f"Could not identify required column. "
        f"Available columns: {list(df.columns)}"
    )


def prepare_matrix(df, mode, value_column, output_column):
    result = df[
        ["origin_place_id", "destination_place_id", value_column]
    ].copy()

    result = result.rename(columns={value_column: output_column})

    result[f"{mode}_status"] = np.where(
        result[output_column].notna(),
        "REACHABLE",
        "UNAVAILABLE",
    )

    return result


def main():
    logger.info("Loading transportation matrices...")

    walking = load_matrix(INPUTS["walking"], "Walking")
    driving = load_matrix(INPUTS["driving"], "Driving")
    driving_time = load_matrix(INPUTS["driving_time"], "Driving time")
    ride_hailing = load_matrix(INPUTS["ride_hailing"], "Ride-hailing")

    # Identify source metric columns.
    walking_col = find_column(
        walking,
        ["walking_distance_m"],
        ["walking", "distance"],
    )

    walking_time_col = find_column(
        walking,
        ["walking_time_min"],
        ["walking", "time"],
    )

    driving_col = find_column(
        driving,
        ["driving_network_distance_m"],
        ["driving", "distance"],
    )

    driving_time_col = find_column(
        driving_time,
        ["driving_time_min", "driving_time_seconds"],
        ["driving", "time"],
    )

    fare_col = find_column(
        ride_hailing,
        [
            "estimated_fare_egp",
            "ride_hailing_estimated_fare_egp",
            "fare_estimate_egp",
            "estimated_cost_egp",
        ],
        ["fare"],
    )

    logger.info("Preparing normalized matrices...")

    matrices = [
        prepare_matrix(
            walking,
            "walking",
            walking_col,
            "walking_distance_m",
        ),
        prepare_matrix(
            walking,
            "walking_time",
            walking_time_col,
            "walking_time_min",
        ),
        prepare_matrix(
            driving,
            "driving",
            driving_col,
            "driving_distance_m",
        ),
        prepare_matrix(
            driving_time,
            "driving_time",
            driving_time_col,
            "driving_time_value",
        ),
        prepare_matrix(
            ride_hailing,
            "ride_hailing",
            fare_col,
            "ride_hailing_estimated_fare_egp",
        ),
    ]

    logger.info("Combining matrices using full outer joins...")

    unified = matrices[0]

    for matrix in matrices[1:]:
        unified = unified.merge(
            matrix,
            on=["origin_place_id", "destination_place_id"],
            how="outer",
            validate="one_to_one",
        )

    # Normalize availability statuses.
    for column in [
        "walking_status",
        "walking_time_status",
        "driving_status",
        "driving_time_status",
        "ride_hailing_status",
    ]:
        unified[column] = unified[column].fillna("UNAVAILABLE")

    # Make driving time unit explicit.
    if driving_time_col.endswith("_seconds"):
        unified["driving_time_min"] = (
            unified["driving_time_value"] / 60
        )
    else:
        unified["driving_time_min"] = unified["driving_time_value"]

    unified = unified.drop(columns=["driving_time_value"])

    # Numeric validation.
    numeric_columns = [
        "walking_distance_m",
        "walking_time_min",
        "driving_distance_m",
        "driving_time_min",
        "ride_hailing_estimated_fare_egp",
    ]

    for column in numeric_columns:
        unified[column] = pd.to_numeric(
            unified[column],
            errors="coerce",
        )

        invalid = (
            unified[column].notna()
            & (
                ~np.isfinite(unified[column])
                | (unified[column] < 0)
            )
        )

        if invalid.any():
            raise ValueError(
                f"Invalid values found in {column}: {int(invalid.sum())}"
            )

    # Metadata and assumptions.
    unified["driving_distance_basis"] = "OSM_NETWORK_DISTANCE"
    unified["driving_time_basis"] = "OSM_NETWORK_WITH_ASSUMED_SPEEDS"
    unified["ride_hailing_fare_basis"] = "ILLUSTRATIVE_ESTIMATE"
    unified["includes_live_traffic"] = False
    unified["includes_pickup_dropoff_connectors"] = False

    unified = unified.sort_values(
        ["origin_place_id", "destination_place_id"]
    ).reset_index(drop=True)

    logger.info("Validating unified matrix...")

    if unified.duplicated(
        ["origin_place_id", "destination_place_id"]
    ).any():
        raise ValueError("Duplicate route pairs in unified matrix.")

    if unified[
        ["origin_place_id", "destination_place_id"]
    ].isna().any().any():
        raise ValueError("Missing origin or destination IDs.")

    # Save output.
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    unified.to_parquet(OUTPUT_FILE, index=False)

    report = {
        "total_route_pairs": int(len(unified)),
        "unique_origins": int(unified["origin_place_id"].nunique()),
        "unique_destinations": int(
            unified["destination_place_id"].nunique()
        ),
        "duplicate_pairs": int(
            unified.duplicated(
                ["origin_place_id", "destination_place_id"]
            ).sum()
        ),
        "available_routes": {
            "walking": int(
                (unified["walking_status"] == "REACHABLE").sum()
            ),
            "driving": int(
                (unified["driving_status"] == "REACHABLE").sum()
            ),
            "driving_time": int(
                (unified["driving_time_status"] == "REACHABLE").sum()
            ),
            "ride_hailing": int(
                (unified["ride_hailing_status"] == "REACHABLE").sum()
            ),
        },
        "missing_metrics": {
            column: int(unified[column].isna().sum())
            for column in numeric_columns
        },
        "output_columns": list(unified.columns),
        "output_file": str(OUTPUT_FILE),
        "validation_passed": True,
    }

    with open(REPORT_FILE, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4, ensure_ascii=False)

    logger.info("Unified transportation matrix completed.")
    logger.info("Route pairs: %s", len(unified))
    logger.info("Output: %s", OUTPUT_FILE)
    logger.info("Report: %s", REPORT_FILE)

    print("\n========== UNIFIED TRANSPORTATION MATRIX ==========")
    print(json.dumps(report, indent=4, ensure_ascii=False))


if __name__ == "__main__":
    main()