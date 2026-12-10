import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data/processed/transportation"
LOG_DIR = ROOT / "logs"

UNIFIED_FILE = DATA_DIR / "cairo_transportation_matrix.parquet"

SOURCE_FILES = {
    "walking": DATA_DIR / "cairo_walking_distance_matrix.parquet",
    "driving": DATA_DIR / "cairo_driving_distance_matrix.parquet",
    "driving_time": DATA_DIR / "cairo_driving_time_matrix.parquet",
    "ride_hailing": DATA_DIR / "cairo_ride_hailing_cost_matrix.parquet",
}

REPORT_FILE = LOG_DIR / "transportation_validation_report.json"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

logger = logging.getLogger(__name__)

KEYS = ["origin_place_id", "destination_place_id"]

METRICS = {
    "walking_distance_m": "walking_status",
    "walking_time_min": "walking_time_status",
    "driving_distance_m": "driving_status",
    "driving_time_min": "driving_time_status",
    "ride_hailing_estimated_fare_egp": "ride_hailing_status",
}


def route_set(df):
    return set(
        zip(
            df["origin_place_id"],
            df["destination_place_id"],
        )
    )


def main():
    logger.info("Loading unified transportation matrix...")

    if not UNIFIED_FILE.exists():
        raise FileNotFoundError(UNIFIED_FILE)

    df = pd.read_parquet(UNIFIED_FILE)

    required_columns = KEYS + list(METRICS.keys()) + list(METRICS.values())

    missing_columns = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(f"Missing columns: {missing_columns}")

    checks = {}

    # 1. Basic integrity
    checks["missing_place_ids"] = int(
        df[KEYS].isna().any(axis=1).sum()
    )

    checks["duplicate_route_pairs"] = int(
        df.duplicated(KEYS).sum()
    )

    checks["total_route_pairs"] = int(len(df))
    checks["unique_origins"] = int(df["origin_place_id"].nunique())
    checks["unique_destinations"] = int(
        df["destination_place_id"].nunique()
    )

    # 2. Numeric validation
    numeric_results = {}

    for column in METRICS:
        values = pd.to_numeric(df[column], errors="coerce")

        numeric_results[column] = {
            "missing": int(values.isna().sum()),
            "negative": int((values.dropna() < 0).sum()),
            "non_finite": int(
                (~np.isfinite(values.dropna())).sum()
            ),
        }

    checks["numeric_validation"] = numeric_results

    # 3. Status consistency
    status_results = {}

    for metric, status_column in METRICS.items():
        available = df[metric].notna()
        reachable = df[status_column].eq("REACHABLE")

        status_results[metric] = {
            "reachable_count": int(reachable.sum()),
            "unavailable_count": int(
                df[status_column].eq("UNAVAILABLE").sum()
            ),
            "status_value_mismatches": int(
                (available != reachable).sum()
            ),
            "unexpected_status_values": int(
                (~df[status_column].isin(
                    ["REACHABLE", "UNAVAILABLE"]
                )).sum()
            ),
        }

    checks["status_consistency"] = status_results

    # 4. Compare each mode with its original source matrix
    logger.info("Comparing source matrices...")

    source_results = {}

    for mode, path in SOURCE_FILES.items():
        if not path.exists():
            raise FileNotFoundError(path)

        source = pd.read_parquet(path)

        source_pairs = route_set(source)
        unified_pairs = route_set(df)

        missing_from_unified = len(source_pairs - unified_pairs)

        if mode == "walking":
            status_column = "walking_status"
        elif mode == "driving":
            status_column = "driving_status"
        elif mode == "driving_time":
            status_column = "driving_time_status"
        else:
            status_column = "ride_hailing_status"

        available_pairs = route_set(
            df.loc[df[status_column] == "REACHABLE", KEYS]
        )

        source_results[mode] = {
            "source_route_pairs": int(len(source_pairs)),
            "reachable_in_unified": int(len(available_pairs)),
            "missing_source_pairs_in_unified": int(
                missing_from_unified
            ),
            "missing_reachable_pairs": int(
                len(source_pairs - available_pairs)
            ),
            "extra_reachable_pairs": int(
                len(available_pairs - source_pairs)
            ),
        }

    checks["source_matrix_comparison"] = source_results

    # 5. Self-route validation
    self_routes = df[
        df["origin_place_id"] == df["destination_place_id"]
    ]

    self_route_results = {}

    for metric in METRICS:
        values = self_routes[metric].dropna()

        self_route_results[metric] = {
            "available_self_routes": int(len(values)),
            "non_zero_self_routes": int(
                (~np.isclose(values, 0)).sum()
            ),
        }

    checks["self_route_validation"] = {
        "self_route_count": int(len(self_routes)),
        "metrics": self_route_results,
    }

    # 6. Distinct place pairs with zero distances
    distinct_pairs = df[
        df["origin_place_id"] != df["destination_place_id"]
    ]

    zero_distance_results = {}

    for metric in [
        "walking_distance_m",
        "driving_distance_m",
    ]:
        values = distinct_pairs[metric].dropna()

        zero_distance_results[metric] = int(
            np.isclose(values, 0).sum()
        )

    checks["distinct_places_with_zero_network_distance"] = (
        zero_distance_results
    )

    # 7. Final pass/fail
    numeric_errors = sum(
        result["negative"] + result["non_finite"]
        for result in numeric_results.values()
    )

    status_errors = sum(
        result["status_value_mismatches"]
        + result["unexpected_status_values"]
        for result in status_results.values()
    )

    source_errors = sum(
        result["missing_source_pairs_in_unified"]
        + result["missing_reachable_pairs"]
        + result["extra_reachable_pairs"]
        for result in source_results.values()
    )

    self_route_errors = sum(
        result["non_zero_self_routes"]
        for result in self_route_results.values()
    )

    validation_passed = all([
        checks["missing_place_ids"] == 0,
        checks["duplicate_route_pairs"] == 0,
        numeric_errors == 0,
        status_errors == 0,
        source_errors == 0,
        self_route_errors == 0,
    ])

    report = {
        "validation_passed": validation_passed,
        "total_route_pairs": checks["total_route_pairs"],
        "unique_origins": checks["unique_origins"],
        "unique_destinations": checks["unique_destinations"],
        "checks": checks,
    }

    LOG_DIR.mkdir(parents=True, exist_ok=True)

    with open(REPORT_FILE, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4, ensure_ascii=False)

    print("\n========== FINAL TRANSPORTATION VALIDATION ==========")
    print(json.dumps(report, indent=4, ensure_ascii=False))

    logger.info("Validation report saved: %s", REPORT_FILE)

    if not validation_passed:
        raise RuntimeError(
            "Transportation validation failed. "
            "Review the report before proceeding."
        )

    logger.info("ALL TRANSPORTATION VALIDATION CHECKS PASSED.")


if __name__ == "__main__":
    main()