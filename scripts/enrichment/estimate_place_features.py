from pathlib import Path
import json
import pandas as pd
from datetime import datetime, timezone

# =========================================================
# RAHHAL - Estimate Missing Place Features
# Category-based estimates only; NOT verified real-world facts.
# =========================================================

ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = ROOT / "data/processed/places/cairo_places_osm_enriched.parquet"
OUTPUT_PARQUET = ROOT / "data/processed/places/cairo_places_estimated.parquet"
OUTPUT_CSV = ROOT / "data/processed/places/cairo_places_estimated.csv"
REPORT_FILE = ROOT / "logs/place_feature_estimation_report.json"

DURATION_PRIORS = {
    "museum": (90, 150),
    "historic_site": (45, 90),
    "restaurant": (60, 90),
    "cafe": (30, 60),
    "park": (60, 120),
    "garden": (60, 120),
    "attraction": (60, 120),
    "theme_park": (180, 300),
    "zoo": (120, 180),
    "aquarium": (90, 120),
    "gallery": (45, 90),
    "viewpoint": (20, 45),
}

INDOOR_OUTDOOR_PRIORS = {
    "museum": "LIKELY_INDOOR",
    "gallery": "LIKELY_INDOOR",
    "aquarium": "LIKELY_INDOOR",
    "park": "LIKELY_OUTDOOR",
    "garden": "LIKELY_OUTDOOR",
    "viewpoint": "LIKELY_OUTDOOR",
    "historic_site": "MIXED_OR_CONTEXT_DEPENDENT",
    "zoo": "MIXED_OR_CONTEXT_DEPENDENT",
    "theme_park": "MIXED_OR_CONTEXT_DEPENDENT",
    "attraction": "MIXED_OR_CONTEXT_DEPENDENT",
}

def main():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"Input file not found: {INPUT_FILE}")

    df = pd.read_parquet(INPUT_FILE)
    initial_rows = len(df)

    required_columns = {"place_id", "name", "category"}
    missing_columns = required_columns - set(df.columns)

    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    if df["place_id"].duplicated().any():
        raise ValueError("Duplicate place_id values detected. Stopping to protect data integrity.")

    # -----------------------------------------------------
    # 1. Estimated visit duration
    # -----------------------------------------------------
    def get_duration(category):
        if category == "hotel":
            return pd.Series({
                "visit_duration_min": pd.NA,
                "visit_duration_max": pd.NA,
                "visit_duration_recommended": pd.NA,
                "duration_status": "NOT_APPLICABLE",
                "duration_method": "category_based_prior_v1",
                "duration_confidence_level": "NOT_APPLICABLE",
            })

        if category not in DURATION_PRIORS:
            return pd.Series({
                "visit_duration_min": pd.NA,
                "visit_duration_max": pd.NA,
                "visit_duration_recommended": pd.NA,
                "duration_status": "UNKNOWN",
                "duration_method": "category_based_prior_v1",
                "duration_confidence_level": "UNKNOWN",
            })

        minimum, maximum = DURATION_PRIORS[category]
        recommended = round((minimum + maximum) / 2)

        return pd.Series({
            "visit_duration_min": minimum,
            "visit_duration_max": maximum,
            "visit_duration_recommended": recommended,
            "duration_status": "ESTIMATED_CATEGORY_PRIOR",
            "duration_method": "category_based_prior_v1",
            "duration_confidence_level": "LOW",
        })

    duration_features = df["category"].apply(get_duration)
    df[duration_features.columns] = duration_features

    # -----------------------------------------------------
    # 2. Conservative indoor/outdoor classification
    # -----------------------------------------------------
    def get_environment(category):
        if category == "hotel" or category in {"restaurant", "cafe"}:
            return pd.Series({
                "indoor_outdoor": "UNKNOWN",
                "environment_status": "UNKNOWN",
                "environment_method": "category_based_prior_v1",
                "environment_confidence_level": "UNKNOWN",
            })

        if category not in INDOOR_OUTDOOR_PRIORS:
            return pd.Series({
                "indoor_outdoor": "UNKNOWN",
                "environment_status": "UNKNOWN",
                "environment_method": "category_based_prior_v1",
                "environment_confidence_level": "UNKNOWN",
            })

        environment = INDOOR_OUTDOOR_PRIORS[category]

        confidence = (
            "MEDIUM"
            if environment in {"LIKELY_INDOOR", "LIKELY_OUTDOOR"}
            else "LOW"
        )

        return pd.Series({
            "indoor_outdoor": environment,
            "environment_status": "INFERRED_CATEGORY_PRIOR",
            "environment_method": "category_based_prior_v1",
            "environment_confidence_level": confidence,
        })

    environment_features = df["category"].apply(get_environment)
    df[environment_features.columns] = environment_features

    # -----------------------------------------------------
    # 3. Preserve provenance and generate report
    # -----------------------------------------------------
    df["estimation_version"] = "1.0"
    df["estimated_at_utc"] = datetime.now(timezone.utc).isoformat()

    # Ensure no records were added or lost.
    if len(df) != initial_rows:
        raise RuntimeError("Row count changed during estimation.")

    OUTPUT_PARQUET.parent.mkdir(parents=True, exist_ok=True)
    REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)

    df.to_parquet(OUTPUT_PARQUET, index=False)
    df.to_csv(OUTPUT_CSV, index=False, encoding="utf-8-sig")

    report = {
        "project": "RAHHAL",
        "task": "Place Feature Estimation",
        "version": "1.0",
        "input_file": str(INPUT_FILE),
        "output_files": [str(OUTPUT_PARQUET), str(OUTPUT_CSV)],
        "total_places": len(df),
        "unique_place_ids": int(df["place_id"].nunique()),
        "duration_status_counts": {
            str(k): int(v)
            for k, v in df["duration_status"].value_counts(dropna=False).items()
        },
        "environment_status_counts": {
            str(k): int(v)
            for k, v in df["environment_status"].value_counts(dropna=False).items()
        },
        "duration_by_category": {},
        "environment_by_category": {},
        "important_note": (
            "Duration and environment values are heuristic category-based "
            "estimates, not verified facts or empirical probabilities."
        ),
    }

    for category, group in df.groupby("category"):
        report["duration_by_category"][str(category)] = {
            "places": len(group),
            "estimated": int(
                (group["duration_status"] == "ESTIMATED_CATEGORY_PRIOR").sum()
            ),
            "not_applicable": int(
                (group["duration_status"] == "NOT_APPLICABLE").sum()
            ),
            "unknown": int((group["duration_status"] == "UNKNOWN").sum()),
        }

        report["environment_by_category"][str(category)] = {
            str(k): int(v)
            for k, v in group["indoor_outdoor"].value_counts(dropna=False).items()
        }

    with open(REPORT_FILE, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=4)

    print("\nRAHHAL - PLACE FEATURE ESTIMATION")
    print("=" * 50)
    print(f"Total places: {len(df)}")
    print(f"Unique place IDs: {df['place_id'].nunique()}")
    print("\nDuration status:")
    print(df["duration_status"].value_counts(dropna=False))
    print("\nEnvironment classification:")
    print(df["indoor_outdoor"].value_counts(dropna=False))
    print("\nOutputs:")
    print(OUTPUT_PARQUET)
    print(OUTPUT_CSV)
    print(REPORT_FILE)
    print("\nCompleted successfully.")


if __name__ == "__main__":
    main()
