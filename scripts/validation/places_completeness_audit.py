from pathlib import Path
import pandas as pd
import json

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    BASE_DIR / "data/processed/places/"
    "cairo_places_osm_enriched.parquet"
)

OUTPUT_DIR = BASE_DIR / "data/processed/places"
REPORT_DIR = BASE_DIR / "logs"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

FIELD_DEFINITIONS = {
    "place_id": {
        "columns": ["place_id"],
        "group": "Core",
        "method": "Source data",
        "priority": "CRITICAL",
        "applies_to": "all"
    },
    "name": {
        "columns": ["name"],
        "group": "Core",
        "method": "Source data",
        "priority": "CRITICAL",
        "applies_to": "all"
    },
    "category": {
        "columns": ["category"],
        "group": "Core",
        "method": "Source data",
        "priority": "CRITICAL",
        "applies_to": "all"
    },
    "latitude": {
        "columns": ["latitude"],
        "group": "Core",
        "method": "Source data",
        "priority": "CRITICAL",
        "applies_to": "all"
    },
    "longitude": {
        "columns": ["longitude"],
        "group": "Core",
        "method": "Source data",
        "priority": "CRITICAL",
        "applies_to": "all"
    },
    "address": {
        "columns": ["addr:street", "addr:city"],
        "group": "Core",
        "method": "Reverse geocoding",
        "priority": "IMPORTANT",
        "applies_to": "all"
    },
    "description": {
        "columns": ["description"],
        "group": "Core",
        "method": "Verified sources + NLP/LLM",
        "priority": "IMPORTANT",
        "applies_to": "all"
    },
    "source": {
        "columns": ["source"],
        "group": "Core",
        "method": "Source metadata",
        "priority": "CRITICAL",
        "applies_to": "all"
    },
    "last_verified": {
        "columns": ["last_verified"],
        "group": "Core",
        "method": "Verification pipeline",
        "priority": "IMPORTANT",
        "applies_to": "all"
    },
    "opening_hours": {
        "columns": ["opening_hours"],
        "group": "Operational",
        "method": "External sources + verification",
        "priority": "CRITICAL",
        "applies_to": "all"
    },
    "entrance_fee": {
        "columns": ["fee"],
        "group": "Operational",
        "method": "External sources + verification",
        "priority": "IMPORTANT",
        "applies_to": [
            "museum", "historic_site", "attraction",
            "park", "garden", "theme_park",
            "zoo", "aquarium", "gallery", "viewpoint"
        ]
    },
    "visit_duration": {
        "columns": ["visit_duration"],
        "group": "Operational",
        "method": "Category-based estimation",
        "priority": "CRITICAL",
        "applies_to": "all"
    },
    "average_cost_per_person": {
        "columns": ["average_cost_per_person"],
        "group": "Operational",
        "method": "Price research + estimation",
        "priority": "IMPORTANT",
        "applies_to": ["restaurant", "cafe"]
    },
    "wheelchair_accessibility": {
        "columns": ["wheelchair"],
        "group": "Accessibility",
        "method": "Explicit source verification",
        "priority": "IMPORTANT",
        "applies_to": "all"
    },
    "indoor_outdoor": {
        "columns": ["indoor_outdoor"],
        "group": "Environment",
        "method": "Rule-based classification + NLP",
        "priority": "IMPORTANT",
        "applies_to": "all"
    },
    "booking_required": {
        "columns": ["reservation", "booking_required"],
        "group": "Operational",
        "method": "External source verification",
        "priority": "OPTIONAL",
        "applies_to": [
            "museum", "historic_site", "attraction",
            "restaurant", "cafe", "theme_park", "zoo"
        ]
    },
    "cuisine": {
        "columns": ["cuisine"],
        "group": "Category-specific",
        "method": "OSM + source enrichment",
        "priority": "IMPORTANT",
        "applies_to": ["restaurant", "cafe"]
    },
    "outdoor_seating": {
        "columns": ["outdoor_seating"],
        "group": "Category-specific",
        "method": "OSM + source enrichment",
        "priority": "OPTIONAL",
        "applies_to": ["restaurant", "cafe"]
    },
    "takeaway_delivery": {
        "columns": ["takeaway", "delivery"],
        "group": "Category-specific",
        "method": "OSM + source enrichment",
        "priority": "OPTIONAL",
        "applies_to": ["restaurant", "cafe"]
    },
    "activities": {
        "columns": ["activities"],
        "group": "Category-specific",
        "method": "Description-based classification",
        "priority": "IMPORTANT",
        "applies_to": ["park", "garden", "attraction"]
    }
}


def is_available(series):
    return (
        series.notna()
        & series.astype(str).str.strip().ne("")
    )


def get_applicable_categories(definition, categories):
    applies = definition["applies_to"]

    if applies == "all":
        return categories

    return applies


def main():

    print("=" * 65)
    print("RAHHAL - PLACES COMPLETENESS AUDIT")
    print("=" * 65)

    df = pd.read_parquet(INPUT_FILE)

    print("Total places:", len(df))
    print("Total existing columns:", len(df.columns))

    categories = sorted(df["category"].dropna().unique())

    # Field-level audit
    field_results = []

    for field, definition in FIELD_DEFINITIONS.items():

        columns = definition["columns"]

        existing_columns = [
            col for col in columns if col in df.columns
        ]

        if existing_columns:

            available = pd.Series(False, index=df.index)

            for col in existing_columns:
                available |= is_available(df[col])

        else:
            available = pd.Series(False, index=df.index)

        applicable_categories = get_applicable_categories(
            definition, categories
        )

        applicable = df["category"].isin(applicable_categories)

        total_applicable = int(applicable.sum())
        available_count = int((available & applicable).sum())
        missing_count = total_applicable - available_count

        coverage = (
            round(available_count / total_applicable * 100, 2)
            if total_applicable else None
        )

        field_results.append({
            "feature": field,
            "group": definition["group"],
            "priority": definition["priority"],
            "method": definition["method"],
            "applicable_places": total_applicable,
            "available": available_count,
            "missing": missing_count,
            "coverage_pct": coverage,
            "existing_columns": ", ".join(existing_columns) or "NOT CREATED"
        })

    field_df = pd.DataFrame(field_results)

    # Category-level audit
    category_results = []

    for category in categories:

        subset = df[df["category"] == category]

        for field, definition in FIELD_DEFINITIONS.items():

            applies = get_applicable_categories(
                definition, categories
            )

            if category not in applies:
                continue

            existing_columns = [
                col for col in definition["columns"]
                if col in df.columns
            ]

            if existing_columns:

                available = pd.Series(
                    False, index=subset.index
                )

                for col in existing_columns:
                    available |= is_available(subset[col])

            else:
                available = pd.Series(
                    False, index=subset.index
                )

            count = int(available.sum())
            total = len(subset)

            category_results.append({
                "category": category,
                "feature": field,
                "total_places": total,
                "available": count,
                "missing": total - count,
                "coverage_pct": round(count / total * 100, 2)
                if total else 0
            })

    category_df = pd.DataFrame(category_results)

    # Critical data validation
    validation = {}

    for col in ["place_id", "name", "category",
                "latitude", "longitude"]:

        if col not in df.columns:
            validation[col] = {
                "missing_column": True
            }
            continue

        available = is_available(df[col])

        validation[col] = {
            "missing": int((~available).sum()),
            "available": int(available.sum())
        }

    # Coordinate validity
    invalid_coordinates = (
        ~df["latitude"].between(-90, 90)
        | ~df["longitude"].between(-180, 180)
    )

    validation["invalid_coordinates"] = int(
        invalid_coordinates.sum()
    )

    # Save reports
    field_df.to_csv(
        OUTPUT_DIR / "places_completeness_audit.csv",
        index=False,
        encoding="utf-8-sig"
    )

    category_df.to_csv(
        OUTPUT_DIR / "places_category_completeness.csv",
        index=False,
        encoding="utf-8-sig"
    )

    report = {
        "total_places": len(df),
        "total_columns": len(df.columns),
        "categories": df["category"].value_counts().to_dict(),
        "critical_validation": validation,
        "field_completeness": field_results
    }

    (REPORT_DIR / "places_completeness_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

    print("\n[1] Critical validation")

    for field, result in validation.items():
        print(field, ":", result)

    print("\n[2] Feature coverage")

    print(
        field_df[
            ["feature", "applicable_places",
             "available", "missing", "coverage_pct"]
        ].to_string(index=False)
    )

    print("\n[3] Reports generated")

    print("places_completeness_audit.csv")
    print("places_category_completeness.csv")
    print("places_completeness_report.json")

    print("\nAudit completed successfully.")


if __name__ == "__main__":
    main()