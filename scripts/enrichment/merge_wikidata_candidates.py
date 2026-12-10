import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent

PLACES_FILE = (
    ROOT / "data/processed/places/cairo_places_estimated.parquet"
)

REVIEW_FILE = (
    ROOT / "data/processed/places/wikidata_manual_review.csv"
)

WIKIDATA_FILE = (
    ROOT / "data/raw/places/wikidata_bulk_enrichment.csv"
)

OUTPUT_FILE = (
    ROOT / "data/processed/places/cairo_places_enriched_v2.parquet"
)

REPORT_FILE = (
    ROOT / "logs/wikidata_merge_report.json"
)


def parse_urls(value):
    if pd.isna(value):
        return None

    try:
        urls = json.loads(value)
        if isinstance(urls, list):
            return json.dumps(urls, ensure_ascii=False)
    except (ValueError, TypeError):
        pass

    return None


def main():
    places = pd.read_parquet(PLACES_FILE)
    review = pd.read_csv(REVIEW_FILE)
    wikidata = pd.read_csv(WIKIDATA_FILE)

    # Identify duplicate Wikidata IDs.
    duplicated_ids = set(
        review.loc[
            review["wikidata_id"].duplicated(keep=False),
            "wikidata_id"
        ].dropna()
    )

    # Only strong candidates, excluding rejected and duplicated IDs.
    eligible = review[
        (review["matching_suggestion"] == "STRONG_CANDIDATE")
        & (review["manual_decision"] != "REJECT")
        & (~review["wikidata_id"].isin(duplicated_ids))
    ].copy()

    # Match enrichment records to eligible place IDs.
    candidates = eligible.merge(
        wikidata,
        on=["place_id", "wikidata_id"],
        how="inner",
        suffixes=("", "_source")
    )

    candidates["wikidata_candidate_status"] = "UNVERIFIED"

    candidates["wikidata_candidate_websites"] = (
        candidates["wikidata_websites"].apply(parse_urls)
    )

    # Keep candidate information separate from verified place fields.
    candidate_columns = {
        "place_id": "place_id",
        "wikidata_id": "wikidata_id",
        "wikidata_label_en": "wikidata_candidate_label_en",
        "wikidata_label_ar": "wikidata_candidate_label_ar",
        "description_en": "wikidata_candidate_description_en",
        "description_ar": "wikidata_candidate_description_ar",
        "wikidata_latitude": "wikidata_candidate_latitude",
        "wikidata_longitude": "wikidata_candidate_longitude",
        "wikidata_candidate_websites": "wikidata_candidate_websites",
        "en_wikipedia": "wikidata_candidate_en_wikipedia",
        "ar_wikipedia": "wikidata_candidate_ar_wikipedia",
        "coordinate_distance_km": "wikidata_coordinate_distance_km",
        "name_similarity": "wikidata_name_similarity",
        "wikidata_candidate_status": "wikidata_candidate_status",
    }

    available = {
        source: target
        for source, target in candidate_columns.items()
        if source in candidates.columns
    }

    candidate_data = candidates[list(available)].rename(
        columns=available
    )

    # Ensure one candidate row per place.
    candidate_data = candidate_data.drop_duplicates(
        subset="place_id"
    )

    # Merge without overwriting existing place data.
    result = places.merge(
        candidate_data,
        on="place_id",
        how="left",
        validate="one_to_one"
    )

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    result.to_parquet(OUTPUT_FILE, index=False)

    report = {
        "input_places": int(len(places)),
        "strong_candidates": int(
            (review["matching_suggestion"] == "STRONG_CANDIDATE").sum()
        ),
        "duplicate_wikidata_ids_excluded": len(duplicated_ids),
        "eligible_candidates": int(len(eligible)),
        "merged_candidates": int(len(candidate_data)),
        "output_places": int(len(result)),
        "output_columns": int(len(result.columns)),
        "candidate_status": "UNVERIFIED",
        "output_file": str(OUTPUT_FILE),
    }

    REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)

    with open(REPORT_FILE, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=4)

    print("\nRAHHAL - WIKIDATA CANDIDATE MERGE")
    print("=" * 45)

    for key, value in report.items():
        print(f"{key}: {value}")

    print("\nCompleted successfully.")


if __name__ == "__main__":
    main()