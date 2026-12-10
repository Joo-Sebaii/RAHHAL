from pathlib import Path
from difflib import SequenceMatcher
import pandas as pd
import json
import re
import unicodedata

ROOT = Path(__file__).resolve().parents[2]

INPUT = ROOT / "data/raw/places/wikidata_bulk_enrichment.csv"
OUTPUT = ROOT / "data/processed/places/wikidata_review_queue.csv"
REPORT = ROOT / "logs/wikidata_review_report.json"


def normalize_name(value):
    if pd.isna(value):
        return ""

    value = str(value).lower().strip()
    value = unicodedata.normalize("NFKC", value)

    # Remove Arabic diacritics
    value = re.sub(r"[\u064B-\u065F\u0670]", "", value)

    # Normalize common Arabic letter variations
    value = value.replace("Ø£", "Ø§").replace("Ø¥", "Ø§").replace("Ø¢", "Ø§")
    value = value.replace("Ù‰", "ÙŠ")
    value = value.replace("Ø©", "Ù‡")

    # Remove punctuation and extra spaces
    value = re.sub(r"[^\w\s]", " ", value)
    value = re.sub(r"\s+", " ", value)

    return value


def similarity(a, b):
    a = normalize_name(a)
    b = normalize_name(b)

    if not a or not b:
        return 0.0

    return round(SequenceMatcher(None, a, b).ratio(), 3)


def parse_websites(value):
    if pd.isna(value) or not str(value).strip():
        return []

    try:
        result = json.loads(value)
        return result if isinstance(result, list) else []
    except (json.JSONDecodeError, TypeError):
        return []


def evaluate_record(row):
    name_sim = max(
        similarity(row["place_name"], row["wikidata_label_ar"]),
        similarity(row["place_name"], row["wikidata_label_en"])
    )

    distance = row["coordinate_distance_km"]

    if pd.isna(distance):
        distance = None
    else:
        distance = float(distance)

    # Conservative candidate classification.
    # These are review suggestions, NOT automatic verification.
    if distance is not None and distance <= 0.1 and name_sim >= 0.45:
        suggestion = "STRONG_CANDIDATE"
        priority = "HIGH"

    elif distance is not None and distance <= 1.0 and name_sim >= 0.30:
        suggestion = "POSSIBLE_MATCH"
        priority = "MEDIUM"

    elif distance is not None and distance > 5.0:
        suggestion = "POTENTIAL_MISMATCH"
        priority = "HIGH"

    else:
        suggestion = "MANUAL_REVIEW"
        priority = "MEDIUM"

    websites = parse_websites(row["wikidata_websites"])

    government_links = [
        url for url in websites
        if any(domain in url.lower() for domain in [
            ".gov.eg",
            ".gov",
            ".gov.uk",
            ".gov.sa"
        ])
    ]

    return pd.Series({
        "name_similarity": name_sim,
        "coordinate_distance_km_checked": distance,
        "matching_suggestion": suggestion,
        "review_priority": priority,
        "website_count": len(websites),
        "government_domain_candidates": json.dumps(
            government_links, ensure_ascii=False
        ),
        "manual_decision": "PENDING",
        "review_notes": ""
    })


def main():
    if not INPUT.exists():
        raise FileNotFoundError(INPUT)

    df = pd.read_csv(INPUT)

    required = {
        "place_id",
        "place_name",
        "category",
        "wikidata_id",
        "wikidata_label_ar",
        "wikidata_label_en",
        "coordinate_distance_km",
        "wikidata_websites"
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    if df["place_id"].duplicated().any():
        raise ValueError("Duplicate place_id values found.")

    if df["wikidata_id"].isna().any():
        raise ValueError("Some records have missing Wikidata IDs.")

    evaluation = df.apply(evaluate_record, axis=1)
    result = pd.concat([df, evaluation], axis=1)

    # Prioritize records needing attention.
    priority_order = {"HIGH": 0, "MEDIUM": 1, "LOW": 2}
    result["_priority_order"] = result["review_priority"].map(priority_order)

    result = result.sort_values(
        ["_priority_order", "name_similarity"],
        ascending=[True, False]
    ).drop(columns="_priority_order")

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.parent.mkdir(parents=True, exist_ok=True)

    result.to_csv(OUTPUT, index=False, encoding="utf-8-sig")

    report = {
        "total_records": len(result),
        "unique_places": int(result["place_id"].nunique()),
        "suggestions": {
            str(k): int(v)
            for k, v in result["matching_suggestion"].value_counts().items()
        },
        "review_priorities": {
            str(k): int(v)
            for k, v in result["review_priority"].value_counts().items()
        },
        "all_manual_decisions_pending": bool(
            (result["manual_decision"] == "PENDING").all()
        ),
        "output": str(OUTPUT),
        "note": (
            "Matching suggestions are heuristic only. "
            "No Wikidata record is automatically verified or merged."
        )
    }

    with open(REPORT, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=4)

    print("\nRAHHAL - WIKIDATA REVIEW QUEUE")
    print("=" * 45)
    print(f"Total records: {len(result)}")
    print(f"Unique places: {result['place_id'].nunique()}")

    print("\nMatching suggestions:")
    print(result["matching_suggestion"].value_counts())

    print("\nReview priorities:")
    print(result["review_priority"].value_counts())

    print("\nTop candidates:")
    print(
        result[[
            "place_name",
            "wikidata_label_en",
            "coordinate_distance_km",
            "name_similarity",
            "matching_suggestion"
        ]].head(15).to_string(index=False)
    )

    print("\nOutput:")
    print(OUTPUT)
    print(REPORT)
    print("\nCompleted successfully.")


if __name__ == "__main__":
    main()
