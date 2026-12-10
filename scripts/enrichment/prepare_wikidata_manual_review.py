import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    ROOT / "data" / "processed" / "places" /
    "wikidata_review_queue.csv"
)

OUTPUT_FILE = (
    ROOT / "data" / "processed" / "places" /
    "wikidata_manual_review.csv"
)

REPORT_FILE = (
    ROOT / "logs" / "wikidata_manual_review_report.json"
)


# These are clear semantic mismatches:
# a physical place is linked to an event or a person.
KNOWN_REJECTIONS = {
    "Q13605743": (
        "REJECT",
        "Wikidata entity represents a historical event, not the place."
    ),
    "Q14575581": (
        "REJECT",
        "Wikidata entity represents a historical event, not the place."
    ),
    "Q29198": (
        "REJECT",
        "Wikidata entity represents a historical event, not the place."
    ),
    "Q39524": (
        "REJECT",
        "Wikidata entity represents a person, not the place."
    ),
    "Q42013": (
        "REJECT",
        "Wikidata entity represents a person, not the place."
    ),
    "Q4631": (
        "REJECT",
        "Wikidata entity represents a person, not the place."
    ),
}


def main():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Input file not found: {INPUT_FILE}"
        )

    df = pd.read_csv(INPUT_FILE)

    required = {
        "place_id",
        "place_name",
        "wikidata_id",
        "wikidata_label_en",
        "matching_suggestion",
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    # All records start as pending.
    df["manual_decision"] = "PENDING"
    df["manual_review_reason"] = ""
    df["duplicate_wikidata_id"] = False

    # Pre-fill only clear semantic mismatches.
    for index, row in df.iterrows():
        wikidata_id = str(row["wikidata_id"])

        if wikidata_id in KNOWN_REJECTIONS:
            decision, reason = KNOWN_REJECTIONS[wikidata_id]

            df.at[index, "manual_decision"] = decision
            df.at[index, "manual_review_reason"] = reason

    # Flag repeated Wikidata IDs.
    duplicated_ids = (
        df["wikidata_id"].notna()
        & df["wikidata_id"].duplicated(keep=False)
    )

    df.loc[
        duplicated_ids,
        "duplicate_wikidata_id"
    ] = True

    # Add a column for human verification notes.
    df["reviewer_notes"] = ""

    # Save review file.
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_FILE, index=False, encoding="utf-8-sig")

    # Generate report.
    decision_counts = (
        df["manual_decision"]
        .value_counts()
        .to_dict()
    )

    suggestion_counts = (
        df["matching_suggestion"]
        .value_counts()
        .to_dict()
    )

    report = {
        "total_records": int(len(df)),
        "manual_decisions": {
            key: int(value)
            for key, value in decision_counts.items()
        },
        "matching_suggestions": {
            key: int(value)
            for key, value in suggestion_counts.items()
        },
        "records_with_duplicate_wikidata_id": int(
            duplicated_ids.sum()
        ),
        "unique_duplicated_wikidata_ids": int(
            df.loc[duplicated_ids, "wikidata_id"].nunique()
        ),
        "automatic_rejections": int(
            (df["manual_decision"] == "REJECT").sum()
        ),
        "remaining_pending": int(
            (df["manual_decision"] == "PENDING").sum()
        ),
        "note": (
            "Only clear person/event mismatches were pre-rejected. "
            "All other records require human verification. "
            "No records were automatically accepted."
        ),
    }

    REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)

    with open(REPORT_FILE, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=4)

    print("\nRAHHAL - MANUAL WIKIDATA REVIEW")
    print("=" * 45)

    print(f"Total records: {len(df)}")

    print("\nManual decisions:")
    print(df["manual_decision"].value_counts().to_string())

    print("\nDuplicate Wikidata IDs:")
    print(
        df.loc[
            duplicated_ids,
            ["place_name", "wikidata_id", "place_id"]
        ].to_string(index=False)
    )

    print("\nOutput files:")
    print(OUTPUT_FILE)
    print(REPORT_FILE)

    print("\nCompleted successfully.")


if __name__ == "__main__":
    main()