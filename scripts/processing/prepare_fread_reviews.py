import hashlib
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent

INPUT_DIR = ROOT / "data/raw/reviews/auxiliary_fread"
OUTPUT_DIR = ROOT / "data/processed/reviews/auxiliary_fread"
REPORT_DIR = ROOT / "logs"


def make_review_id(split, index):
    value = f"FREAD:{split}:{index}"
    return hashlib.sha256(value.encode()).hexdigest()[:20]


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    frames = []

    for filename, split in [
        ("train-00000-of-00001.parquet", "train"),
        ("test-00000-of-00001.parquet", "test"),
    ]:
        path = INPUT_DIR / filename

        if not path.exists():
            raise FileNotFoundError(path)

        df = pd.read_parquet(path)

        df["dataset_split"] = split
        df["source_row_index"] = range(len(df))

        frames.append(df)

    data = pd.concat(frames, ignore_index=True)

    # Standardized RAHHAL review schema.
    result = pd.DataFrame({
        "review_id": [
            make_review_id(split, index)
            for split, index in zip(
                data["dataset_split"],
                data["source_row_index"]
            )
        ],

        "place_id": pd.NA,

        "review_text": data["normalized_translated_review"],

        "original_review_text": data["original_review"],

        "rating": data["rating"],

        "review_date": pd.to_datetime(
            data["date"],
            errors="coerce"
        ),

        "source": "FREAD_YELPZIP",

        "source_dataset": "Egyptian Arabic Fake Reviews",

        "source_user_id": data["user_id"],

        "source_product_id": data["product_id"],

        "language": "Egyptian Arabic (translated)",

        "review_label": data["label"].map({
            1: "AUTHENTIC",
            0: "FAKE"
        }),

        "sentiment_label": data["sentiment_label"],

        "positive_score": data["positive_normalized_score"],

        "neutral_score": data["neutral_normalized_score"],

        "negative_score": data["negative_normalized_score"],

        "spam_hit_score": data["spam_hit_score"],

        "review_word_count": data["arabic_num_words"],

        "text_entropy_1": data["entropy1"],

        "text_entropy_2": data["entropy2"],

        "reviewer_review_count": data["review_count"],

        "reviewer_gap_days": data["review_gap_days"],

        "reviewer_first_review_date": pd.to_datetime(
            data["first_review_date"],
            errors="coerce"
        ),

        "reviewer_last_review_date": pd.to_datetime(
            data["last_review_date"],
            errors="coerce"
        ),

        "reviewer_tenure_days": data["user_tenure_days"],

        "place_average_rating": data["product_avg_rating"],

        "rating_deviation": data["rating_deviation"],

        "place_first_review_date": pd.to_datetime(
            data["product_first_review_date"],
            errors="coerce"
        ),

        "days_since_place_first_review": data["days_since_first_review"],

        "dataset_split": data["dataset_split"],

        "geographic_scope": "NOT_CAIRO",

        "dataset_role": "AUXILIARY_ONLY",

        "place_link_status": "NOT_LINKED",

        "source_license": "MIT_AS_DECLARED_BY_PUBLISHER",
    })

    # Preserve the original split.
    train = result[result["dataset_split"] == "train"]
    test = result[result["dataset_split"] == "test"]

    train.to_parquet(
        OUTPUT_DIR / "fread_train_normalized.parquet",
        index=False
    )

    test.to_parquet(
        OUTPUT_DIR / "fread_test_normalized.parquet",
        index=False
    )

    result.to_parquet(
        OUTPUT_DIR / "fread_all_normalized.parquet",
        index=False
    )

    report = {
        "total_reviews": int(len(result)),
        "train_reviews": int(len(train)),
        "test_reviews": int(len(test)),
        "unique_review_ids": int(result["review_id"].nunique()),
        "missing_review_text": int(result["review_text"].isna().sum()),
        "missing_review_date": int(result["review_date"].isna().sum()),
        "label_distribution": {
            str(k): int(v)
            for k, v in result["review_label"].value_counts().items()
        },
        "geographic_scope": "NOT_CAIRO",
        "dataset_role": "AUXILIARY_ONLY",
        "place_linked_reviews": int(result["place_id"].notna().sum()),
        "output_columns": int(len(result.columns)),
    }

    with open(
        REPORT_DIR / "fread_normalization_report.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(report, f, ensure_ascii=False, indent=4)

    print("\nRAHHAL - FREAD NORMALIZATION")
    print("=" * 45)

    for key, value in report.items():
        print(f"{key}: {value}")

    print("\nCompleted successfully.")


if __name__ == "__main__":
    main()