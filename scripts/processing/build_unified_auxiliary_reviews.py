import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]

FREAD_PATH = (
    ROOT / "data/processed/reviews/auxiliary_fread/"
    "fread_all_normalized.parquet"
)

AFRD_PATH = (
    ROOT / "data/raw/reviews/auxiliary_afrd/"
    "Balanced_Dataset/Balanced_Data.xlsx"
)

OUTPUT_DIR = ROOT / "data/processed/reviews/unified_auxiliary"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def clean_text(series):
    return series.fillna("").astype(str).str.strip()


def build_fread():
    df = pd.read_parquet(FREAD_PATH)

    result = pd.DataFrame({
        "review_id": "FREAD_" + df["review_id"].astype(str),
        "review_text": clean_text(df["review_text"]),
        "original_review_text": clean_text(
            df["original_review_text"]
        ),
        "fake_label": df["review_label"].astype(str).str.upper(),
        "sentiment_label": (
            df["sentiment_label"].astype(str).str.upper()
        ),
        "rating": pd.to_numeric(df["rating"], errors="coerce"),
        "domain": "UNKNOWN",
        "source_dataset": "FREAD",
        "language": df["language"],
        "geographic_scope": "NOT_CAIRO",
        "place_id": None,
        "reviewer_review_count": df["reviewer_review_count"],
        "reviewer_tenure_days": df["reviewer_tenure_days"],
        "rating_deviation": df["rating_deviation"],
        "dataset_split": df["dataset_split"].astype(str).str.upper(),
        "dataset_role": "AUXILIARY_ONLY",
        "source_license": df["source_license"],
    })

    return result


def build_afrd():
    sheets = pd.read_excel(AFRD_PATH, sheet_name=None)

    frames = []

    for sheet_name, df in sheets.items():

        domain = {
            "hotel": "HOTEL",
            "product": "PRODUCT",
            "resturant": "RESTAURANT",
            "restaurant": "RESTAURANT",
        }.get(sheet_name.lower(), "UNKNOWN")

        result = pd.DataFrame({
            "review_id": None,
            "review_text": clean_text(df["Text"]),
            "original_review_text": clean_text(df["Text"]),
            "fake_label": (
                df["Class"]
                .astype(str)
                .str.upper()
                .replace({
                    "TRUTHFUL": "AUTHENTIC",
                    "FAKE": "FAKE",
                })
            ),
            "sentiment_label": (
                df["Polarity"]
                .astype(str)
                .str.upper()
            ),
            "rating": pd.to_numeric(
                df["Rating"], errors="coerce"
            ),
            "domain": domain,
            "source_dataset": "AFRD",
            "language": "AR",
            "geographic_scope": "UNKNOWN",
            "place_id": None,
            "reviewer_review_count": pd.NA,
            "reviewer_tenure_days": pd.NA,
            "rating_deviation": pd.NA,
            "dataset_split": "UNASSIGNED",
            "dataset_role": "AUXILIARY_ONLY",
            "source_license": "DECLARED_CC_BY_4.0_UNVERIFIED",
        })

        frames.append(result)

    return pd.concat(frames, ignore_index=True)


print("Building FREAD...")
fread = build_fread()

print("Building AFRD...")
afrd = build_afrd()

# Assign stable AFRD IDs.
afrd["review_id"] = [
    f"AFRD_{i:06d}"
    for i in range(1, len(afrd) + 1)
]

# Combine datasets.
unified = pd.concat(
    [fread, afrd],
    ignore_index=True
)

# Normalize review text for duplicate auditing.
unified["text_normalized"] = (
    unified["review_text"]
    .str.lower()
    .str.replace(r"\s+", " ", regex=True)
    .str.strip()
)

# Flag duplicates without deleting records.
unified["duplicate_text"] = (
    unified["text_normalized"].duplicated(keep=False)
)

# Validate labels.
allowed_labels = {"FAKE", "AUTHENTIC"}

invalid_labels = sorted(
    set(unified["fake_label"].dropna()) - allowed_labels
)

if invalid_labels:
    raise ValueError(f"Unexpected labels: {invalid_labels}")

# Validate IDs.
if unified["review_id"].duplicated().any():
    raise ValueError("Duplicate review IDs detected.")

# Save unified data.
output_path = OUTPUT_DIR / "unified_auxiliary_reviews.parquet"

unified.to_parquet(output_path, index=False)

# Generate report.
report = {
    "total_reviews": len(unified),
    "source_distribution": (
        unified["source_dataset"].value_counts().to_dict()
    ),
    "label_distribution": (
        unified["fake_label"].value_counts().to_dict()
    ),
    "sentiment_distribution": (
        unified["sentiment_label"].value_counts().to_dict()
    ),
    "domain_distribution": (
        unified["domain"].value_counts().to_dict()
    ),
    "split_distribution": (
        unified["dataset_split"].value_counts().to_dict()
    ),
    "geographic_scope": (
        unified["geographic_scope"].value_counts().to_dict()
    ),
    "duplicate_text_rows": int(
        unified["duplicate_text"].sum()
    ),
    "unique_review_ids": int(
        unified["review_id"].nunique()
    ),
    "null_place_ids": int(
        unified["place_id"].isna().sum()
    ),
    "invalid_labels": invalid_labels,
}

report_path = OUTPUT_DIR / "unified_auxiliary_report.json"

with open(report_path, "w", encoding="utf-8") as f:
    json.dump(report, f, ensure_ascii=False, indent=4, default=str)

print("\n========== UNIFIED DATASET ==========")

for key, value in report.items():
    print(f"{key}: {value}")

print("\nSaved:", output_path)
print("Report:", report_path)