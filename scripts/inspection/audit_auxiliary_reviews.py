import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

AFRD_PATH = ROOT / "data/raw/reviews/auxiliary_afrd/Balanced_Dataset/Balanced_Data.xlsx"
FREAD_PATH = ROOT / "data/processed/reviews/auxiliary_fread/fread_all_normalized.parquet"

OUTPUT_DIR = ROOT / "data/processed/reviews/auxiliary_audit"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def normalize_text(value):
    if pd.isna(value):
        return ""
    return re.sub(r"\s+", " ", str(value)).strip().lower()


def text_stats(series):
    texts = series.fillna("").astype(str)
    lengths = texts.str.split().str.len()

    return {
        "empty_texts": int(texts.str.strip().eq("").sum()),
        "mean_words": round(float(lengths.mean()), 2),
        "median_words": round(float(lengths.median()), 2),
        "min_words": int(lengths.min()),
        "max_words": int(lengths.max()),
        "arabic_texts": int(texts.str.contains(r"[\u0600-\u06FF]", regex=True).sum()),
    }


def value_counts(series):
    return {
        str(key): int(value)
        for key, value in series.value_counts(dropna=False).items()
    }


report = {}

# ---------------- AFRD ----------------

print("\n========== AFRD AUDIT ==========")

sheets = pd.read_excel(
    AFRD_PATH,
    sheet_name=None
)

afrd_frames = []

for sheet_name, df in sheets.items():
    domain = "Restaurant" if sheet_name.lower() == "resturant" else sheet_name

    df = df.copy()
    df["domain"] = domain
    df["source_dataset"] = "AFRD"
    df["text_normalized"] = df["Text"].map(normalize_text)

    afrd_frames.append(df)

    print(f"\n--- {domain} ---")
    print("Rows:", len(df))
    print("Class:", value_counts(df["Class"]))
    print("Polarity:", value_counts(df["Polarity"]))
    print("Rating:", value_counts(df["Rating"]))
    print("Text:", text_stats(df["Text"]))
    print("Duplicate normalized texts:", int(
        df["text_normalized"].duplicated().sum()
    ))

afrd = pd.concat(afrd_frames, ignore_index=True)

print("\n--- AFRD OVERALL ---")
print("Rows:", len(afrd))
print("Class:", value_counts(afrd["Class"]))
print("Polarity:", value_counts(afrd["Polarity"]))
print("Rating:", value_counts(afrd["Rating"]))
print("Domain:", value_counts(afrd["domain"]))
print("Duplicate normalized texts:", int(
    afrd["text_normalized"].duplicated().sum()
))

report["AFRD"] = {
    "rows": len(afrd),
    "domains": value_counts(afrd["domain"]),
    "class_distribution": value_counts(afrd["Class"]),
    "polarity_distribution": value_counts(afrd["Polarity"]),
    "rating_distribution": value_counts(afrd["Rating"]),
    "text_statistics": text_stats(afrd["Text"]),
    "duplicate_normalized_texts": int(
        afrd["text_normalized"].duplicated().sum()
    ),
    "class_by_polarity": pd.crosstab(
        afrd["Class"], afrd["Polarity"]
    ).to_dict(),
    "class_by_domain": pd.crosstab(
        afrd["domain"], afrd["Class"]
    ).to_dict(),
}

# Ensure consistent types before Parquet export
for col in afrd.select_dtypes(include=["object"]).columns:
    afrd[col] = afrd[col].astype("string")

afrd.to_parquet(
    OUTPUT_DIR / "afrd_audit_data.parquet",
    index=False
)

# ---------------- FREAD ----------------

print("\n========== FREAD AUDIT ==========")

fread = pd.read_parquet(FREAD_PATH)

text_candidates = [
    "review_text",
    "normalized_translated_review",
    "translated_review",
    "original_review_text",
]

text_col = next(
    (col for col in text_candidates if col in fread.columns),
    None
)

label_col = "review_label" if "review_label" in fread.columns else None

if text_col is None:
    raise ValueError("No supported review text column found.")

if label_col is None:
    raise ValueError("No supported review label column found.")

print("Label column:", label_col)
print("Text column:", text_col)

print("Rows:", len(fread))
print("Columns:", fread.columns.tolist())
print("Label column:", label_col)
print("Text column:", text_col)

fread_text = fread[text_col].fillna("").astype(str)

print("Labels:", value_counts(fread[label_col]))
print("Text:", text_stats(fread_text))
print("Duplicate normalized texts:", int(
    fread_text.map(normalize_text).duplicated().sum()
))

report["FREAD"] = {
    "rows": len(fread),
    "columns": fread.columns.tolist(),
    "label_distribution": value_counts(fread[label_col]),
    "text_statistics": text_stats(fread_text),
    "duplicate_normalized_texts": int(
        fread_text.map(normalize_text).duplicated().sum()
    ),
    "split_distribution": value_counts(fread["dataset_split"])
        if "dataset_split" in fread.columns else None,
    "geographic_scope": value_counts(fread["geographic_scope"])
        if "geographic_scope" in fread.columns else None,
    "dataset_role": value_counts(fread["dataset_role"])
        if "dataset_role" in fread.columns else None,
}

# ---------------- SAVE REPORT ----------------

report_path = OUTPUT_DIR / "auxiliary_reviews_audit.json"

with open(report_path, "w", encoding="utf-8") as file:
    json.dump(report, file, ensure_ascii=False, indent=4, default=str)

print("\n========== AUDIT COMPLETED ==========")
print("AFRD rows:", len(afrd))
print("FREAD rows:", len(fread))
print("Total auxiliary rows:", len(afrd) + len(fread))
print("Report:", report_path)
