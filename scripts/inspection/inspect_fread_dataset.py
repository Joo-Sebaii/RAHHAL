import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT / "data/raw/reviews/auxiliary_fread"
REPORT_DIR = ROOT / "logs"

def main():
    files = sorted(DATA_DIR.glob("*.parquet"))

    if not files:
        raise FileNotFoundError("No Parquet files found.")

    datasets = []

    for file in files:
        df = pd.read_parquet(file)

        print(f"\nFile: {file.name}")
        print(f"Rows: {len(df):,}")
        print(f"Columns: {len(df.columns)}")

        datasets.append(df)

    data = pd.concat(datasets, ignore_index=True)

    print("\n" + "=" * 60)
    print("RAHHAL - FREAD DATASET INSPECTION")
    print("=" * 60)

    print(f"\nTotal records: {len(data):,}")
    print(f"Total columns: {len(data.columns)}")

    print("\n[1] COLUMN NAMES AND TYPES")
    print(data.dtypes.to_string())

    print("\n[2] MISSING VALUES")
    missing = data.isna().sum()
    missing_pct = (missing / len(data) * 100).round(2)

    missing_report = pd.DataFrame({
        "missing": missing,
        "missing_pct": missing_pct
    })

    print(missing_report.to_string())

    print("\n[3] DUPLICATES")
    print("Exact duplicate rows:", data.duplicated().sum())

    print("\n[4] LOW-CARDINALITY COLUMNS")
    categorical = {}

    for col in data.columns:
        if data[col].nunique(dropna=True) <= 20:
            counts = data[col].value_counts(dropna=False)
            categorical[col] = {
                str(k): int(v)
                for k, v in counts.items()
            }

            print(f"\n{col}:")
            print(counts.to_string())

    print("\n[5] SAMPLE RECORDS")
    print(data.head(5).to_string(index=False))

    report = {
        "total_records": int(len(data)),
        "total_columns": int(len(data.columns)),
        "columns": {
            col: str(dtype)
            for col, dtype in data.dtypes.items()
        },
        "missing_values": {
            col: {
                "count": int(missing[col]),
                "percentage": float(missing_pct[col])
            }
            for col in data.columns
        },
        "exact_duplicates": int(data.duplicated().sum()),
        "low_cardinality_distributions": categorical
    }

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    with open(
        REPORT_DIR / "fread_inspection_report.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(report, f, ensure_ascii=False, indent=4)

    print("\nInspection completed.")
    print("Report: logs/fread_inspection_report.json")


if __name__ == "__main__":
    main()