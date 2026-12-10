import json
import requests
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

OUTPUT_DIR = ROOT / "data/raw/reviews/auxiliary_fread"
REPORT_DIR = ROOT / "logs"

REPO = "IbrahimAmin/egyptian-arabic-fake-reviews"
API_URL = f"https://huggingface.co/api/datasets/{REPO}/tree/main?recursive=true"

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    print("Fetching dataset file list...")

    response = requests.get(API_URL, timeout=60)
    response.raise_for_status()

    files = response.json()

    parquet_files = [
        item for item in files
        if item.get("path", "").endswith(".parquet")
    ]

    if not parquet_files:
        raise RuntimeError("No Parquet files found.")

    downloaded = []

    for item in parquet_files:
        relative_path = item["path"]
        filename = Path(relative_path).name

        url = (
            f"https://huggingface.co/datasets/{REPO}"
            f"/resolve/main/{relative_path}"
        )

        destination = OUTPUT_DIR / filename

        if destination.exists():
            print(f"Already exists: {filename}")
            downloaded.append({
                "file": filename,
                "status": "ALREADY_EXISTS",
                "bytes": destination.stat().st_size
            })
            continue

        print(f"Downloading: {filename}")

        with requests.get(
            url,
            stream=True,
            timeout=120
        ) as r:
            r.raise_for_status()

            with open(destination, "wb") as f:
                for chunk in r.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        f.write(chunk)

        downloaded.append({
            "file": filename,
            "status": "DOWNLOADED",
            "bytes": destination.stat().st_size
        })

    report = {
        "dataset": REPO,
        "license": "MIT (as declared by dataset publisher)",
        "dataset_role": "AUXILIARY_ONLY",
        "original_source": "YelpZip",
        "language": "Egyptian Arabic (translated)",
        "files": downloaded
    }

    report_path = REPORT_DIR / "fread_download_report.json"

    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=4)

    print("\nFREAD DOWNLOAD COMPLETE")
    print("=" * 40)

    for item in downloaded:
        print(item)

    print(f"\nSaved to: {OUTPUT_DIR}")
    print(f"Report: {report_path}")


if __name__ == "__main__":
    main()