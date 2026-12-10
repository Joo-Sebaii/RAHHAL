import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

OUTPUT = ROOT / "data/processed/rahhal_data_overview.xlsx"

PLACES_FILE = (
    ROOT / "data/processed/places/"
    "cairo_places_enriched_v2.parquet"
)

FREAD_TRAIN = (
    ROOT / "data/raw/reviews/auxiliary_fread/"
    "train-00000-of-00001.parquet"
)

FREAD_TEST = (
    ROOT / "data/raw/reviews/auxiliary_fread/"
    "test-00000-of-00001.parquet"
)

WIKIDATA_FILE = (
    ROOT / "data/processed/places/"
    "wikidata_manual_review.csv"
)


def main():
    places = pd.read_parquet(PLACES_FILE)

    train = pd.read_parquet(FREAD_TRAIN)
    test = pd.read_parquet(FREAD_TEST)

    reviews = pd.concat(
        [train, test],
        ignore_index=True
    )

    wikidata = pd.read_csv(WIKIDATA_FILE)

    with pd.ExcelWriter(
        OUTPUT,
        engine="openpyxl"
    ) as writer:

        # Introduction
        overview = pd.DataFrame({
            "Dataset": [
                "Cairo Places",
                "FREAD Reviews",
                "Wikidata Candidates",
            ],
            "Records": [
                len(places),
                len(reviews),
                len(wikidata),
            ],
            "Purpose": [
                "Primary Cairo tourism places dataset",
                "Auxiliary fake review detection dataset",
                "Unverified external place enrichment",
            ],
            "Status": [
                "Collected and cleaned",
                "Downloaded and inspected",
                "Candidate data only",
            ],
        })

        overview.to_excel(
            writer,
            sheet_name="Overview",
            index=False
        )

        # Places sample
        places.head(150).to_excel(
            writer,
            sheet_name="Places Sample",
            index=False
        )

        # Places category distribution
        places.groupby(
            "category",
            dropna=False
        ).size().reset_index(
            name="count"
        ).sort_values(
            "count",
            ascending=False
        ).to_excel(
            writer,
            sheet_name="Places Categories",
            index=False
        )

        # Places feature coverage
        coverage = pd.DataFrame({
            "column": places.columns,
            "available": [
                places[c].notna().sum()
                for c in places.columns
            ],
        })

        coverage["missing"] = (
            len(places) - coverage["available"]
        )

        coverage["coverage_pct"] = (
            coverage["available"] / len(places) * 100
        ).round(2)

        coverage.to_excel(
            writer,
            sheet_name="Places Coverage",
            index=False
        )

        # Wikidata candidates
        wikidata.to_excel(
            writer,
            sheet_name="Wikidata Review",
            index=False
        )

        # FREAD review sample
        reviews.head(200).to_excel(
            writer,
            sheet_name="Reviews Sample",
            index=False
        )

        # Review label distribution
        reviews.groupby(
            "label_str",
            dropna=False
        ).size().reset_index(
            name="count"
        ).to_excel(
            writer,
            sheet_name="Review Labels",
            index=False
        )

        # FREAD feature coverage
        review_coverage = pd.DataFrame({
            "column": reviews.columns,
            "available": [
                reviews[c].notna().sum()
                for c in reviews.columns
            ],
        })

        review_coverage["missing"] = (
            len(reviews) - review_coverage["available"]
        )

        review_coverage.to_excel(
            writer,
            sheet_name="Review Coverage",
            index=False
        )

        # A few notes to avoid mixing datasets
        notes = pd.DataFrame({
            "Important Notes": [
                "Cairo Places is the primary geographic dataset.",
                "FREAD is auxiliary data, not Cairo reviews.",
                "FREAD product_id must not be linked to Cairo place_id.",
                "Wikidata candidate fields are UNVERIFIED.",
                "Estimated features are not verified real-world facts.",
                "Cairo-specific reviews are still needed.",
            ]
        })

        notes.to_excel(
            writer,
            sheet_name="Read Me",
            index=False
        )

    print("\nRAHHAL DATA OVERVIEW CREATED")
    print("=" * 40)
    print(f"Places: {len(places):,}")
    print(f"Reviews: {len(reviews):,}")
    print(f"Wikidata records: {len(wikidata):,}")
    print(f"\nExcel file: {OUTPUT}")


if __name__ == "__main__":
    main()