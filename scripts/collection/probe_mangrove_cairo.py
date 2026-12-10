import json
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.parse import urlencode

ROOT = Path(__file__).resolve().parents[2]

OUTPUT_DIR = ROOT / "data/raw/reviews/mangrove"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Cairo bounding box: west, south, east, north
bbox = "31.1857,29.7650,31.8869,30.2715"

params = {
    "bbox": bbox,
    "limit": 1000,
}

url = (
    "https://api.mangrove.reviews/reviews?"
    + urlencode(params)
)

print("Querying Mangrove API...")
print("Bounding box:", bbox)

request = Request(
    url,
    headers={"Accept": "application/json"},
)

try:
    with urlopen(request, timeout=60) as response:
        status = response.status
        raw = response.read().decode("utf-8")

    print("\nHTTP STATUS:", status)

    data = json.loads(raw)

    output_path = OUTPUT_DIR / "cairo_api_probe.json"

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    print("Response type:", type(data).__name__)

    if isinstance(data, list):
        print("Returned records:", len(data))

        if data:
            print("\nFIRST RECORD:")
            print(json.dumps(
                data[0],
                ensure_ascii=False,
                indent=2
            ))

    elif isinstance(data, dict):
        print("Top-level keys:", list(data.keys()))

        for key, value in data.items():
            if isinstance(value, list):
                print(f"{key}: {len(value)} records")

                if value:
                    print("\nFIRST RECORD:")
                    print(json.dumps(
                        value[0],
                        ensure_ascii=False,
                        indent=2
                    ))
                break

    print("\nSaved:", output_path)

except Exception as exc:
    print("\nAPI REQUEST FAILED:")
    print(type(exc).__name__, str(exc))