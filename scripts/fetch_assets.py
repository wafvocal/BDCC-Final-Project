r"""Save the Deadlock API hero, item and rank lists for the pipeline.

The EMR job reads these JSON files from S3 instead of calling the API, so
the cluster does not need the API to be reachable. Run on Jojie from the
repo root:
    python scripts/fetch_assets.py
    aws s3 cp data/assets s3://bdcc-kpande-final-bsdsba2028/assets \
        --recursive
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from deadlock_playstyle.assets import ASSET_NAMES, fetch_asset  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "data/assets"


def main():
    """Download each asset list and save it as JSON under data/assets."""
    OUT.mkdir(parents=True, exist_ok=True)
    for name in ASSET_NAMES:
        records = fetch_asset(name)
        (OUT / f"{name}.json").write_text(json.dumps(records))
        print(f"{name}: {len(records)} records")


if __name__ == "__main__":
    main()
