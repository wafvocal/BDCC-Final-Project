# Scripts

- **`copy_to_s3.py`:** copies the newest `match_player` base files (60 GB by default) from the Deadlock data lake into `s3://bdcc-kpande-final-bsdsba2028/raw/match_player/`, streaming through Jojie. It skips files already in S3, so it's safe to rerun. Use `python scripts/copy_to_s3.py --dry-run` to see what it would copy.
- **EMR bootstrap (to do):** install extra Python packages on every node (e.g. `umap-learn`, `hdbscan`, `shap`).

Put bucket names and prefixes in variables at the top of each script. Never hardcode AWS keys: EMR uses its instance profile, and Jojie uses `aws configure`.
