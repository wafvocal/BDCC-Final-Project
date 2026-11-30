# Scripts

- **Data copy:** download the ranked subset of `match_player` from the Deadlock data lake into our S3 bucket.
- **EMR bootstrap:** install extra Python packages on every node (e.g. `umap-learn`, `hdbscan`, `shap`).

Put bucket names and prefixes in variables at the top of each script. Never hardcode AWS keys: EMR uses its instance profile, and Jojie uses `aws configure`.
