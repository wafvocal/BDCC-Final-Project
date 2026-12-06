# Scripts

Pipeline:

- **`copy_to_s3.py`:** copies the newest `match_player` base files from the Deadlock data lake into `s3://bdcc-kpande-final-bsdsba2028/raw/match_player/` (`--target-gb`, default 60; the current run used 100 with `--extend`). The chosen files are saved in `docs/raw_file_list.json` and reused, and files already in S3 with the right size are skipped, so it is safe to rerun. `--dry-run` shows what it would copy.
- **`run_pipeline.py`:** the Spark job. Locally on Jojie with `--local` (for tests on the sample file) or on EMR through `emr_step.sh`. Writes JSON tables and Parquet samples under `--output`.
- **`emr_step.sh`:** runs the `copy`, `pipeline` or `probe` stage on the EMR primary node, after unpacking the code archive from `s3://bdcc-kpande-final-bsdsba2028/code/`. See the README for the step commands and environment variables.
- **`fetch_assets.py`:** saves the hero, item and rank lists from the Deadlock API to `data/assets/`, for upload to S3 (the job reads them from there).

Checks and figures:

- **`check_cluster_se.py`:** simulates correlated players and checks the match-clustered gap SE against a bootstrap over matches (numpy and pandas only).
- **`pooled_analysis.py`:** tests whether shared early-game playstyles exist across heroes (pre-registered criteria and null models).
- **`make_movement_viz.py`:** dark-canvas movement trails, occupancy small multiples and death visuals from replay positions or `death_sample`.
- **`verify_location.py`:** checks the economy-based archetypes against replay positions (lane corridors, distance travelled, map centre).

Replays (positions and deaths from match replays; off by default):

- **`fetch_replays.py`:** plans and fetches a stratified sample of replays and parses them with the Boon parser (`plan` and `fetch` steps; needs `--yes-i-approved` to run).
- **`probe_replay.py`:** parses one replay and prints the parser's API, to check the column names before a full run (EMR stage `probe`).
- **`run_replays.py`:** the EMR replay runner (being written): samples matches from the assignments, downloads and parses them in a process pool, and merges the results to Parquet in S3.

Bucket names and prefixes are constants at the top of each script. No AWS keys are stored anywhere: EMR uses its instance role, and Jojie uses `aws configure`.
