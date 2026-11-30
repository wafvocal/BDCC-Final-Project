# Scripts

- **`copy_to_s3.py`:** copies the newest `match_player` base files (60 GB by default) from the Deadlock data lake into `s3://bdcc-kpande-final-bsdsba2028/raw/match_player/`. The chosen files are saved in `docs/raw_file_list.json` and reused, and files already in S3 with the right size are skipped, so it is safe to rerun. `--dry-run` shows what it would copy.
- **`run_pipeline.py`:** the Spark job. Locally on Jojie with `--local` (for tests on the sample file) or on EMR through `emr_step.sh`. Writes JSON tables and Parquet samples under `--output`.
- **`emr_step.sh`:** runs `copy` or `pipeline` on the EMR primary node, after downloading the code from `s3://bdcc-kpande-final-bsdsba2028/code/`. See the README for the step arguments.
- **`fetch_assets.py`:** saves the hero, item and rank lists from the Deadlock API to `data/assets/`, for upload to S3 (the job reads them from there).

Bucket names and prefixes are constants at the top of each script. No AWS keys are stored anywhere: EMR uses its instance role, and Jojie uses `aws configure`.
