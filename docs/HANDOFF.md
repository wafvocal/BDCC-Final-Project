# Handoff: 2026-12-07 (laptop session → Jojie session)

## 2026-12-07 Jojie session: outcome
- Night cluster idled out; a new one (1 primary + 15 core m5.xlarge, emr-spark-8.1.0) ran everything below.
- **Full 6:00 run:** 264 files, 100.4 GB, 65,408,929 rows → 50,311,488 kept (~77.2 GB-equivalent, above 50 GB). Killed by driver memory (exit 143) at model D; resumed with `--models-only --xgb-max-train 150000`.
- **Replays:** 300 attempted via `replays-spark` on all core nodes, 293 parsed in 14.4 min.
- **9:00 run (`w540`):** also killed at model D; resumed with `--models-only --no-spark-permute` and `DRIVER_MEMORY=4g`.
- New knobs: env `MIN_EXECUTORS` (15), `DRIVER_MEMORY` (6g), `REPLAY_TASK_CPUS`; flags `--models-only`, `--no-spark-permute`; `code.tgz` is now built with `git archive HEAD deadlock_playstyle scripts docs/raw_file_list.json`.
- **Results:** synced under `data/results/full/` and `data/results/w540/` (`emr_logs/`, `run_log_models`, `replays/`, `pooled_analysis/`, `location_check.csv`). The local `full/run_log` was reconstructed from the EMR stdout. Report filled (commit "Fill the report from the 100 GB full run"), fig16 and fig21 redrawn.
- **Report:** final; every TBD filled (replays, 9:00 run, PCC), re-executed with no errors, `main.html` re-exported.
- **Screenshots:** fig01 is the real `aws s3 ls --summarize` output (264 objects, 93.5 GiB) rendered as an image, bucket name redacted. fig03 is the Instances (Hardware) tab (1 primary, 15 core, Running, On-Demand), cropped to the tab; m5.xlarge is stated from `aws emr describe-cluster` because the console table has no type column.
- **Presentation:** `bdcc-presentation/HANDOFF.md` lists 83 slide edits (old → new, `deck/content.js` key, source) plus figure swaps; committed locally (`fb0f822`) but not pushed (no write access to `qigol/bdcc-presentation`), file shared directly. Decisions: continuum reframe; 35 heroes "split into just a Fighter and a Laner (k = 2)"; leavers 10.1% of Normal-mode and 4.5% of ranked; Haze replaces Mina.
- **Cluster hours:** night cluster `j-01911383HV1RYDEX467M` 21:33–04:58 (1,024 normalized instance-hours); day cluster `j-0132198IUBHRFN5AK6Q` from 05:38 (512 normalized hours at 10:37; final figure once terminated).
- **S3 cleanup (done):** deleted the stale 2026-11-30 `results/full/run_log/` and `results/full/models/gbt_full/`; uploaded the rebuilt `run_log`.
- **Anonymity:** not needed (owner); the redactions stay.
- **Left for the owner:**
  - Terminate `j-0132198IUBHRFN5AK6Q` (idle; auto-terminates about 13:34) and read its final hours.
  - Apply the presentation edits in `bdcc-presentation/HANDOFF.md` and re-export the changed charts.

(Sections 0 to 8 below are the original laptop handoff, kept for reference.)

Owner prefers brevity, direct fixes, frequent status updates. Code style: PEP8,
docstring on every function, one-line comments on non-obvious steps.

## 0. First thing to do: merge
- Tonight's work is on branch **`handoff-2026-12-07`** (commit `75197ae` + this note). It is NOT on `main`.
- `origin/main` has a teammate's merged PR #1 (11 commits: report rewrite "Fighting for Souls",
  `report.py` split into `analysis/figures/style/summaries/tables/notebook.py`, redrawn fig05–fig15,
  `requirements.txt`, bucket name made a parameter for anonymity).
- Conflicting files: `main.ipynb`, `main.html`, `deadlock_playstyle/report.py`, `scripts/emr_step.sh`,
  `scripts/run_pipeline.py`, `scripts/copy_to_s3.py`, `README.md`, `scripts/README.md`, `docs/raw_file_list.json`.
- Plan agreed with the owner: merge the branch into main, **keep their notebook, html, figures and
  module split**, port our `report.py` additions (queue-aware `funnel_figure`, `pipeline_figure(raw_profile)`,
  `optional_table`, `decile_figure`, `location_figure`, `xgb` learner label, null-tier handling) into their
  new modules, keep their bucket parameter (`emr_step.sh s3://BUCKET STAGE`, `--bucket`/`PROJECT_BUCKET`)
  combined with our stages/env vars, keep our 100 GB `docs/raw_file_list.json`. Then re-add our new report
  sections (with `⟨TBD⟩` placeholders, see commit `75197ae`'s `main.ipynb`) onto their notebook.

## 1. AWS state
- Cluster **`j-01911383HV1RYDEX467M`** (1 primary + 15 core `m5.xlarge`, emr-spark-8.1.0, Spark 4.1.1,
  idle auto-termination **3 h**). No `maximizeResourceAllocation` config.
- Laptop network drops connections to AWS endpoints intermittently; the laptop is no longer adding steps.

### Steps run on this cluster
| Step | Outcome |
|---|---|
| copy 100 GB (`copy --target-gb 100 --extend`) | first try FAILED (EMR role could not write to bucket); retry **COMPLETED**: raw is now 264 files, 100.4 GB |
| permission check (write/read/delete in raw/ and results/) | COMPLETED |
| replay probe (1 match) | v1 FAILED (Python 3.9; then bz2 assumption); v2 COMPLETED (API listing); v3 COMPLETED (real schema) |
| test pipeline, one file (`part-145`) | several FAILED (sklearn in wrong Python; Spark needs Py≥3.10; driver killed exit 143 = memory) → **v4 COMPLETED** in 25 min → `results/test` |
| install xgboost into driver Python | COMPLETED |
| `6 test xgb (one file)` → `results/test_xgb` | **RUNNING** at handoff (started 01:34 +08). Check it first: `aws emr list-steps --cluster-id j-01911383HV1RYDEX467M` |

### Permissions fixed tonight
- Bucket policy (bucket is owned by another account): added full `s3:*` for the IAM user and for the
  whole account's principals; the EMR instance role `AmazonEMR-InstanceProfile-…` got `AmazonS3FullAccess`.
- IAM group got `AmazonEMRFullAccessPolicy_v2` (AddJobFlowSteps etc.).

## 2. How code reaches the cluster
- Upload ONE archive: `tar --exclude=__pycache__ -czf code.tgz deadlock_playstyle scripts docs/raw_file_list.json`
  → `aws s3 cp code.tgz s3://<bucket>/code/code.tgz --endpoint-url https://s3.amazonaws.com`
  (the regional endpoint was flaky from the laptop). Also upload `scripts/emr_step.sh` itself.
- `emr_step.sh` copies `s3://<bucket>/code/`, then **unpacks `code.tgz` over the loose files**.
- Step form: `command-runner.jar` with
  `bash -c "aws s3 cp s3://<bucket>/code/scripts/emr_step.sh /home/hadoop/emr_step.sh && RESULTS_NAME=... INPUT_PREFIX=... bash /home/hadoop/emr_step.sh pipeline <args>"`.
  (After the merge the teammate's form adds the bucket as the first argument.)
- Env vars: `RESULTS_NAME` (default full), `INPUT_PREFIX` (default raw/match_player/), `EARLY_TICK_S` (360),
  `EARLY_EVENT_S` (480). Stages: `copy`, `pipeline`, `probe`, `replays`.

## 3. Cluster gotchas found tonight
- **Spark's driver Python is 3.11** (from `/etc/spark/conf/spark-env.sh`); system `python3` is 3.9 and
  PySpark 4.1 fails on 3.9. `emr_step.sh` reads the interpreter from `spark-env.sh` and pip-installs
  pandas, pyarrow, scikit-learn, xgboost into it. Do not export `PYSPARK_PYTHON=python3`.
- **Driver memory**: the primary is 16 GB; thousands of small clustering jobs filled it (exit 143).
  Fix: `spark.ui.retainedJobs/Stages=100`, `retainedTasks=2000`, `sql.ui.retainedExecutions=50` in
  `run_pipeline.build_spark`, and `--driver-memory 6g`. `emr_step.sh` logs `[mem HH:MM] used/free/available`
  every minute in the step's stdout. v4 test peaked at ~13.3 GB used / ~2 GB available (with 8g driver).
- Executors have no extra Python packages; keep Python-only work on the driver.
- Step logs land in `s3://aws-logs-<account>-us-east-1/elasticmapreduce/<cluster>/steps/<step>/` every ~5 min.

## 4. Models (Q3)
- Learners: Spark logistic regression + **XGBoost trained on the driver** (`predict.py`).
  XGBoost train capped at **250k** matches (`--xgb-max-train`), 15% validation hold-out,
  grid max_depth {4,6} × min_child_weight {1,5}, lr 0.05, early stopping 50, refit with 1.1× best rounds.
  Logistic: TrainValidationSplit on a 200k-match sample (`--tune-rows`), regParam {1e-4..1e-1}, refit on full train.
  Falls back to Spark GBT if xgboost is missing. Models A–D (+E = team shared-archetype mix).
- Run flags: `--tune --permute` (and `--split time` for the time split).

## 5. Replays (D6/D7)
- Valve replay URLs (`http://replay<cluster>.valve.net/1422450/<match>_<salt>.dem.bz2`) return
  **Zstandard** data (magic `28 b5 2f fd`), ~280 MB each, 366 MB decompressed; `fetch_replays.unpack_replay` detects format.
- Salts: data lake table `match_salts` (2 snapshot Parquet files, ~356 MB each); read only overlapping row groups.
- Parser: PyPI `boon-deadlock` 0.19 (Python ≥3.11). `demo.load("player_ticks")` fills the object, read
  `demo.player_ticks` (tick, steam_id, hero_id, x, y, z, lifestate, …, every tick); `demo.players`
  (steam_id, hero_id, team_num 2/3, start_lane); `kills` (tick, victim/attacker hero ids, no positions);
  time = (tick − game_start_tick) / tick_rate.
- Output schema (1 Hz): positions `match_id, hero_id, team, start_lane, game_time_s, x, y, alive`;
  deaths `match_id, hero_id, team, game_time_s, x, y, attacker_hero_id`. **Join to archetypes on
  (match_id, hero_id)**. Player names and Steam IDs are dropped and never written.
- Runner: `emr_step.sh replays` → `scripts/run_replays.py --assignments s3://<bucket>/results/full/assignments
  --n 300 --workers 3 --s3-out s3://<bucket>/results/full/replays --yes-i-approved` (owner approved option
  "300 matches on EMR"; run it after the full pipeline so it uses the new assignments).
- Then locally: `verify_location.py` (corridors from replay `start_lane`, dead time excluded) and
  `make_movement_viz.py` (full D7 trails/occupancy; deaths-only fig16 already in `figures/`).

## 6. Results so far (smoke tests only — do not report)
- Q1 existence tests on the OLD 60 GB ranked sample (`scripts/pooled_analysis.py`): pooled k=2,
  silhouette 0.156 > null p95 (Gaussian 0.125, permutation 0.084, copula 0.147), half-sample ARI 0.97,
  GMM ARI 0.003, HDBSCAN finds no clusters, PC1 21.5% → verdict **continuum** (preliminary).
- One-file EMR test (`results/test`, 11 heroes): funnel keeps 103,704 rows (23,052 ranked, 80,652 unranked);
  fight-score coefficient 0.159 → 0.039 after adding the soul lead; pooled k=2 (silhouette 0.28,
  stability 0.93), ranked-only refit ARI 0.89; paired AUC C−A = +0.057 [0.017, 0.096]. Smoke-test numbers only.

## 7. Remaining queue (approval gates in bold)
Items 1 to 7 are DONE (2026-12-07 Jojie session); only item 8 and the owner items above remain.
1. [done] Check `6 test xgb (one file)`; fix if it failed.
2. [done] Merge `handoff-2026-12-07` into `main` (section 0), re-upload `code.tgz`.
3. [done] **Full 6:00 run** → `results/full` (`--tune --permute`; consider `--hero-threads 4` and watching `[mem]`).
4. [done] **9:00 sensitivity run** → `RESULTS_NAME=w540 EARLY_TICK_S=540 EARLY_EVENT_S=540 … --skip-profile`.
5. [done] **Replay run, 300 matches** (after step 3).
6. [done] Sync results (exclude assignments), rerun `pooled_analysis.py` (with time stability), `verify_location.py`,
   `make_movement_viz.py`.
7. [done] Fill every `⟨TBD⟩` in the report from real outputs; confirm clustering input ≥ 50 GB
   (kept rows ÷ raw rows × raw bytes); re-export `main.html`; README numbers/checklist.
8. **Terminate the cluster**; report total cluster hours.

## 8. Open questions for the owner
- Anonymity ruling from the professor (bucket name contains a username; teammate already parameterized it).
- Should per-hero k also go to 8 (now 2–6)?
- Known patch dates in Nov 2026 (no patch field in the data; using `match_day` for a time split)?
- Figure numbering: renumber to reading order? Re-capture the S3 listing screenshot (fig01 shows 162 files).
