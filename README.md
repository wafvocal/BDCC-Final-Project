# Fighting for Souls: Early-Game Playstyle Archetypes and Win Prediction in Ranked *Deadlock*

Clustering each hero's early-game playstyles and testing whether they predict ranked match results, with Apache Spark on Amazon EMR. BDCC final project.

## Question

Within the same hero, does a player's early-game playstyle predict winning a ranked *Deadlock* match beyond hero choice, rank and the team's 6:00 soul lead? Three steps:

1. Do distinct early-game archetypes exist within each hero, and what do they look like?
2. Does each archetype win more or less often than its own hero's average player?
3. Do archetypes improve a match-outcome model that already knows the heroes, bans, ranks and the 6:00 soul lead?

## Findings

- 42 of the 44 heroes split into a Laner and a Fighter archetype, but the split is a continuum rather than separate types (only marginally more distinct than cuts of cluster-free data).
- Fighter archetypes win 3.8 percentage points more often than their hero's average player and Laners 2.2 points less, at every rank; the gap tracks early souls per minute (r = 0.98) more closely than fighting (r = 0.95).
- Archetypes raise test AUC by 0.031 over heroes, bans and ranks, but by only 0.0008 once the 6:00 soul lead is known: playstyle's link to winning is largely shared with the early economy.

## Data

- **Source:** Deadlock API public data lake, `match_player` table ([data.deadlock-api.com](https://data.deadlock-api.com); table listing at [deadlock-api.com/data-dumps](https://deadlock-api.com/data-dumps)).
- **Full table:** 2,239 Parquet files, 595.2M player-match rows, 847.6 GB (manifest v1908, 2026-11-30; the proposal quoted v1801: 2,106 files, 745 GB).
- **Our raw data:** 264 base files, 100.4 GB, 65,408,929 player rows, matches from 2026-11-06 to 2026-11-30 (manifest v2060), in `s3://<bucket>/raw/match_player/` (private, us-east-1). `scripts/copy_to_s3.py` copied them, and `docs/raw_file_list.json` lists every file.
- **What we analyze:**
  - Clustering: ranked and unranked Normal-mode matches, after the quality filters in `prepare.filter_funnel`.
  - Win and pick rates by rank tier, the fight-score control and the outcome models: ranked matches only.
  - Filtered size: ⟨TBD after the run⟩.
- **One row:** one player in one match, with hero, rank, outcome, per-tick stat arrays (net worth, damage, healing, farming), item purchases, objectives and death positions.
- Clustering uses only the first ~8 minutes of each match, so the outcome can't leak into the archetypes. Stat ticks are 3 minutes apart early on, so in practice that means the 6:00 snapshot plus exact item and death times.

**Data never goes in this repo.** It stays in S3, and `.gitignore` blocks Parquet, CSV and other data files. A 248 MB sample file for quick looks sits in `data/sample/` on Jojie (also ignored).

## Pipeline

1. **Ingest** (`scripts/copy_to_s3.py`, run as an EMR step): copy the newest base files (100 GB target) from the data lake into S3. From Jojie this ran at about 3 MB/s; inside AWS it is much faster.
2. **Spark job** (`scripts/run_pipeline.py`, which uses the `deadlock_playstyle` package), one EMR step over all 100 GB:
   1. profile every column (nulls, empty arrays, ranges, distinct values) and count the values of the categorical ones;
   2. filter to complete Normal-mode matches, ranked and unranked (`prepare.filter_funnel`, every step logged with row and match counts);
   3. build early-game features per player from the 6:00 stats snapshot and items and deaths up to 8:00 (`features.py`);
   4. cluster each hero's players with K-means, choosing k (2 to 6) by silhouette and half-sample stability, with a Gaussian mixture as a check (`archetypes.py`);
   5. compute win and pick rates per hero, archetype and rank tier with Wilson 95% intervals, gaps with match-clustered SEs, and the fight-score control and deciles (`outcomes.py`, `cluster_se.py`);
   6. pool the archetypes across heroes: features standardized within each hero, one K-means fit, with its own null checks (`pooled.py`);
   7. record death positions of the most-played heroes by archetype;
   8. fit match-outcome models A to D (logistic regression and gradient-boosted trees), plus E with the shared archetypes if present, on ranked matches; paired bootstrap comparisons against A, calibration and optional permutation importance (`predict.py`, `model_eval.py`).
3. **Report** (`main.ipynb`, on Jojie): reads the results from S3, adds bootstrap intervals, UMAP + HDBSCAN and SHAP, and draws every figure and table (`deadlock_playstyle/figures.py`, `tables.py` and `summaries.py`).

## Layout

```text
main.ipynb                  the technical report (run on Jojie; main.html is its export)
deadlock_playstyle/         the pipeline package, one module per stage, plus the report modules (figures, tables, summaries)
scripts/run_pipeline.py     the Spark job (local mode on Jojie for tests, or on EMR)
scripts/emr_step.sh         runs the copy, pipeline or probe stage as an EMR step
scripts/                    the other helper scripts (see scripts/README.md)
notebooks/00_data_peek.ipynb  first look at one raw file
figures/                    figures exported by main.ipynb (see figures/README.md)
docs/proposal.pdf           the submitted proposal
docs/raw_file_list.json     the exact raw files in S3 (keys, sizes, rows, dates)
docs/screenshots/           the S3 listing and EMR Instances-tab screenshots
```

## Running on EMR

Cluster: `bdcc-final-project` (emr-spark-8.1.0), 1 primary + 15 core m5.xlarge (16 GiB each), with idle auto-termination. Its instance role has the inline policy `bdcc-final-project-bucket-rw` (read and write on this bucket only).

**Code upload.** Pack the code into one archive and upload it. `emr_step.sh` unpacks it over the loose files:

```bash
tar czf code.tgz deadlock_playstyle/ scripts/ docs/raw_file_list.json
aws s3 cp code.tgz s3://<bucket>/code/code.tgz
```

(On a flaky network, `--endpoint-url https://s3.amazonaws.com` helped.)

**Steps.** Add *Custom JAR* steps with JAR `command-runner.jar` and the arguments below. `emr_step.sh` takes the bucket first, then the stage (`copy`, `pipeline` or `probe`), and passes the rest on to the script. Set environment variables inline, before `bash`:

- Copy the raw files (skips files already in S3; `--extend` adds files to the saved list):
  `bash -c "aws s3 cp s3://<bucket>/code/scripts/emr_step.sh /home/hadoop/emr_step.sh && bash /home/hadoop/emr_step.sh s3://<bucket> copy --target-gb 100 --extend"`
- Test the pipeline on one part folder: `bash -c "aws s3 cp s3://<bucket>/code/scripts/emr_step.sh /home/hadoop/emr_step.sh && INPUT_PREFIX=raw/match_player/part-146/ RESULTS_NAME=test146 bash /home/hadoop/emr_step.sh s3://<bucket> pipeline"`.
- Full 6:00 run: `bash -c "aws s3 cp s3://<bucket>/code/scripts/emr_step.sh /home/hadoop/emr_step.sh && bash /home/hadoop/emr_step.sh s3://<bucket> pipeline"` (defaults: `RESULTS_NAME=full`, stats at 360 s, events at 480 s).
- 9:00 sensitivity run: `bash -c "aws s3 cp s3://<bucket>/code/scripts/emr_step.sh /home/hadoop/emr_step.sh && RESULTS_NAME=w540 EARLY_TICK_S=540 EARLY_EVENT_S=540 bash /home/hadoop/emr_step.sh s3://<bucket> pipeline --skip-profile"`.

Step logs go to `s3://aws-logs-<account-id>-us-east-1/elasticmapreduce/<cluster-id>/steps/`. Results land in `s3://<bucket>/results/<RESULTS_NAME>/`.

Environment variables read by `emr_step.sh`: `RESULTS_NAME` (default `full`), `INPUT_PREFIX` (default `raw/match_player/`), `EARLY_TICK_S` (default 360, the stats snapshot) and `EARLY_EVENT_S` (default 480, the items and deaths cutoff).

**Pipeline flags** (`scripts/run_pipeline.py`):

- `--skip-profile`: skip the full-scan column profile (tests and re-runs).
- `--skip-pooled`: skip the shared (pooled) archetypes.
- `--pooled-k-max` (default 8) and `--pooled-selection-rows` (default 200000): pooled k search.
- `--tune`: tune the model settings by CV on the train split.
- `--split random|time`: random split (default) or a time-based split (later days as the test set).
- `--cv-parallelism`: CV folds run in parallel.
- `--permute`: grouped permutation importance for models B and D.
- Also: `--min-hero-rows`, `--selection-rows`, `--k-max`, `--hero-threads`, `--gbt-iterations`.

**Outputs.** Under `results/<RESULTS_NAME>/`: `hero_summary`, `k_selection`, `archetype_profiles`, `cluster_sample`, `archetype_rates`, `archetype_rates_unranked`, `archetype_gaps_cluster`, `tier_rates`, `lane_mix`, `fight_control`, `fight_deciles`, `pooled_k_table`, `pooled_profiles`, `pooled_per_hero_mix`, `shared_archetype_gaps`, `pooled_ranked_agreement`, `death_sample`, `model_metrics`, `model_importances`, `model_coefficients`, `model_predictions`, `model_predictions_long`, `model_paired_gbt`, `model_paired_logistic`, `model_calibration`, `model_permutation` (with `--permute`), `feature_groups`, `models/`, `test_sample`, `train_sample`, and `run_log`.

## Running it again

1. On Jojie, from the repo root: `python scripts/fetch_assets.py`, then
   `aws s3 cp data/assets s3://<bucket>/assets --recursive`, then the code archive from *Running on EMR* above.
2. Clone the `bdcc-final-project` EMR cluster as described above (emr-spark-8.1.0, 1 primary + 15 core m5.xlarge). Its instance role has the inline policy `bdcc-final-project-bucket-rw` (read and write on this bucket only).
3. Add *Custom JAR* steps with JAR `command-runner.jar` and the arguments from *Running on EMR*: `copy` (skips files already in S3), then `pipeline`. Step logs go to `s3://aws-logs-<account-id>-us-east-1/elasticmapreduce/<cluster-id>/steps/`.
4. Open `main.ipynb` on Jojie and run all cells; the first cell copies `results/full` and, if missing, the asset lists from S3 into `data/`. `<bucket>` stands for the team's S3 bucket. Its name is shared within the team rather than written in the repository, because it contains a username and the submission must be anonymous.

Groupmates: the bucket lets your own AWS account read `results/`, `code/` and `assets/`. Run `aws configure` with your own keys on Jojie once, then step 4 works as is.

**Testing locally.** On Jojie, run the job on the sample file:
`python scripts/run_pipeline.py --input data/sample --assets data/assets --output data/results_test --local --min-hero-rows 150 --selection-rows 3000 --k-max 5 --gbt-iterations 10`
(about 15 minutes; `REPORT_RESULTS=data/results_test` points the notebook at it).

On Windows, local Spark needs a JRE (set `JAVA_HOME`) and cannot write Parquet without `winutils`. Use `spark.sql.shuffle.partitions=4` for local runs; it is currently hard-coded to 16 in `build_spark` (`scripts/run_pipeline.py`), so change it there.

## Submission checklist

Done = `[x]`, to do = `[ ]`.

**Compliance** (rubric, weighted ×3; each missed item drops the score a level):

- [ ] At least 50 GB of raw data actually read and processed: 100.4 GB (264 files) is staged in S3; the full run on it is still to do
- [x] Descriptive and predictive analytics with Apache Spark and machine learning
- [x] Every EMR node, primary included, has at most 16 GB RAM: 1 primary + 15 core m5.xlarge (16 GiB each)
- [ ] Screenshot of `aws s3 ls --human-readable --summarize --recursive` on the raw input data: `docs/screenshots/raw_data_listing.png` predates the 264-file listing, retake it (no `--no-sign-request` because the bucket is private)
- [ ] Screenshot of the **Instances** tab of the EMR cluster detail page: `docs/screenshots/emr_instances_tab.png` predates the 15-core cluster, retake it
- [x] All relevant files included, except data files (code, `main.ipynb`, `main.html`, figures, screenshots; data stays in S3)
- [x] Anonymity: no names in the report, its outputs or the repository; the S3 bucket name (which contains a username) is replaced by `<bucket>` everywhere, including the Figure 1 screenshot. Still confirm with the prof whether the private bucket itself is a concern.

**Report** (items the rubric checks explicitly):

- [ ] `main.ipynb` re-run on the new results: its numbers, figures and section text still reflect the earlier 60 GB ranked-only run
- [x] Problem stated as a single clear sentence or question in the introduction, with an explicit motivation (Sections 1.2 and 1.3)
- [x] Data source: what the dataset is and how the Deadlock API collects it (Section 2.1)
- [x] Methodology overview with a pipeline diagram (Section 3.1, Figure 2)
- [x] Every filtering step justified, with the number and % of rows left after it (Sections 3.4 and 5, Table 10)
- [x] Nulls: find out why they exist before dropping or imputing (Section 4.2)
- [x] Design choices justified (ranked only, 8-minute window, k, instance type), with alternatives tried (Sections 3.2 to 3.8; GMM and UMAP + HDBSCAN as clustering alternatives, logistic regression and boosted trees as model alternatives)
- [x] Every figure and table labeled, with a self-contained caption, and referred to in the text
- [x] Conclusion answers all three questions; limitations and future work explained in detail (Sections 8 and 9)
- [x] APA references with in-text citations (Section 10)

**Code:** PEP8, a docstring on every function, one-line comments on non-obvious steps, clear variable names.

## Working on Jojie

First time (the repo owner adds you as a collaborator first; accept the email invite):

```bash
cd ~/bdcc-bsdsba2028
git clone https://github.com/yooying/BDCC-Final-Project.git
```

The repo is private, so git asks for your GitHub username and a **personal access token** (classic, `repo` scope) as the password, not your GitHub password. Run `git config --global credential.helper store` once so you only enter it once (it saves the token as plain text in your Jojie home).

Every session:

```bash
cd ~/bdcc-bsdsba2028/BDCC-Final-Project
git pull                       # always first
# work, then save the notebook (Ctrl+S)
git add .
git status                     # check: no data files, no checkpoints
git commit -m "what you did"
git push
```

- **One owner per notebook.** Two people editing the same `.ipynb` is what causes merge conflicts. Claim notebooks in the table in `notebooks/README.md`.
- If `git status` lists data files, stop and check `.gitignore` before committing.
- Never commit AWS keys, `.pem` files or GitHub tokens. If one gets pushed, revoke it right away.
