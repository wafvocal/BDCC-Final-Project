# Does Playstyle Win Games?

Clustering player archetypes and predicting match outcomes in *Deadlock*, with Apache Spark on AWS EMR. BDCC final project.

## Questions

1. Do distinct playstyle archetypes exist within each hero, and what do they look like?
2. Do archetypes win at different rates, and does archetype predict the match result beyond hero and rank?
3. Which features (hero, rank, team composition, or playstyle) best predict who wins?

## Data

- **Source:** Deadlock API public data lake, `match_player` table ([data.deadlock-api.com](https://data.deadlock-api.com); table listing at [deadlock-api.com/data-dumps](https://deadlock-api.com/data-dumps)).
- **Full table:** 2,239 Parquet files, 595.2M player-match rows, 847.6 GB (manifest v1908, 2026-11-30; the proposal quoted v1801: 2,106 files, 745 GB).
- **Our raw data:** the newest 162 base files, 60.1 GB, 38.7M player rows, matches from 2026-11-13 to 2026-11-30, in `s3://bdcc-kpande-final-bsdsba2028/raw/match_player/` (private, us-east-1). `scripts/copy_to_s3.py` copied them, and `docs/raw_file_list.json` lists every file.
- **What we analyze:** ranked matches only, about 19% of the rows (see `notebooks/00_data_peek.ipynb`).
- **One row:** one player in one match, with hero, rank, outcome, per-tick stat arrays (net worth, damage, healing, farming), item purchases, objectives and death positions.
- Clustering uses only the first ~8 minutes of each match, so the outcome can't leak into the archetypes. Stat ticks are 3 minutes apart early on, so in practice that means the 6:00 snapshot plus exact item and death times.

**Data never goes in this repo.** It stays in S3, and `.gitignore` blocks Parquet, CSV and other data files. A 248 MB sample file for quick looks sits in `data/sample/` on Jojie (also ignored).

## Pipeline

1. **Ingest:** copy the newest 60 GB of raw files from the data lake to S3 (`scripts/copy_to_s3.py`). Files mix all match modes, so the ranked filter happens in Spark.
2. **Explore:** describe the raw data, check nulls, and log the filtering funnel (ranked only, then any cleaning).
3. **Features:** early-game stats (farming, damage, healing, item timing, deaths) and map-role features (gold share from lane creeps, jungle camps, breakable boxes and urns; average death location).
4. **Archetypes:** per-hero K-means in Spark MLlib, with k chosen by silhouette score and stability across samples. Gaussian mixture (MLlib) and UMAP + HDBSCAN (on a sample) as robustness checks.
5. **Descriptive:** Spark SQL win and pick rates per archetype by rank and hero, with confidence intervals.
6. **Predictive:** Spark MLlib classifier for match outcome from hero, rank, team composition, rank gap, bans and each team's archetype mix, with and without archetype.
7. **Visuals:** archetype radar charts, win rate by archetype, SHAP feature importance, death-location heatmaps.

## Layout

```text
notebooks/              analysis notebooks, numbered in run order (see notebooks/README.md)
scripts/copy_to_s3.py   copies the raw files from the data lake to S3
figures/                exported charts used in the report
docs/proposal.pdf       the submitted proposal
docs/raw_file_list.json the exact raw files in S3 (keys, sizes, rows, dates)
docs/screenshots/       screenshots the submission requires
```

## Submission checklist

**Compliance** (rubric, weighted ×3; each missed item drops the score a level):

- [ ] At least 50 GB of raw data actually read and processed
- [ ] Descriptive and predictive analytics with Apache Spark and machine learning
- [ ] Every EMR node, primary included, has at most 16 GB RAM, e.g. m5.xlarge (4 vCPU, 16 GiB). m5.2xlarge and r5.xlarge (32 GiB) break the rule.
- [ ] Screenshot of `aws s3 ls --no-sign-request --human-readable --summarize --recursive` (or equivalent) on the raw input data
- [ ] Screenshot of the **Instances** tab of the EMR cluster detail page
- [ ] All relevant files included, except data files
- [ ] Anonymity: the rubric lists it under compliance, so confirm with the prof what it covers before putting names anywhere

**Report** (items the rubric checks explicitly):

- [ ] Problem stated as a single clear sentence or question in the introduction, with an explicit motivation
- [ ] Data source: what the dataset is and how the Deadlock API collects it
- [ ] Methodology overview with a pipeline diagram
- [ ] Every filtering step justified, with the number and % of rows left after it
- [ ] Nulls: find out why they exist before dropping or imputing
- [ ] Design choices justified (ranked only, 8-minute window, k, instance type), with alternatives tried
- [ ] Every figure and table labeled, with a self-contained caption, and referred to in the text
- [ ] Conclusion answers all three questions; limitations and future work explained in detail
- [ ] APA references with in-text citations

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
