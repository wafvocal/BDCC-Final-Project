# Notebooks

Numbered in run order. Put your initials under **Owner** before you start one, so two people never edit the same file at once.

| Notebook | Stage | Owner |
|---|---|---|
| `01_ingest.ipynb` | List and size the raw files in S3 (the copy itself is `scripts/copy_to_s3.py`) | |
| `02_eda.ipynb` | Describe the raw data, nulls, filtering funnel | |
| `03_features.ipynb` | Early-game and map-role features | |
| `04_archetypes.ipynb` | Per-hero K-means; GMM and UMAP + HDBSCAN checks | |
| `05_descriptive.ipynb` | Win and pick rates per archetype, with confidence intervals | |
| `06_predictive.ipynb` | Outcome classifier, with vs. without archetype | |
| `07_visuals.ipynb` | Final charts for the report | |

This split is a starting point; rename or merge stages as the work settles.

Notebooks run in EMR Studio are saved in the Studio's S3 bucket. Copy the latest version into this folder before committing, for example:

```bash
aws s3 cp s3://<studio-bucket>/<workspace-id>/04_archetypes.ipynb notebooks/
```

Keep printed outputs short (no thousand-row tables) so notebooks stay small and diffs stay readable.
