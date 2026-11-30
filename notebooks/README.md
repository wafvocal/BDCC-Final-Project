# Notebooks

The analysis runs as one Spark job (`scripts/run_pipeline.py`) instead of one notebook per stage, so the heavy work happens on EMR and every stage reads the same cached data. The report that presents the results is `main.ipynb` at the repo root.

| Notebook | What it is |
|---|---|
| `00_data_peek.ipynb` | First look at one raw file (schema, ranked share, match counts), run on Jojie |
| `../main.ipynb` | The technical report: reads the EMR results from S3 and draws every figure |

If you add a notebook, put your initials in this table first so two people never edit the same file at once, and keep printed outputs short so diffs stay readable.
