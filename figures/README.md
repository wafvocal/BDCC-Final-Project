# Figures

PNG exports of the report's figures, written by `main.ipynb` (`figNN_name.png`, numbered as in the report, in reading order). Regenerate them by running the notebook; they hold no raw data.

| Report figure | File | Written by |
|---|---|---|
| 1 | `fig01_raw_listing.png` | screenshot of the S3 listing (also `docs/screenshots/raw_data_listing.png`) |
| 2 | `fig02_pipeline.png` | notebook |
| 3 | `fig03_emr_instances.png` | screenshot of the EMR instances tab (also `docs/screenshots/emr_instances_tab.png`) |
| 4 | `fig04_funnel.png` | notebook |
| 5 | `fig05_overview.png` | notebook |
| 6 | `fig06_k_selection.png` | notebook |
| 7 | `fig07_radar.png` | notebook |
| 8 | `fig08_umap.png` | notebook |
| 9 | `fig09_pooled_null.png` | `scripts/pooled_analysis.py --figures` |
| 10 | `fig10_pooled_pca.png` | `scripts/pooled_analysis.py --figures` |
| 11 | `fig11_gaps.png` | notebook |
| 12 | `fig12_fight_gap.png` | notebook |
| 13 | `fig13_tiers.png` | notebook |
| 14 | `fig14_deciles.png` | notebook |
| 15 | `fig15_deaths.png` | notebook |
| 16 | `fig16_deaths_windows.png`, `fig16_deaths_pooled.png`, `fig16_deaths_anim.mp4` | `scripts/make_movement_viz.py --deaths` |
| 17 | `fig17_models.png` | notebook |
| 18 | `fig18_calibration.png` | notebook |
| 19 | `fig19_importances.png` | notebook |
| 20 | `fig20_shap.png` | notebook |
| 21 | `fig21_trails.png`, `fig21_occupancy.png` (to come) | `scripts/make_movement_viz.py --positions` |
| 22 | `fig22_location.png` (to come) | notebook |

The pooled-analysis script still writes the old names `fig17_pooled_null.png` and `fig18_pooled_pca.png`, and the movement script writes `fig16_*` names; copy or rename its output to the names above.
