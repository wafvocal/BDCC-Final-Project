r"""Run the whole Spark pipeline and save its results.

Reads the raw match_player Parquet files, profiles them, counts nulls,
filters to complete ranked matches, builds early-game features, clusters
each hero's players into archetypes, computes win and pick rates, and fits
the match-outcome models. Small result tables are saved as JSON and larger
samples as Parquet under --output, which can be a local folder or S3.

On EMR, from a copy of the repo on the primary node (no Python code runs
on the executors, so the package only needs to be on the primary):
    spark-submit --deploy-mode client --driver-memory 8g \
        scripts/run_pipeline.py \
        --input s3://<bucket>/raw/match_player/ \
        --assets s3://<bucket>/assets \
        --output s3://<bucket>/results/full

Quick local test on Jojie (one sample file, small settings):
    python scripts/run_pipeline.py --input data/sample --assets data/assets \
        --output data/results_test --local --min-hero-rows 150 \
        --selection-rows 2000 --k-max 4 --gbt-iterations 5
"""
import argparse
import json
import subprocess
import tempfile
import sys
import time
from pathlib import Path

import pandas as pd
from pyspark import StorageLevel
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from deadlock_playstyle import (archetypes, assets, config,  # noqa: E402
                                features, model_eval, outcomes, pooled,
                                predict, prepare)

LOG = []
START = time.time()
DEATH_HEROES = 4  # most-played heroes whose deaths are exported for maps
DEATHS_PER_ARCHETYPE = 20000
SHAP_MATCHES = 20000  # test matches exported for SHAP (test_sample)
TRAIN_SAMPLE_MATCHES = 40000  # training matches exported (train_sample)


def log(message):
    """Print a line with the elapsed time and keep it for run_log.json."""
    line = f"[{(time.time() - START) / 60:6.1f} min] {message}"
    LOG.append(line)
    print(line, flush=True)


def save_json(spark, obj, path):
    """Save a pandas DataFrame, dict or list as one JSON text file."""
    if hasattr(obj, "to_json"):
        text = obj.to_json(orient="records", date_format="iso")
    else:
        text = json.dumps(obj, default=str)
    (spark.createDataFrame([(text,)], ["value"]).coalesce(1)
     .write.mode("overwrite").text(path))


def parse_args():
    """Command-line options."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", required=True,
                        help="folder or S3 prefix of raw Parquet files")
    parser.add_argument("--assets", required=True,
                        help="folder or S3 prefix with the asset JSON")
    parser.add_argument("--output", required=True,
                        help="folder or S3 prefix for the results")
    parser.add_argument("--local", action="store_true",
                        help="run Spark in local mode (for testing on Jojie)")
    parser.add_argument("--driver-memory", default="16g",
                        help="driver memory in local mode (default 16g)")
    parser.add_argument("--shuffle-partitions", type=int, default=16,
                        help="shuffle partitions in local mode (4 for tiny "
                             "tests)")
    parser.add_argument("--skip-profile", action="store_true",
                        help="skip the full-scan column profile (testing)")
    parser.add_argument("--min-hero-rows", type=int,
                        default=config.MIN_HERO_ROWS)
    parser.add_argument("--selection-rows", type=int,
                        default=config.SELECTION_ROWS)
    parser.add_argument("--k-max", type=int, default=max(config.K_RANGE))
    parser.add_argument("--hero-threads", type=int,
                        default=config.HERO_THREADS)
    parser.add_argument("--gbt-iterations", type=int, default=40)
    parser.add_argument("--tune", action="store_true",
                        help="tune model settings by CV on the train split")
    parser.add_argument("--split", choices=["random", "time"],
                        default="random",
                        help="random or time-based (later days) test set")
    parser.add_argument("--cv-parallelism", type=int, default=1)
    parser.add_argument("--tune-rows", type=int, default=200000,
                        help="train matches sampled for tuning")
    parser.add_argument("--xgb-max-train", type=int, default=250000,
                        help="cap on train matches for XGBoost (driver "
                             "memory)")
    parser.add_argument("--permute", action="store_true",
                        help="grouped permutation importance (B and D)")
    parser.add_argument("--no-spark-permute", action="store_true",
                        help="with --permute, permute only the XGBoost "
                        "models (the Spark permutation is heavy on the "
                        "driver)")
    parser.add_argument("--models-only", action="store_true",
                        help="rebuild the features, reuse the archetype "
                        "assignments already in --output, and run only "
                        "the outcome models (resume after a failed run)")
    parser.add_argument("--skip-pooled", action="store_true",
                        help="skip the shared (pooled) archetypes")
    parser.add_argument("--pooled-k-max", type=int, default=8)
    parser.add_argument("--pooled-selection-rows", type=int,
                        default=200000)
    return parser.parse_args()


def build_spark(local, driver_memory, shuffle_partitions=16):
    """Spark session; local mode uses every core of the machine."""
    builder = (SparkSession.builder.appName("deadlock-playstyle")
               .config("spark.sql.session.timeZone", "UTC")
               .config("spark.ui.showConsoleProgress", "false")
               # Arrow speeds up pandas conversions; Spark falls back
               # without it if pyarrow is missing
               .config("spark.sql.execution.arrow.pyspark.enabled", "true")
               # The clustering runs thousands of small jobs; by default
               # the driver keeps history for all of them, which filled
               # the 16 GB primary node and got the step killed
               .config("spark.ui.retainedJobs", "100")
               .config("spark.ui.retainedStages", "100")
               .config("spark.ui.retainedTasks", "2000")
               .config("spark.sql.ui.retainedExecutions", "50")
               .config("spark.ui.dagGraph.retainedRootRDDs", "100"))
    if local:
        builder = (builder.master("local[*]")
                   .config("spark.driver.memory", driver_memory)
                   .config("spark.sql.shuffle.partitions",
                           str(shuffle_partitions)))
    return builder.getOrCreate()


def profile_stage(spark, raw, args):
    """Raw-data size, overview, column profile and category counts."""
    size, files = prepare.input_size(spark, args.input)
    overall, modes = prepare.profile_raw(raw)
    overall.update({"bytes": size, "files": files,
                    "columns": len(raw.columns)})
    log(f"raw: {files} files, {size / 1e9:.1f} GB, {overall['rows']:,} "
        f"rows, {overall['matches']:,} matches, {len(raw.columns)} columns")
    save_json(spark, overall, f"{args.output}/raw_profile")
    save_json(spark, modes, f"{args.output}/raw_modes")
    if not args.skip_profile:
        columns = prepare.column_profile(raw)
        save_json(spark, columns, f"{args.output}/raw_columns")
        save_json(spark, prepare.category_counts(raw, columns),
                  f"{args.output}/raw_categories")
        log(f"column profile: {int((columns['nulls'] > 0).sum())} of "
            f"{len(columns)} columns have nulls")


def prepare_stage(spark, raw, args):
    """Player features for ranked matches and the filtering funnel."""
    shop = assets.shop_items(assets.read_asset(spark, args.assets, "items"))
    players = (features.build_players(raw, shop)
               .persist(StorageLevel.MEMORY_AND_DISK))
    kept, funnel = prepare.filter_funnel(players)
    kept = kept.persist(StorageLevel.MEMORY_AND_DISK)
    log("funnel: " + "; ".join(f"{r.step}: {r.rows:,} rows"
                               for r in funnel.itertuples()))
    save_json(spark, funnel, f"{args.output}/funnel")
    used = kept.select(*config.FEATURES, "rank_flat", "net_worth_early",
                       "average_badge")
    save_json(spark, prepare.column_profile(used),
              f"{args.output}/filtered_columns")
    summary = used.summary("count", "mean", "stddev", "min", "25%", "50%",
                           "75%", "max").toPandas()
    save_json(spark, summary, f"{args.output}/feature_summary")
    players.unpersist()
    return kept


def describe_stage(spark, kept, args):
    """Hero win and pick rates and match-level tables for the kept data."""
    # Hero rates use ranked matches, like every other outcome table
    save_json(spark, outcomes.hero_rates(ranked_only(kept)).toPandas(),
              f"{args.output}/hero_rates")
    overview = outcomes.match_overview(kept).persist(
        StorageLevel.MEMORY_AND_DISK)
    for name, table in outcomes.match_tables(overview).items():
        save_json(spark, table.toPandas(), f"{args.output}/{name}")
    overview.unpersist()
    log("saved hero rates and match tables")


def archetype_stage(spark, kept, args):
    """Per-hero archetypes and their profiles."""
    summary, k_tables, profiles, samples, assignments = (
        archetypes.fit_all_heroes(
            kept, args.output, min_rows=args.min_hero_rows,
            k_range=range(min(config.K_RANGE), args.k_max + 1),
            selection_rows=args.selection_rows,
            threads=args.hero_threads, log=log))
    save_json(spark, summary, f"{args.output}/hero_summary")
    save_json(spark, k_tables, f"{args.output}/k_selection")
    save_json(spark, profiles, f"{args.output}/archetype_profiles")
    (spark.createDataFrame(samples).coalesce(1).write.mode("overwrite")
     .parquet(f"{args.output}/cluster_sample"))
    return kept.join(assignments, ["match_id", "player_slot", "hero_id"],
                     "left").persist(StorageLevel.MEMORY_AND_DISK)


def saved_labels(spark, kept, args):
    """Join the archetypes a previous run saved in ``--output`` to ``kept``.

    Returns the labeled players and the shared (pooled) assignments, or
    None for the latter if they were skipped or are missing.
    """
    assignments = spark.read.parquet(f"{args.output}/assignments")
    labeled = kept.join(assignments, ["match_id", "player_slot", "hero_id"],
                        "left").persist(StorageLevel.MEMORY_AND_DISK)
    shared = None
    if not args.skip_pooled:
        shared = spark.read.parquet(f"{args.output}/pooled_assignments")
    log("reused saved archetype assignments")
    return labeled, shared


def save_booster(booster, path):
    """Save an XGBoost booster (trained on the driver) as JSON at ``path``.

    Local paths are written directly; S3 paths go through a temporary file
    and the AWS CLI, which is on the EMR primary node.
    """
    if not path.startswith("s3://"):
        Path(path).mkdir(parents=True, exist_ok=True)
        booster.save_model(str(Path(path) / "model.json"))
        return
    with tempfile.TemporaryDirectory() as tmp:
        local = str(Path(tmp) / "model.json")
        booster.save_model(local)
        subprocess.run(["aws", "s3", "cp", local, f"{path}/model.json",
                        "--only-show-errors"], check=True)


def ranked_only(frame):
    """Rows from ranked matches (all rows if there is no ``ranked`` flag)."""
    if "ranked" in frame.columns:
        return frame.filter(F.col("ranked"))
    return frame


def outcome_stage(spark, labeled, args):
    """Win and pick rates per archetype, gaps with match-clustered CIs.

    Ranked matches give the main results; unranked ones are a robustness
    check (``archetype_rates_unranked`` and the ``ranked`` column of the
    clustered gaps). Rank tiers and the fight-score control are ranked only.
    """
    ranked = ranked_only(labeled)
    save_json(spark, outcomes.archetype_rates(ranked).toPandas(),
              f"{args.output}/archetype_rates")
    if "ranked" in labeled.columns:
        save_json(spark, outcomes.archetype_rates(
            labeled.filter(~F.col("ranked"))).toPandas(),
            f"{args.output}/archetype_rates_unranked")
    by = "ranked" if "ranked" in labeled.columns else None
    gaps = outcomes.gap_with_cluster_se(labeled, "archetype", by=by)
    save_json(spark, outcomes.add_fdr(gaps.toPandas()),
              f"{args.output}/archetype_gaps_cluster")
    save_json(spark, outcomes.tier_rates(ranked).toPandas(),
              f"{args.output}/tier_rates")
    save_json(spark, outcomes.lane_mix(labeled).toPandas(),
              f"{args.output}/lane_mix")
    save_json(spark, outcomes.fight_score_control(ranked),
              f"{args.output}/fight_control")
    save_json(spark, outcomes.fight_deciles(ranked).toPandas(),
              f"{args.output}/fight_deciles")
    log("saved win and pick rates, clustered gaps and fight control")


def pooled_stage(spark, labeled, args):
    """Shared archetypes across heroes, their gaps and robustness checks.

    Does not change ``labeled``; the shared labels are saved on their own
    and joined here for the gap table. Returns the shared assignments.
    """
    result = pooled.fit_pooled(
        labeled, args.output,
        k_range=range(2, args.pooled_k_max + 1),
        selection_rows=args.pooled_selection_rows, log=log)
    for name in ("k_table", "profiles", "per_hero_mix"):
        save_json(spark, result[name], f"{args.output}/pooled_{name}")
    shared = labeled.join(result["assignments"],
                          ["match_id", "player_slot", "hero_id"])
    by = "ranked" if "ranked" in labeled.columns else None
    gaps = outcomes.gap_with_cluster_se(shared, "shared_archetype", by=by)
    save_json(spark, outcomes.add_fdr(gaps.toPandas()),
              f"{args.output}/shared_archetype_gaps")
    if by:
        ari = pooled.ranked_only_agreement(labeled, result["assignments"],
                                           result["k"])
        save_json(spark, {"k": result["k"], "ranked_only_ari": ari},
                  f"{args.output}/pooled_ranked_agreement")
    log(f"shared archetypes: k {result['k']}")
    return result["assignments"]


def death_stage(labeled, args):
    """Death positions of the most-played heroes, by archetype."""
    top = [r["hero_id"] for r in labeled.filter(
        F.col("archetype").isNotNull()).groupBy("hero_id").count()
        .orderBy(F.desc("count")).limit(DEATH_HEROES).collect()]
    deaths = (labeled.filter(F.col("hero_id").isin(top))
              .select("hero_id", "archetype", "won",
                      F.explode(F.arrays_zip("death_t", "death_x",
                                             "death_y")).alias("d"))
              .select("hero_id", "archetype", "won",
                      F.col("d.death_t").alias("t"),
                      F.col("d.death_x").alias("x"),
                      F.col("d.death_y").alias("y")))
    keyed = deaths.withColumn("key", F.concat_ws("_", "hero_id",
                                                 "archetype"))
    fractions = {r["key"]: min(1.0, DEATHS_PER_ARCHETYPE / r["count"])
                 for r in keyed.groupBy("key").count().collect()}
    sample = keyed.sampleBy("key", fractions, seed=config.SEED)
    (sample.drop("key").coalesce(1).write.mode("overwrite")
     .parquet(f"{args.output}/death_sample"))
    log(f"saved death positions for heroes {top}")


def predict_stage(spark, labeled, args):
    """Match-outcome models with and without archetypes."""
    picked = {r["hero_id"] for r in labeled.select("hero_id").distinct()
              .collect()}
    banned = {r["ban"] for r in labeled.select(
        F.explode("banned_hero_ids").alias("ban")).distinct().collect()}
    hero_ids = sorted(picked | banned)
    table = predict.match_table(labeled, hero_ids).persist(
        StorageLevel.MEMORY_AND_DISK)
    result = predict.evaluate_models(
        table, args.gbt_iterations, log=log, tune=args.tune,
        split=args.split, parallelism=args.cv_parallelism,
        permute=args.permute, tune_rows=args.tune_rows,
        xgb_max_train=args.xgb_max_train,
        permute_spark=not args.no_spark_permute)
    for name in ("metrics", "importances", "coefficients", "predictions",
                 "predictions_long"):
        save_json(spark, result[name], f"{args.output}/model_{name}")
    if args.permute:
        save_json(spark, result["permutation"],
                  f"{args.output}/model_permutation")
    # Paired bootstrap AUC differences against model A, same test matches
    long = result["predictions_long"]
    for learner in ("xgb", "gbt", "logistic"):
        names = set(long["model"])
        others = [f"{m}_{learner}" for m in "BCDE"
                  if f"{m}_{learner}" in names]
        if f"A_{learner}" in names and others:
            save_json(spark, model_eval.compare_models(
                long, f"A_{learner}", others),
                f"{args.output}/model_paired_{learner}")
    calibration = [model_eval.calibration_table(long, m)
                   for m in sorted(set(long["model"]))]
    save_json(spark, pd.concat(calibration, ignore_index=True),
              f"{args.output}/model_calibration")
    save_json(spark, {k: len(v) for k, v in result["groups"].items()},
              f"{args.output}/feature_groups")
    for learner_name, model in result["models"].items():
        path = f"{args.output}/models/{learner_name}_full"
        if hasattr(model, "write"):
            model.write().overwrite().save(path)
        else:
            save_booster(model, path)
    for name, rows in [("test", SHAP_MATCHES),
                       ("train", TRAIN_SAMPLE_MATCHES)]:
        frame = result[name]
        fraction = min(1.0, rows / max(frame.count(), 1))
        (frame.sample(fraction=fraction, seed=config.SEED).coalesce(1)
         .write.mode("overwrite").parquet(f"{args.output}/{name}_sample"))
    log("saved model results")


def main():
    """Run every stage in order and save the run log."""
    args = parse_args()
    spark = build_spark(args.local, args.driver_memory,
                        args.shuffle_partitions)
    spark.sparkContext.setLogLevel("WARN")
    log(f"Spark {spark.version}, default parallelism "
        f"{spark.sparkContext.defaultParallelism}")
    # The raw files sit in part-N/ subfolders that are not key=value
    # partitions, so read every Parquet file below the input recursively
    raw = (spark.read.option("recursiveFileLookup", "true")
           .parquet(args.input))
    if args.models_only:
        kept = prepare_stage(spark, raw, args)
        labeled, shared = saved_labels(spark, kept, args)
    else:
        profile_stage(spark, raw, args)
        kept = prepare_stage(spark, raw, args)
        describe_stage(spark, kept, args)
        labeled = archetype_stage(spark, kept, args)
        outcome_stage(spark, labeled, args)
        if not args.skip_pooled:
            shared = pooled_stage(spark, labeled, args)
        death_stage(labeled, args)
    # Outcome models use ranked matches only (rank is a control)
    # Model E (team shared-archetype mix) needs the shared labels
    model_input = ranked_only(labeled)
    if not args.skip_pooled and shared is not None:
        model_input = model_input.join(
            shared.select("match_id", "player_slot", "hero_id",
                          F.col("shared_archetype").cast("string")),
            ["match_id", "player_slot", "hero_id"], "left")
    predict_stage(spark, model_input, args)
    log("done")
    # A resumed run keeps the first run's log and adds its own
    log_name = "run_log_models" if args.models_only else "run_log"
    save_json(spark, {"log": LOG, "args": vars(args),
                      "spark_version": spark.version},
              f"{args.output}/{log_name}")
    spark.stop()


if __name__ == "__main__":
    main()
