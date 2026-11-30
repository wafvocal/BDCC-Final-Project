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
        --input s3://bdcc-kpande-final-bsdsba2028/raw/match_player/ \
        --assets s3://bdcc-kpande-final-bsdsba2028/assets \
        --output s3://bdcc-kpande-final-bsdsba2028/results/full

Quick local test on Jojie (one sample file, small settings):
    python scripts/run_pipeline.py --input data/sample --assets data/assets \
        --output data/results_test --local --min-hero-rows 150 \
        --selection-rows 2000 --k-max 4 --gbt-iterations 5
"""
import argparse
import json
import sys
import time
from pathlib import Path

from pyspark import StorageLevel
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from deadlock_playstyle import (archetypes, assets, config,  # noqa: E402
                                features, outcomes, predict, prepare)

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
    return parser.parse_args()


def build_spark(local, driver_memory):
    """Spark session; local mode uses every core of the machine."""
    builder = (SparkSession.builder.appName("deadlock-playstyle")
               .config("spark.sql.session.timeZone", "UTC")
               .config("spark.ui.showConsoleProgress", "false")
               # Arrow speeds up pandas conversions; Spark falls back
               # without it if pyarrow is missing
               .config("spark.sql.execution.arrow.pyspark.enabled", "true"))
    if local:
        builder = (builder.master("local[*]")
                   .config("spark.driver.memory", driver_memory)
                   .config("spark.sql.shuffle.partitions", "16"))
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
    used = kept.select(*config.FEATURES, "rank_flat", "net_worth_6",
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
    save_json(spark, outcomes.hero_rates(kept).toPandas(),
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


def outcome_stage(spark, labeled, args):
    """Win and pick rates per archetype, overall and by rank tier."""
    save_json(spark, outcomes.archetype_rates(labeled).toPandas(),
              f"{args.output}/archetype_rates")
    save_json(spark, outcomes.tier_rates(labeled).toPandas(),
              f"{args.output}/tier_rates")
    save_json(spark, outcomes.lane_mix(labeled).toPandas(),
              f"{args.output}/lane_mix")
    log("saved win and pick rates")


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
    result = predict.evaluate_models(table, args.gbt_iterations, log=log)
    for name in ("metrics", "importances", "coefficients", "predictions"):
        save_json(spark, result[name], f"{args.output}/model_{name}")
    save_json(spark, {k: len(v) for k, v in result["groups"].items()},
              f"{args.output}/feature_groups")
    for learner_name, model in result["models"].items():
        model.write().overwrite().save(
            f"{args.output}/models/{learner_name}_full")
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
    spark = build_spark(args.local, args.driver_memory)
    spark.sparkContext.setLogLevel("WARN")
    log(f"Spark {spark.version}, default parallelism "
        f"{spark.sparkContext.defaultParallelism}")
    # The raw files sit in part-N/ subfolders that are not key=value
    # partitions, so read every Parquet file below the input recursively
    raw = (spark.read.option("recursiveFileLookup", "true")
           .parquet(args.input))
    profile_stage(spark, raw, args)
    kept = prepare_stage(spark, raw, args)
    describe_stage(spark, kept, args)
    labeled = archetype_stage(spark, kept, args)
    outcome_stage(spark, labeled, args)
    death_stage(labeled, args)
    predict_stage(spark, labeled, args)
    log("done")
    save_json(spark, {"log": LOG, "args": vars(args),
                      "spark_version": spark.version},
              f"{args.output}/run_log")
    spark.stop()


if __name__ == "__main__":
    main()
