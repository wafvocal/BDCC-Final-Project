"""Per-hero playstyle archetypes.

For each hero, the early-game features are standardized and clustered with
K-means. The number of archetypes k is chosen from ``config.K_RANGE`` by
silhouette score, among the k values whose clusters come out the same when
fitted on two random halves of the data (adjusted Rand index of at least
``config.STABILITY_MIN``). A Gaussian mixture with the same k is fitted as a
robustness check, and its labels are compared with the K-means labels.
"""
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from pyspark.ml.clustering import GaussianMixture, KMeans
from pyspark.ml.evaluation import ClusteringEvaluator
from pyspark.ml.feature import StandardScaler, VectorAssembler
from pyspark.ml.functions import vector_to_array
from pyspark.sql import functions as F

from . import config

ROW_KEYS = ["match_id", "player_slot"]
SAMPLE_ROWS_PER_HERO = 3000  # rows per hero exported for UMAP + HDBSCAN


def adjusted_rand_index(labels_a, labels_b):
    """Compute the adjusted Rand index of two labelings of the same rows.

    1 means identical groupings (up to renaming), about 0 means no more
    agreement than chance (Hubert & Arabie, 1985).
    """
    _, a = np.unique(np.asarray(labels_a), return_inverse=True)
    _, b = np.unique(np.asarray(labels_b), return_inverse=True)
    table = np.zeros((a.max() + 1, b.max() + 1))
    np.add.at(table, (a, b), 1)

    def pairs(counts):
        """Sum the number of unordered pairs within each count."""
        return float((counts * (counts - 1) / 2).sum())

    together = pairs(table)
    rows, cols = pairs(table.sum(axis=1)), pairs(table.sum(axis=0))
    expected = rows * cols / pairs(np.array([len(a)]))
    best = (rows + cols) / 2
    if best == expected:
        return 1.0
    return (together - expected) / (best - expected)


def kmeans(k, seed):
    """K-means estimator on the standardized features."""
    return KMeans(k=k, seed=seed, featuresCol="z", predictionCol="cluster",
                  maxIter=40)


def choose_k(selection, k_range):
    """Silhouette and half-sample stability for each k, plus the chosen k.

    Returns the per-k table and the chosen k: the best silhouette among the
    stable k values, or the best silhouette overall if none is stable.
    """
    evaluator = ClusteringEvaluator(featuresCol="z", predictionCol="cluster",
                                    metricName="silhouette")
    half_a, half_b = selection.randomSplit([0.5, 0.5], seed=config.SEED)
    rows = []
    for k in k_range:
        model = kmeans(k, config.SEED).fit(selection)
        silhouette = evaluator.evaluate(model.transform(selection))
        model_a = kmeans(k, config.SEED + 1).fit(half_a)
        model_b = kmeans(k, config.SEED + 2).fit(half_b)
        both = model_b.transform(
            model_a.transform(selection).withColumnRenamed("cluster", "a")
        ).select("a", "cluster").toPandas()
        stability = adjusted_rand_index(both["a"], both["cluster"])
        rows.append({"k": k, "silhouette": silhouette,
                     "stability": stability})
    table = pd.DataFrame(rows)
    stable = table[table["stability"] >= config.STABILITY_MIN]
    pool = stable if len(stable) else table
    best = int(pool.loc[pool["silhouette"].idxmax(), "k"])
    table["chosen"] = table["k"] == best
    table["stable"] = table["stability"] >= config.STABILITY_MIN
    return table, best


def profile(labeled, features):
    """Size, mean features (raw and standardized) for each archetype."""
    z = vector_to_array("z")
    aggs = [F.count("*").alias("players"),
            F.avg(F.col("won").cast("double")).alias("win_rate")]
    aggs += [F.avg(name).alias(name) for name in features]
    aggs += [F.avg(F.element_at(z, i + 1)).alias(f"z_{name}")
             for i, name in enumerate(features)]
    return labeled.groupBy("archetype").agg(*aggs).toPandas()


def fit_hero(frame, hero_id, out_path, k_range, selection_rows):
    """Cluster one hero's players and save their archetype labels.

    Labels are numbered 1..k from the largest archetype to the smallest and
    written to ``out_path/assignments/hero_id=<id>``. Returns the k search
    table, the archetype profiles, GMM agreement and a small sample.
    """
    start = time.time()
    features = config.FEATURES
    assembled = VectorAssembler(inputCols=features, outputCol="raw_vec",
                                handleInvalid="skip").transform(frame)
    scaler = StandardScaler(inputCol="raw_vec", outputCol="z",
                            withMean=True, withStd=True).fit(assembled)
    data = (scaler.transform(assembled)
            .select(*ROW_KEYS, "won", *features, "z")
            .coalesce(config.HERO_PARTITIONS).cache())
    rows = data.count()
    selection = data.sample(fraction=min(1.0, selection_rows / rows),
                            seed=config.SEED).cache()
    k_table, best_k = choose_k(selection, k_range)

    model = kmeans(best_k, config.SEED).fit(data)
    clustered = model.transform(data)
    sizes = (clustered.groupBy("cluster").count()
             .orderBy(F.desc("count")).collect())
    order = {row["cluster"]: rank + 1 for rank, row in enumerate(sizes)}
    relabel = F.create_map(*[x for c, a in order.items()
                             for x in (F.lit(c), F.lit(a))])
    labeled = clustered.withColumn("archetype", relabel[F.col("cluster")])
    (labeled.select(*ROW_KEYS, "archetype").write.mode("overwrite")
     .parquet(f"{out_path}/assignments/hero_id={hero_id}"))
    profiles = profile(labeled, features)

    gmm_ari, gmm_confidence = None, None
    sample = (model.transform(selection)
              .withColumn("archetype", relabel[F.col("cluster")]))
    try:
        gmm = GaussianMixture(k=best_k, seed=config.SEED, featuresCol="z",
                              predictionCol="gmm",
                              probabilityCol="gmm_prob", maxIter=100)
        sample = gmm.fit(selection).transform(sample).withColumn(
            "gmm_confidence", F.array_max(vector_to_array("gmm_prob")))
        check = sample.select("archetype", "gmm", "gmm_confidence").toPandas()
        gmm_ari = adjusted_rand_index(check["archetype"], check["gmm"])
        gmm_confidence = float(check["gmm_confidence"].mean())
    except Exception as error:  # GMM can fail on degenerate data
        print(f"hero {hero_id}: GMM failed ({error})", flush=True)
        sample = sample.withColumn("gmm", F.lit(None).cast("int"))
    keep = min(1.0, SAMPLE_ROWS_PER_HERO / max(selection.count(), 1))
    exported = (sample.sample(fraction=keep, seed=config.SEED)
                .select(*ROW_KEYS, "archetype",
                        F.col("gmm").cast("double").alias("gmm"), *features)
                .toPandas())
    data.unpersist()
    selection.unpersist()

    k_table.insert(0, "hero_id", hero_id)
    profiles.insert(0, "hero_id", hero_id)
    exported.insert(0, "hero_id", hero_id)
    return {"hero_id": hero_id, "rows": rows, "k": best_k,
            "gmm_ari": gmm_ari, "gmm_confidence": gmm_confidence,
            "seconds": round(time.time() - start, 1),
            "k_table": k_table, "profiles": profiles, "sample": exported}


def fit_all_heroes(players, out_path, min_rows=config.MIN_HERO_ROWS,
                   k_range=config.K_RANGE,
                   selection_rows=config.SELECTION_ROWS,
                   threads=config.HERO_THREADS, log=print):
    """Cluster every hero with enough players, a few heroes at a time.

    Returns a summary per hero, the k search table, archetype profiles and
    the exported sample as pandas DataFrames, and the assignments
    (``match_id``, ``player_slot``, ``hero_id``, ``archetype``) as a Spark
    DataFrame read back from ``out_path/assignments``.
    """
    counts = (players.groupBy("hero_id").count()
              .orderBy(F.desc("count")).collect())
    heroes = [row["hero_id"] for row in counts if row["count"] >= min_rows]
    log(f"clustering {len(heroes)} of {len(counts)} heroes "
        f"(at least {min_rows:,} players each)")

    def run(hero_id):
        """Fit one hero and log how long it took."""
        result = fit_hero(players.filter(F.col("hero_id") == hero_id),
                          hero_id, out_path, k_range, selection_rows)
        log(f"hero {hero_id}: {result['rows']:,} players, k "
            f"{result['k']}, GMM ARI {result['gmm_ari']}, "
            f"{result['seconds']} s")
        return result

    with ThreadPoolExecutor(max_workers=threads) as pool:
        results = list(pool.map(run, heroes))
    columns = ["hero_id", "rows", "k", "gmm_ari", "gmm_confidence",
               "seconds"]
    summary = pd.DataFrame([{k: r[k] for k in columns} for r in results])
    k_tables = pd.concat([r["k_table"] for r in results], ignore_index=True)
    profiles = pd.concat([r["profiles"] for r in results], ignore_index=True)
    samples = pd.concat([r["sample"] for r in results], ignore_index=True)
    spark = players.sparkSession
    assignments = spark.read.parquet(f"{out_path}/assignments")
    return summary, k_tables, profiles, samples, assignments
