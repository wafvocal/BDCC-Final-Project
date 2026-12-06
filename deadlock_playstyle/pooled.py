"""Shared (pooled) playstyle archetypes across all heroes.

Each hero has its own kit, so raw early-game features mostly separate heroes
from each other. Here every feature is standardized within its hero (z-score
against that hero's own mean and standard deviation), which removes the
differences caused by the hero's kit. K-means is then fitted once on all
heroes together, so the shared archetypes describe how a player deviates
from the average player of the same hero (for example "farms more than the
hero's norm"). k is chosen with the same silhouette and half-sample
stability rule as the per-hero archetypes.

If the players have a boolean ``ranked`` column, the share of ranked players
in each archetype is reported, and ``ranked_only_agreement`` checks that the
archetypes hold when fitted on ranked matches alone.
"""
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.functions import vector_to_array
from pyspark.sql import Window, functions as F

from . import archetypes, config

ASSIGNMENT_COLUMNS = archetypes.ROW_KEYS + ["hero_id"]


def standardize_within_hero(players, features=config.FEATURES):
    """Add a vector column ``z`` of per-hero z-scores of the features.

    Rows with a null feature are dropped (as ``handleInvalid="skip"`` does
    in the per-hero fits). A feature with zero or undefined spread within a
    hero gets a z-score of 0.0.
    """
    clean = players.dropna(subset=list(features))
    stats = clean.groupBy("hero_id").agg(
        *[F.avg(name).alias(f"{name}_mu") for name in features],
        *[F.stddev(name).alias(f"{name}_sd") for name in features])
    joined = clean.join(stats, on="hero_id", how="inner")
    zcols = []
    for name in features:
        sd = F.col(f"{name}_sd")
        # A constant (or single-row) hero feature has no spread: use 0.0
        zcols.append(F.when(sd.isNull() | (sd == 0), F.lit(0.0)).otherwise(
            (F.col(name) - F.col(f"{name}_mu")) / sd).alias(f"z_{name}"))
    scored = joined.select(*clean.columns, *zcols)
    return VectorAssembler(inputCols=[f"z_{name}" for name in features],
                           outputCol="z", handleInvalid="skip"
                           ).transform(scored).drop(
        *[f"z_{name}" for name in features])


def profile(labeled, features):
    """Size, win rate and mean raw and z features per shared archetype.

    Adds ``ranked_share`` when the frame has a ``ranked`` column.
    """
    z = vector_to_array("z")
    aggs = [F.count("*").alias("players"),
            F.avg(F.col("won").cast("double")).alias("win_rate")]
    if "ranked" in labeled.columns:
        aggs.append(F.avg(F.col("ranked").cast("double"))
                    .alias("ranked_share"))
    aggs += [F.avg(F.element_at(z, i + 1)).alias(f"z_{name}")
             for i, name in enumerate(features)]
    aggs += [F.avg(name).alias(name) for name in features]
    return (labeled.groupBy("shared_archetype").agg(*aggs)
            .orderBy("shared_archetype").toPandas())


def per_hero_mix(assignments):
    """Share of each hero's players in each shared archetype."""
    counts = assignments.groupBy("hero_id", "shared_archetype").agg(
        F.count("*").alias("players"))
    totals = F.sum("players").over(Window.partitionBy("hero_id"))
    return (counts.withColumn("share", F.col("players") / totals)
            .orderBy("hero_id", "shared_archetype").toPandas())


def fit_pooled(players, out_path, k_range=range(2, 9),
               selection_rows=200000, log=print):
    """Fit shared archetypes on the hero-standardized features.

    Clusters are numbered 1..k from the largest to the smallest and written
    to ``out_path/pooled_assignments``. Returns a dict with the k search
    table (``k_table``), the archetype ``profiles``, the chosen ``k``, the
    ``per_hero_mix`` table and the ``assignments`` Spark DataFrame.
    """
    features = config.FEATURES
    keep = [c for c in players.columns
            if c in ASSIGNMENT_COLUMNS + ["won", "ranked"] + features]
    data = standardize_within_hero(players.select(*keep), features).cache()
    selection = None
    best_k = k_table = profiles = None
    try:
        rows = data.count()
        selection = data.sample(fraction=min(1.0, selection_rows / rows),
                                seed=config.SEED).cache()
        k_table, best_k = archetypes.choose_k(selection, k_range)
        log(f"pooled: {rows:,} players, chosen k {best_k}")

        model = archetypes.kmeans(best_k, config.SEED).fit(data)
        clustered = model.transform(data)
        sizes = (clustered.groupBy("cluster").count()
                 .orderBy(F.desc("count")).collect())
        order = {row["cluster"]: rank + 1 for rank, row in enumerate(sizes)}
        relabel = F.create_map(*[x for c, a in order.items()
                                 for x in (F.lit(c), F.lit(a))])
        labeled = clustered.withColumn("shared_archetype",
                                       relabel[F.col("cluster")])
        (labeled.select(*ASSIGNMENT_COLUMNS, "shared_archetype")
         .write.mode("overwrite").parquet(f"{out_path}/pooled_assignments"))
        profiles = profile(labeled, features)
    finally:
        data.unpersist()
        if selection is not None:
            selection.unpersist()

    assignments = players.sparkSession.read.parquet(
        f"{out_path}/pooled_assignments")
    return {"k": best_k, "k_table": k_table, "profiles": profiles,
            "per_hero_mix": per_hero_mix(assignments),
            "assignments": assignments}


def ranked_only_agreement(players, assignments, k, sample_rows=200000):
    """Agreement of ranked-only archetypes with the combined fit.

    Standardizes within hero on ranked rows only, fits K-means with the same
    ``k`` on them, and returns the adjusted Rand index against the combined
    ``shared_archetype`` labels on a sample of ``sample_rows`` ranked rows.
    """
    features = config.FEATURES
    keep = [c for c in ASSIGNMENT_COLUMNS + features if c in players.columns]
    ranked = players.filter(F.col("ranked")).select(*keep)
    data = standardize_within_hero(ranked, features).cache()
    try:
        model = archetypes.kmeans(k, config.SEED).fit(data)
        both = model.transform(data).select(
            *ASSIGNMENT_COLUMNS, "cluster").join(
            assignments, on=ASSIGNMENT_COLUMNS, how="inner")
        total = both.count()
        sample = both.sample(fraction=min(1.0, sample_rows / max(total, 1)),
                             seed=config.SEED).toPandas()
    finally:
        data.unpersist()
    return archetypes.adjusted_rand_index(sample["cluster"],
                                          sample["shared_archetype"])
