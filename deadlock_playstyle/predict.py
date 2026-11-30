"""Match-outcome models with and without playstyle archetypes.

Each match becomes one row seen from Team 0's side. The label is whether
Team 0 won, and team features are Team 0 minus Team 1: +1 for a hero (or
hero-archetype pair) on Team 0, -1 on Team 1. The same train/test split is
used for every model, so the AUC differences show what each feature group
adds.
"""
import pandas as pd
from pyspark.ml import Pipeline
from pyspark.ml.classification import GBTClassifier, LogisticRegression
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.functions import vector_to_array
from pyspark.sql import functions as F

from . import config

# Feature groups used by each model
MODELS = {
    "A: rank, heroes, bans": ["rank", "heroes", "bans"],
    "B: A + archetypes": ["rank", "heroes", "bans", "archetypes"],
    "C: A + 6:00 soul lead": ["rank", "heroes", "bans", "early_lead"],
    "D: C + archetypes": ["rank", "heroes", "bans", "early_lead",
                          "archetypes"],
}


def pivot_signs(players, column, values, prefix):
    """Team 0 minus Team 1 count of each value of ``column`` per match."""
    wide = (players.groupBy("match_id")
            .pivot(column, values).agg(F.sum("sign")))
    return wide.select("match_id", *[F.col(f"`{v}`").alias(f"{prefix}{v}")
                                     for v in values])


def match_table(labeled, hero_ids):
    """One row per match with the label and every candidate feature.

    ``labeled`` is the filtered player table joined with archetypes
    (``archetype`` is null for heroes too rare to cluster).
    """
    team0 = F.col("team") == "Team0"
    players = (labeled.withColumn("sign", F.when(team0, 1).otherwise(-1))
               .withColumn("combo",
                           F.concat_ws("_", F.col("hero_id").cast("string"),
                                       F.col("archetype").cast("string"))))
    base = players.groupBy("match_id").agg(
        F.max(F.when(team0 & F.col("won"), 1).otherwise(0)).alias("label"),
        (F.avg(F.when(team0, F.col("rank_flat")))
         - F.avg(F.when(~team0, F.col("rank_flat")))).alias("rank_diff"),
        F.avg("rank_flat").alias("rank_mean"),
        F.sum(F.col("sign") * F.col("net_worth_6")).alias("souls_lead_6"),
        F.first("banned_hero_ids").alias("bans"))
    combos = sorted(r["combo"] for r in players
                    .filter(F.col("archetype").isNotNull())
                    .select("combo").distinct().collect())
    heroes = pivot_signs(players, "hero_id", hero_ids, "h_")
    pairs = pivot_signs(players.filter(F.col("archetype").isNotNull()),
                        "combo", combos, "a_")
    bans = (base.select("match_id", F.explode("bans").alias("ban"))
            .withColumn("sign", F.lit(1))
            .transform(lambda b: pivot_signs(b, "ban", hero_ids, "b_")))
    return (base.drop("bans").join(heroes, "match_id")
            .join(pairs, "match_id", "left").join(bans, "match_id", "left")
            .fillna(0))


def feature_groups(table):
    """Column names in each feature group."""
    names = table.columns
    return {
        "rank": ["rank_diff", "rank_mean"],
        "heroes": [c for c in names if c.startswith("h_")],
        "bans": [c for c in names if c.startswith("b_")],
        "archetypes": [c for c in names if c.startswith("a_")],
        "early_lead": ["souls_lead_6"],
    }


def learners(gbt_iterations):
    """Build the two classifiers fitted for every feature set."""
    return {
        "logistic": LogisticRegression(labelCol="label", regParam=0.01,
                                       elasticNetParam=0.0, maxIter=200),
        "gbt": GBTClassifier(labelCol="label", maxIter=gbt_iterations,
                             maxDepth=5, stepSize=0.1, subsamplingRate=0.7,
                             seed=config.SEED),
    }


def score(model, test):
    """Score a fitted model on the test set.

    Returns AUC, accuracy and log loss, and a pandas DataFrame with each
    test match's predicted probability that Team 0 wins (``p_win``).
    """
    scored = (model.transform(test)
              .withColumn("p_win", vector_to_array("probability")[1])
              .cache())
    auc = BinaryClassificationEvaluator(
        labelCol="label", rawPredictionCol="rawPrediction",
        metricName="areaUnderROC").evaluate(scored)
    p_win = F.greatest(F.least(F.col("p_win"), F.lit(1 - 1e-15)),
                       F.lit(1e-15))
    label = F.col("label")
    row = scored.select(
        F.avg((F.col("prediction") == label).cast("double"))
        .alias("accuracy"),
        F.avg(-(label * F.log(p_win) + (1 - label) * F.log(1 - p_win)))
        .alias("log_loss")).collect()[0]
    predictions = scored.select(F.col("match_id").cast("long"),
                                "p_win").toPandas()
    scored.unpersist()
    return ({"auc": auc, "accuracy": row["accuracy"],
             "log_loss": row["log_loss"]}, predictions)


def evaluate_models(table, gbt_iterations=40, log=print):
    """Fit every model on one train/test split and compare them.

    Returns a dict with the metrics table, every model's predicted
    probabilities for the test matches, the GBT feature importances and
    logistic coefficients of the full model (D), the fitted D pipelines by
    learner, the train and test sets, and the feature groups.
    """
    groups = feature_groups(table)
    train, test = table.randomSplit([1 - config.TEST_FRACTION,
                                     config.TEST_FRACTION], seed=config.SEED)
    train, test = train.cache(), test.cache()
    sizes = {"train_matches": train.count(), "test_matches": test.count()}
    log(f"match table: {sizes['train_matches']:,} train, "
        f"{sizes['test_matches']:,} test matches")
    predictions = (test.select(F.col("match_id").cast("long"), "label")
                   .toPandas().set_index("match_id"))
    result = {"metrics": [], "importances": None, "coefficients": None,
              "models": {}, "train": train, "test": test, "groups": groups}
    for model_name, parts in MODELS.items():
        columns = [c for part in parts for c in groups[part]]
        assembler = VectorAssembler(inputCols=columns, outputCol="features")
        for learner_name, learner in learners(gbt_iterations).items():
            fitted = Pipeline(stages=[assembler, learner]).fit(train)
            metrics, scores = score(fitted, test)
            result["metrics"].append({
                "model": model_name, "learner": learner_name,
                "features": len(columns), **sizes, **metrics})
            predictions[f"{model_name[0]}_{learner_name}"] = (
                scores.set_index("match_id")["p_win"])
            log(f"{model_name} / {learner_name}: AUC {metrics['auc']:.4f}")
            if model_name.startswith("D"):
                result["models"][learner_name] = fitted
                weights = fitted.stages[-1]
                if learner_name == "gbt":
                    result["importances"] = pd.DataFrame({
                        "feature": columns,
                        "importance": weights.featureImportances.toArray()})
                else:
                    result["coefficients"] = pd.DataFrame({
                        "feature": columns,
                        "coefficient": weights.coefficients.toArray()})
    result["metrics"] = pd.DataFrame(result["metrics"])
    result["predictions"] = predictions.reset_index()
    return result
