"""Match-outcome models with and without playstyle archetypes.

Each match becomes one row seen from Team 0's side. The label is whether
Team 0 won, and team features are Team 0 minus Team 1: +1 for a hero (or
hero-archetype pair) on Team 0, -1 on Team 1. The same train/test split is
used for every model, so the AUC differences show what each feature group
adds.
"""
import re
import gc
import time

import numpy as np
import pandas as pd
from pyspark.ml import Pipeline
from pyspark.ml.classification import GBTClassifier, LogisticRegression
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.functions import vector_to_array
from pyspark.ml.tuning import (CrossValidator, ParamGridBuilder,
                               TrainValidationSplit)
from pyspark.sql import Window
from pyspark.sql import functions as F
from sklearn.metrics import log_loss as sk_log_loss
from sklearn.metrics import roc_auc_score

from . import config

try:
    import xgboost as xgb
except ImportError:  # fall back to Spark GBT, see ``learners``
    xgb = None

# Feature groups used by each model
MODELS = {
    "A: rank, heroes, bans": ["rank", "heroes", "bans"],
    "B: A + archetypes": ["rank", "heroes", "bans", "archetypes"],
    f"C: A + {config.TICK_LABEL} soul lead": ["rank", "heroes", "bans",
                                              "early_lead"],
    "D: C + archetypes": ["rank", "heroes", "bans", "early_lead",
                          "archetypes"],
}
# Only fitted when the player table has a ``shared_archetype`` column
SHARED_MODEL = "E: C + shared mix"
SHARED_PARTS = ["rank", "heroes", "bans", "early_lead", "shared_mix"]
# Models whose feature groups get a permutation importance
PERMUTATION_MODELS = ("B", "D")
# Logistic: train/validation split on a train sample, then refit on all
REG_GRID = [1e-4, 1e-3, 1e-2, 1e-1]
TRAIN_RATIO = 0.8
TUNE_ROWS = 200_000
# Spark GBT fallback (used only when xgboost is not installed)
CV_FOLDS = 3
DEPTH_GRID = [3, 5]
# XGBoost (driver): caps, grid and fixed settings
XGB_MAX_TRAIN = 400_000
XGB_VALID_FRACTION = 0.15
XGB_GRID = [{"max_depth": d, "min_child_weight": w}
            for d in (4, 6) for w in (1, 5)]
XGB_FIXED = {"learning_rate": 0.05, "subsample": 0.8,
             "colsample_bytree": 0.8, "tree_method": "hist", "n_jobs": 4,
             "objective": "binary:logistic",
             "eval_metric": ["auc", "logloss"]}
XGB_DEFAULT = {"max_depth": 6, "min_child_weight": 1}  # used untuned
XGB_MAX_ROUNDS = 2000
XGB_PATIENCE = 50


def pivot_signs(players, column, values, prefix):
    """Team 0 minus Team 1 count of each value of ``column`` per match."""
    wide = (players.groupBy("match_id")
            .pivot(column, values).agg(F.sum("sign")))
    return wide.select("match_id", *[
        F.col(f"`{v}`").alias(prefix + re.sub("[^0-9A-Za-z_]", "_", str(v)))
        for v in values])


def match_table(labeled, hero_ids):
    """One row per match with the label and every candidate feature.

    ``labeled`` is the filtered player table joined with archetypes
    (``archetype`` is null for heroes too rare to cluster). Only ranked
    matches are used: unranked ones have no rank, so they are dropped here.
    The ``a_`` columns are hero x archetype pairs (``a_<hero>_<archetype>``),
    so the archetype features already interact with the hero. If the table
    has a ``shared_archetype`` column, ``s_`` columns hold the Team 0 minus
    Team 1 count of each shared archetype.
    """
    if "ranked" in labeled.columns:
        labeled = labeled.filter(F.col("ranked"))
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
        F.sum(F.col("sign") * F.col("net_worth_early"))
        .alias("souls_lead_early"),
        F.first("banned_hero_ids").alias("bans"),
        F.first("match_day").alias("match_day"))
    combos = sorted(r["combo"] for r in players
                    .filter(F.col("archetype").isNotNull())
                    .select("combo").distinct().collect())
    heroes = pivot_signs(players, "hero_id", hero_ids, "h_")
    pairs = pivot_signs(players.filter(F.col("archetype").isNotNull()),
                        "combo", combos, "a_")
    bans = (base.select("match_id", F.explode("bans").alias("ban"))
            .withColumn("sign", F.lit(1))
            .transform(lambda b: pivot_signs(b, "ban", hero_ids, "b_")))
    table = (base.drop("bans").join(heroes, "match_id")
             .join(pairs, "match_id", "left").join(bans, "match_id", "left"))
    if "shared_archetype" in players.columns:
        shared = players.filter(F.col("shared_archetype").isNotNull())
        values = sorted(r[0] for r in shared.select("shared_archetype")
                        .distinct().collect())
        table = table.join(pivot_signs(shared, "shared_archetype", values,
                                       "s_"), "match_id", "left")
    return table.fillna(0)


def feature_groups(table):
    """Column names in each feature group."""
    names = table.columns
    groups = {
        "rank": ["rank_diff", "rank_mean"],
        "heroes": [c for c in names if c.startswith("h_")],
        "bans": [c for c in names if c.startswith("b_")],
        "archetypes": [c for c in names if c.startswith("a_")],
        "early_lead": ["souls_lead_early"],
    }
    shared = [c for c in names if c.startswith("s_")]
    if shared:
        groups["shared_mix"] = shared
    return groups


def models_for(groups):
    """Return the models to fit: A-D, plus E if shared-mix columns exist."""
    models = dict(MODELS)
    if "shared_mix" in groups:
        models[SHARED_MODEL] = SHARED_PARTS
    return models


def split_table(table, split="random"):
    """Split matches into train and test sets.

    ``random`` is a seeded random split. ``time`` trains on the earliest
    days holding at least 80% of matches and tests on the later days.
    """
    if split == "random":
        return table.randomSplit([1 - config.TEST_FRACTION,
                                  config.TEST_FRACTION], seed=config.SEED)
    if split != "time":
        raise ValueError(f"unknown split {split!r}")
    days = (table.filter(F.col("match_day").isNotNull())
            .groupBy("match_day").count().toPandas()
            .sort_values("match_day"))
    share = days["count"].cumsum() / days["count"].sum()
    # Last training day: the first day where the running share hits 80%
    cutoff = days["match_day"][share >= 1 - config.TEST_FRACTION].iloc[0]
    if cutoff == days["match_day"].iloc[-1]:
        raise ValueError("time split needs matches on at least two days")
    return (table.filter(F.col("match_day") <= F.lit(cutoff)),
            table.filter(F.col("match_day") > F.lit(cutoff)))


def learners(gbt_iterations, use_xgb=True):
    """Build the classifiers fitted for every feature set.

    Logistic regression is a Spark estimator. The tree learner is ``xgb``
    (``None`` here, it is fitted on the driver) or, when xgboost is not
    installed or ``use_xgb`` is false, a Spark ``gbt``.
    """
    tree = ({"xgb": None} if use_xgb and xgb is not None else
            {"gbt": GBTClassifier(labelCol="label", maxIter=gbt_iterations,
                                  maxDepth=5, stepSize=0.1,
                                  subsamplingRate=0.7, seed=config.SEED)})
    return {"logistic": LogisticRegression(labelCol="label", regParam=0.01,
                                           elasticNetParam=0.0, maxIter=200),
            **tree}


def param_grid(name, learner, gbt_iterations):
    """Tuning grid for a Spark learner (logistic regParam, or GBT size)."""
    grid = ParamGridBuilder()
    if name == "logistic":
        grid.addGrid(learner.regParam, REG_GRID)
    else:
        grid.addGrid(learner.maxDepth, DEPTH_GRID)
        grid.addGrid(learner.maxIter,
                     [max(gbt_iterations // 2, 1), gbt_iterations])
    return grid.build()


def auc_of(scored):
    """Area under the ROC curve of a scored frame."""
    return BinaryClassificationEvaluator(
        labelCol="label", rawPredictionCol="rawPrediction",
        metricName="areaUnderROC").evaluate(scored)


def fit_model(name, learner, assembler, train, tune, gbt_iterations,
              parallelism, tune_set=None):
    """Fit a Spark pipeline; with ``tune``, pick params on train only.

    Logistic regression uses a train/validation split on ``tune_set`` (a
    sample of train) and is then refit on all of ``train``; the GBT
    fallback uses 3-fold CV on ``train``. Returns the fitted pipeline, the
    chosen parameters and the tuning and final-fit seconds.
    """
    pipeline = Pipeline(stages=[assembler, learner])
    if not tune:
        start = time.time()
        return pipeline.fit(train), {}, 0.0, time.time() - start
    evaluator = BinaryClassificationEvaluator(
        labelCol="label", metricName="areaUnderROC")
    grid = param_grid(name, learner, gbt_iterations)
    start = time.time()
    if name == "logistic":
        search = TrainValidationSplit(
            estimator=pipeline, estimatorParamMaps=grid, seed=config.SEED,
            evaluator=evaluator, trainRatio=TRAIN_RATIO,
            parallelism=parallelism)
        best = search.fit(tune_set).bestModel.stages[-1]
        chosen = {"regParam": best.getOrDefault("regParam")}
        tuned = time.time()
        # Refit the winner on the full train split
        fitted = Pipeline(stages=[assembler, learner.copy(
            {learner.regParam: chosen["regParam"]})]).fit(train)
        return fitted, chosen, tuned - start, time.time() - tuned
    search = CrossValidator(
        estimator=pipeline, numFolds=CV_FOLDS, seed=config.SEED,
        estimatorParamMaps=grid, evaluator=evaluator,
        parallelism=parallelism)
    fitted = search.fit(train).bestModel
    chosen = {n: fitted.stages[-1].getOrDefault(n)
              for n in ("maxDepth", "maxIter")}
    return fitted, chosen, time.time() - start, 0.0


def score(model, test):
    """Score a fitted model on the test set.

    Returns AUC, accuracy and log loss, and a pandas DataFrame with each
    test match's predicted probability that Team 0 wins (``p_win``).
    """
    scored = (model.transform(test)
              .withColumn("p_win", vector_to_array("probability")[1])
              .cache())
    auc = auc_of(scored)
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


def permutation_importance(fitted, test, group_columns, seed=config.SEED):
    """AUC drop when one feature group is shuffled across test matches.

    Each group's columns are permuted jointly (rows are re-paired by a
    random key), so the group keeps its internal structure but loses its
    link to the label. ``group_columns`` maps group name to columns.
    """
    base_auc = auc_of(fitted.transform(test))
    keyed = test.withColumn("_r", F.row_number().over(
        Window.orderBy(F.monotonically_increasing_id())))
    rows = []
    for group, columns in group_columns.items():
        donor = (test.select(*columns).withColumn("_k", F.rand(seed))
                 .withColumn("_r", F.row_number().over(
                     Window.orderBy("_k"))).drop("_k").cache())
        shuffled = keyed.drop(*columns).join(donor, "_r")
        permuted = auc_of(fitted.transform(shuffled))
        donor.unpersist()
        rows.append({"group": group, "auc": base_auc,
                     "auc_permuted": permuted,
                     "auc_drop": base_auc - permuted})
    return rows


def collect_matrices(train, test, columns, max_train, log, seed=config.SEED):
    """Collect train and test features to the driver as float32 arrays.

    Train is randomly sampled down to about ``max_train`` matches to
    protect driver memory. Returns a dict with ``x_train``, ``y_train``,
    ``x_test``, ``y_test``, test ``match_id`` and the column ``names``.
    """
    spark = train.sparkSession
    spark.conf.set("spark.sql.execution.arrow.pyspark.enabled", "true")
    n_train = train.count()
    if n_train > max_train:
        log(f"xgboost: train capped to ~{max_train:,} of {n_train:,} "
            "matches")
        train = train.sample(False, max_train / n_train, seed)
    cols = [F.col(c).cast("float").alias(c) for c in columns]

    def pull(frame):
        """Feature matrix, label and match ids of a Spark frame."""
        pdf = frame.select(F.col("match_id").cast("long").alias("match_id"),
                           F.col("label").cast("float").alias("label"),
                           *cols).toPandas()
        return (pdf[columns].to_numpy(dtype=np.float32),
                pdf["label"].to_numpy(), pdf["match_id"].to_numpy())

    x_train, y_train, _ = pull(train)
    x_test, y_test, ids = pull(test)
    return {"x_train": x_train, "y_train": y_train, "x_test": x_test,
            "y_test": y_test, "match_id": ids, "names": list(columns)}


def fit_xgb(x, y, names, tune, seed=config.SEED):
    """Tune on a 15% validation hold-out, then refit on all rows.

    Each grid point trains with early stopping on validation log loss and
    is ranked by validation AUC; the winner is refit with 1.1x its best
    number of trees. Returns the booster, the chosen parameters and the
    tuning and final-fit seconds.
    """
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(y))
    n_valid = max(int(len(y) * XGB_VALID_FRACTION), 1)
    valid, fit = order[:n_valid], order[n_valid:]
    dfit = xgb.DMatrix(x[fit], label=y[fit], feature_names=names)
    dvalid = xgb.DMatrix(x[valid], label=y[valid], feature_names=names)
    grid = XGB_GRID if tune else [XGB_DEFAULT]
    start = time.time()
    best = None
    for params in grid:
        history = {}
        booster = xgb.train(
            {**XGB_FIXED, **params, "seed": seed}, dfit, XGB_MAX_ROUNDS,
            evals=[(dvalid, "val")], evals_result=history,
            early_stopping_rounds=XGB_PATIENCE, verbose_eval=False)
        auc = history["val"]["auc"][booster.best_iteration]
        if best is None or auc > best[0]:
            best = (auc, params, booster.best_iteration)
    tuned = time.time()
    rounds = max(int((best[2] + 1) * 1.1), 1)
    final = xgb.train({**XGB_FIXED, **best[1], "seed": seed},
                      xgb.DMatrix(x, label=y, feature_names=names), rounds)
    chosen = {**best[1], "n_estimators": rounds}
    return final, chosen, tuned - start, time.time() - tuned


def xgb_permutation(booster, x, y, names, group_columns,
                    seed=config.SEED):
    """AUC drop when each feature group's columns are shuffled jointly.

    Works on the driver test matrix ``x`` (restored after each group).
    ``group_columns`` maps group name to column names.
    """
    def auc_now():
        """Test AUC of the booster on the current matrix."""
        return roc_auc_score(y, booster.predict(
            xgb.DMatrix(x, feature_names=names)))

    rng = np.random.default_rng(seed)
    base = auc_now()
    rows = []
    for group, columns in group_columns.items():
        idx = [names.index(c) for c in columns]
        saved = x[:, idx].copy()
        x[:, idx] = saved[rng.permutation(len(y))]  # whole rows move
        permuted = auc_now()
        x[:, idx] = saved
        rows.append({"group": group, "auc": base, "auc_permuted": permuted,
                     "auc_drop": base - permuted})
    return rows


def run_xgb(columns, parts, groups, data, tune, permute, want_weights):
    """Fit and score XGBoost for one feature set on the driver matrices.

    Returns the same pieces as the Spark path: booster, chosen params,
    metrics, probabilities (a Series by match id), timings, rows used,
    permutation rows and (for the full model) gain importances.
    """
    idx = [data["names"].index(c) for c in columns]
    x_train = data["x_train"][:, idx]
    x_test = np.ascontiguousarray(data["x_test"][:, idx])
    y_test = data["y_test"]
    booster, chosen, tune_s, fit_s = fit_xgb(x_train, data["y_train"],
                                             columns, tune)
    prob = booster.predict(xgb.DMatrix(x_test, feature_names=columns))
    metrics = {"auc": roc_auc_score(y_test, prob),
               "accuracy": float(np.mean((prob >= 0.5) == y_test)),
               "log_loss": sk_log_loss(y_test, prob, labels=[0, 1])}
    rows = []
    if permute:
        rows = xgb_permutation(booster, x_test, y_test, columns,
                               {p: groups[p] for p in parts})
    weights = None
    if want_weights:
        gain = booster.get_score(importance_type="gain")
        total = sum(gain.values()) or 1.0
        weights = pd.DataFrame({
            "feature": columns,
            "importance": [gain.get(c, 0.0) / total for c in columns]})
    scores = pd.Series(prob, index=data["match_id"], name="p_win")
    return {"fitted": booster, "chosen": chosen, "metrics": metrics,
            "scores": scores, "tune_seconds": tune_s, "fit_seconds": fit_s,
            "n_used": len(x_train), "permutation": rows, "weights": weights}


def run_spark(name, learner, columns, parts, groups, data, tune, permute,
              want_weights):
    """Fit and score a Spark learner for one feature set.

    ``data`` holds the Spark ``train``, ``test``, ``tune_set`` and the
    tuning settings. Returns the same dict as ``run_xgb``.
    """
    assembler = VectorAssembler(inputCols=columns, outputCol="features")
    fitted, chosen, tune_s, fit_s = fit_model(
        name, learner, assembler, data["train"], tune, data["gbt_iterations"],
        data["parallelism"], data["tune_set"])
    metrics, scores = score(fitted, data["test"])
    rows = []
    if permute:
        rows = permutation_importance(
            fitted, data["test"], {p: groups[p] for p in parts})
    weights = None
    if want_weights:
        stage = fitted.stages[-1]
        weights = (pd.DataFrame({"feature": columns, "coefficient":
                                 stage.coefficients.toArray()})
                   if name == "logistic" else pd.DataFrame({
                       "feature": columns, "importance":
                       stage.featureImportances.toArray()}))
    return {"fitted": fitted, "chosen": chosen, "metrics": metrics,
            "scores": scores.set_index("match_id")["p_win"],
            "tune_seconds": tune_s, "fit_seconds": fit_s,
            "n_used": data["n_train"], "permutation": rows,
            "weights": weights}


def evaluate_models(table, gbt_iterations=40, log=print, tune=False,
                    split="random", parallelism=1, permute=False,
                    tune_rows=TUNE_ROWS, xgb_max_train=XGB_MAX_TRAIN,
                    permute_spark=True):
    """Fit every model on one train/test split and compare them.

    Learners are logistic regression (Spark) and XGBoost (driver, Python
    ``xgboost``; Spark GBT if it is not installed). ``tune`` picks the
    logistic ``regParam`` on a ``tune_rows`` sample of train (80/20
    validation split, then refit on all of train) and the XGBoost depth and
    child weight on a 15% validation hold-out with early stopping, on
    train only. XGBoost trains on at most ``xgb_max_train`` train matches.
    ``split`` is ``random`` or ``time`` (see ``split_table``); ``permute``
    adds grouped permutation importance for models B and D. Returns a dict
    with the metrics table (chosen parameters, rows used and timings),
    every model's predicted probabilities for the test matches (wide in
    ``predictions``, one row per match/model in ``predictions_long``), the
    tree importances and logistic coefficients of the full model (D), the
    fitted D models by learner (Spark pipelines, or an XGBoost booster for
    ``xgb``), the train and test sets, the feature groups and, if asked,
    ``permutation``.
    """
    groups = feature_groups(table)
    train, test = split_table(table, split)
    train, test = train.cache(), test.cache()
    sizes = {"train_matches": train.count(), "test_matches": test.count()}
    log(f"match table ({split} split): {sizes['train_matches']:,} train, "
        f"{sizes['test_matches']:,} test matches")
    models = models_for(groups)
    learner_set = learners(gbt_iterations)
    if "xgb" not in learner_set:
        log("xgboost not available: using Spark GBT instead")
    data = {"train": train, "test": test, "parallelism": parallelism,
            "gbt_iterations": gbt_iterations,
            "n_train": sizes["train_matches"], "tune_set": None}
    if tune:
        frac = min(1.0, tune_rows / max(sizes["train_matches"], 1))
        data["tune_set"] = (train if frac >= 1.0 else
                            train.sample(False, frac, config.SEED)).cache()
    xdata = None
    if "xgb" in learner_set:
        every = list(dict.fromkeys(
            c for parts in models.values() for p in parts
            for c in groups[p]))
        xdata = collect_matrices(train, test, every, xgb_max_train, log)
    predictions = (test.select(F.col("match_id").cast("long"), "label")
                   .toPandas().set_index("match_id"))
    result = {"metrics": [], "importances": None, "coefficients": None,
              "models": {}, "train": train, "test": test, "groups": groups}
    permutation = []
    for model_name, parts in models.items():
        columns = [c for part in parts for c in groups[part]]
        full = model_name.startswith("D")
        for learner_name, learner in learner_set.items():
            do_perm = (permute and model_name[0] in PERMUTATION_MODELS
                       and (learner_name == "xgb" or permute_spark))
            if learner_name == "xgb":
                out = run_xgb(columns, parts, groups, xdata, tune, do_perm,
                              full)
            else:
                out = run_spark(learner_name, learner, columns, parts,
                                groups, data, tune, do_perm, full)
            metrics, chosen = out["metrics"], out["chosen"]
            result["metrics"].append({
                "model": model_name, "learner": learner_name,
                "features": len(columns), **sizes, "split": split,
                "tuned": tune, "best_params": str(chosen),
                "n_train_used": out["n_used"],
                "tune_seconds": out["tune_seconds"],
                "fit_seconds": out["fit_seconds"], **metrics})
            predictions[f"{model_name[0]}_{learner_name}"] = out["scores"]
            log(f"{model_name} / {learner_name}: AUC {metrics['auc']:.4f}"
                + (f" {chosen}" if chosen else "")
                + f" ({out['tune_seconds']:.0f}s tune, "
                  f"{out['fit_seconds']:.0f}s fit)")
            permutation += [{"model": model_name, "learner": learner_name,
                             **row} for row in out["permutation"]]
            if full:
                result["models"][learner_name] = out["fitted"]
                key = ("coefficients" if learner_name == "logistic"
                       else "importances")
                result[key] = out["weights"]
            del out
            gc.collect()  # free this model's matrices before the next one
    result["metrics"] = pd.DataFrame(result["metrics"])
    result["predictions"] = predictions.reset_index()
    result["predictions_long"] = result["predictions"].melt(
        id_vars=["match_id", "label"], var_name="model", value_name="prob")
    if permute:
        result["permutation"] = pd.DataFrame(permutation)
    return result
