"""Paired comparison of the outcome models on the same test matches.

Pandas only. ``preds`` is the long table from ``predict.evaluate_models``
(``predictions_long``): one row per match and model with ``match_id``,
``label``, ``model`` (for example ``A_gbt``) and ``prob``.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from . import config


def wide(preds, models):
    """Labels and one probability array per model, rows aligned by match."""
    table = preds[preds["model"].isin(models)].pivot(
        index="match_id", columns="model", values="prob")
    labels = preds.drop_duplicates("match_id").set_index("match_id")["label"]
    return labels.loc[table.index].to_numpy(), table


def log_loss(labels, prob):
    """Mean binary cross-entropy, with probabilities clipped off 0 and 1."""
    prob = np.clip(prob, 1e-15, 1 - 1e-15)
    return float(-np.mean(labels * np.log(prob)
                          + (1 - labels) * np.log(1 - prob)))


def paired_bootstrap_auc(preds, base, other, n=1000, seed=config.SEED):
    """AUC difference ``other - base`` with a paired bootstrap 95% CI.

    The same resampled matches score both models. Also returns each model's
    AUC and log loss on the full test set.
    """
    labels, table = wide(preds, [base, other])
    scores = {m: table[m].to_numpy() for m in (base, other)}
    rng = np.random.default_rng(seed)
    diffs = []
    while len(diffs) < n:
        index = rng.integers(0, len(labels), len(labels))
        if labels[index].min() == labels[index].max():
            continue  # AUC is undefined without both classes
        diffs.append(roc_auc_score(labels[index], scores[other][index])
                     - roc_auc_score(labels[index], scores[base][index]))
    low, high = np.percentile(diffs, [2.5, 97.5])
    auc = {m: roc_auc_score(labels, scores[m]) for m in scores}
    return {"base": base, "other": other, "auc_base": auc[base],
            "auc_other": auc[other], "auc_diff": auc[other] - auc[base],
            "ci_low": low, "ci_high": high,
            "log_loss_base": log_loss(labels, scores[base]),
            "log_loss_other": log_loss(labels, scores[other])}


def compare_models(preds, base, others, n=1000, seed=config.SEED):
    """One ``paired_bootstrap_auc`` row per model in ``others``."""
    return pd.DataFrame([paired_bootstrap_auc(preds, base, o, n, seed)
                         for o in others])


def calibration_table(preds, model, bins=10):
    """Mean predicted and observed win rate in equal-size probability bins."""
    rows = preds[preds["model"] == model]
    # Rank first so ties cannot collapse bins
    bin_id = pd.qcut(rows["prob"].rank(method="first"), bins, labels=False)
    table = (rows.groupby(bin_id)
             .agg(n=("label", "size"), mean_pred=("prob", "mean"),
                  observed=("label", "mean")).reset_index(names="bin"))
    table["model"] = model
    return table
