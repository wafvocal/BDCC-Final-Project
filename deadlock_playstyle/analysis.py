"""Build the report's tables and run its single-machine statistical checks.

Every function here takes the small result tables the Spark job saved and
returns a new pandas object; nothing is changed in place. The functions
keep the report notebook short: each table or check is one call.
"""
import math
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd

from . import config, report

GROUP_PREFIXES = {"h": "Heroes", "b": "Bans", "a": "Archetypes"}


# ------------------------------------------------------------ raw data
def add_column_families(columns: pd.DataFrame) -> pd.DataFrame:
    """Add each raw column's family (name prefix) and kind (array or not)."""
    family = columns["column"].str.split(".").str[0].where(
        columns["column"].str.contains(r"\."), "(scalar fields)")
    kind = np.where(columns["type"].str.startswith(("array", "map")),
                    "array/map", "scalar")
    return columns.assign(family=family, kind=kind)


def column_families(columns: pd.DataFrame) -> pd.DataFrame:
    """Count columns, array columns and columns with nulls per family."""
    return (columns.groupby("family")
            .agg(columns=("column", "size"),
                 arrays=("kind", lambda k: (k == "array/map").sum()),
                 mean_length=("length", "mean"),
                 with_nulls=("nulls", lambda n: (n > 0).sum()))
            .reset_index().sort_values("columns", ascending=False))


def matches_per_day(match_days: pd.DataFrame, dense_share: float = 0.5
                    ) -> dict:
    """Summarise kept matches per day.

    Days with at least ``dense_share`` of the busiest day's matches count
    as fully covered; the others are listed as thin, and dates in the range
    without any match as missing.
    """
    days = (match_days.assign(day=pd.to_datetime(match_days["day"]).dt.date)
            .sort_values("day"))
    dense = days[days["count"] >= dense_share * days["count"].max()]
    every_date = pd.date_range(days["day"].min(), days["day"].max()).date
    return {"days": len(days), "first": days["day"].min(),
            "last": days["day"].max(), "dense_days": len(dense),
            "dense_from": dense["day"].min(), "dense_to": dense["day"].max(),
            "dense_min": dense["count"].min(),
            "dense_max": dense["count"].max(),
            "dense_median": dense["count"].median(),
            "thin": days.loc[~days.index.isin(dense.index)],
            "missing": sorted(set(every_date) - set(days["day"]))}


def wilson_interval(wins: float, games: float, z: float = 1.96
                    ) -> tuple[float, float]:
    """Wilson score interval for a win share (Equation 4 of the report)."""
    share = wins / games
    center = (share + z * z / (2 * games)) / (1 + z * z / games)
    half = (z / (1 + z * z / games)) * math.sqrt(
        share * (1 - share) / games + z * z / (4 * games * games))
    return center - half, center + half


def side_balance(balance: pd.DataFrame) -> pd.DataFrame:
    """Team 0 win rate with and without bans, and over all kept matches.

    All three rows use Wilson 95% intervals, as the pipeline does.
    """
    games, wins = balance["games"].sum(), balance["wins"].sum()
    low, high = wilson_interval(wins, games)
    overall = pd.DataFrame([{"matches": "All", "games": games, "wins": wins,
                             "win_rate": wins / games, "ci_low": low,
                             "ci_high": high}])
    by_bans = balance.assign(matches=np.where(balance["with_bans"],
                                              "With bans", "Without bans"))
    return pd.concat([by_bans.drop(columns="with_bans"), overall],
                     ignore_index=True)[list(overall.columns)]


# ---------------------------------------------------------- archetypes
def k_summary(k_table: pd.DataFrame) -> pd.DataFrame:
    """Median silhouette and stability, and share of stable heroes, per k."""
    return (k_table.groupby("k")
            .agg(silhouette=("silhouette", "median"),
                 stability=("stability", "median"),
                 stable_share=("stable", "mean"))
            .reset_index())


def style_summary(named: pd.DataFrame) -> pd.DataFrame:
    """How often each playstyle label occurs and how large it is."""
    share = named["players"] / named.groupby("hero_id")["players"].transform(
        "sum")
    return (named.assign(share=share)
            .groupby("style")
            .agg(archetypes=("archetype", "size"),
                 heroes=("hero_id", "nunique"),
                 mean_share=("share", "mean"),
                 fight_score=("fight_score", "mean"))
            .reset_index().sort_values("archetypes", ascending=False))


def robustness_checks(sample: pd.DataFrame, hero_ids, k_of: pd.Series,
                      names: dict) -> tuple[pd.DataFrame, dict]:
    """Compare K-means with HDBSCAN on UMAP and with GMM, per hero.

    Returns one row per hero and the UMAP embeddings, keyed by hero ID.
    """
    rows, embeddings = [], {}
    for hero_id in hero_ids:
        embedded = report.umap_hdbscan(sample, hero_id)
        embeddings[hero_id] = embedded
        clustered = embedded[embedded["hdbscan"] >= 0]
        rows.append({
            "hero": names.get(hero_id, hero_id), "k": k_of[hero_id],
            "sample": len(embedded),
            "hdbscan_clusters": clustered["hdbscan"].nunique(),
            "noise_share": (embedded["hdbscan"] < 0).mean(),
            "ari_kmeans_hdbscan": report.adjusted_rand(
                clustered["archetype"], clustered["hdbscan"]),
            "ari_kmeans_gmm": report.adjusted_rand(
                embedded["archetype"], embedded["gmm"].fillna(-1))})
    return pd.DataFrame(rows), embeddings


def hdbscan_profiles(embeddings: dict, names: dict) -> pd.DataFrame:
    """Size and healing profile of each HDBSCAN cluster, per hero.

    Healing is measured in standard deviations from the mean of the hero's
    sample; cluster -1 is HDBSCAN noise.
    """
    healing = ["self_heal_per_min", "heal_others_per_min"]
    rows = []
    for hero_id, embedded in embeddings.items():
        z = (embedded[healing] - embedded[healing].mean()) / embedded[
            healing].std()
        clusters = z.assign(cluster=embedded["hdbscan"]).groupby("cluster")
        archetypes = embedded.groupby("hdbscan")["archetype"].nunique()
        for cluster, means in clusters.mean().iterrows():
            rows.append({
                "hero": names.get(hero_id, hero_id), "cluster": int(cluster),
                "share": (embedded["hdbscan"] == cluster).mean(),
                "archetypes": int(archetypes[cluster]),
                "self_heal_z": means["self_heal_per_min"],
                "heal_others_z": means["heal_others_per_min"]})
    return pd.DataFrame(rows)


def two_style_profiles(named: pd.DataFrame) -> pd.DataFrame:
    """Profiles of heroes whose only archetypes are a Laner and a Fighter.

    One row per hero: each archetype's share of the hero's players and the
    standardized features the report quotes.
    """
    share = named["players"] / named.groupby("hero_id")["players"].transform(
        "sum")
    styled = named.assign(share=share)
    pairs = styled.groupby("hero_id")["style"].agg(lambda s: sorted(s))
    heroes = pairs[pairs.map(lambda s: s == ["Fighter", "Laner"])].index
    columns = ["share", "z_lane_share", "z_kill_participation"]
    wide = (styled[styled["hero_id"].isin(heroes)]
            .pivot(index="hero_id", columns="style", values=columns))
    wide.columns = [f"{style} {value}" for value, style in wide.columns]
    return wide.reset_index()


def _copula_sample(x: np.ndarray, rng) -> np.ndarray:
    """Draw data with the same marginals and rank correlations, no clusters.

    A Gaussian copula: each feature keeps its exact distribution (skew,
    zeros and all) and the features keep their correlation, but the joint
    distribution has a single mode, so any clusters found in it are cuts.
    """
    from scipy.stats import norm, rankdata

    n, p = x.shape
    # A constant feature has no correlation: keep it, copula the others
    varying = np.flatnonzero(x.max(axis=0) > x.min(axis=0))
    out = np.tile(x[0], (n, 1))
    if len(varying) < 2:
        return out
    scores = norm.ppf(np.column_stack(
        [(rankdata(x[:, j]) - 0.5) / n for j in varying]))
    draws = rng.multivariate_normal(np.zeros(len(varying)),
                                    np.corrcoef(scores, rowvar=False), n)
    ranks = np.clip((norm.cdf(draws) * n).astype(int), 0, n - 1)
    ordered = np.sort(x[:, varying], axis=0)
    for col, j in enumerate(varying):
        out[:, j] = ordered[ranks[:, col], col]
    return out


def cluster_null_test(sample: pd.DataFrame, k_of: pd.Series, names: dict,
                      draws: int = 19, seed: int = 42,
                      silhouette_rows: int = 1500) -> pd.DataFrame:
    """Are a hero's archetypes better separated than cuts of a continuum?

    For each hero, the Euclidean silhouette of the pipeline's archetype
    labels on the hero's sample is compared with the silhouette K-means
    reaches, with the same k, on ``draws`` cluster-free copula samples
    (``_copula_sample``). The p-value is the share of null silhouettes at
    least as large as the observed one, counting the observed value.
    """
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score

    rng = np.random.default_rng(seed)

    def standardize(a):
        """Z-scores per column; a constant column stays at zero."""
        spread = a.std(axis=0)
        return (a - a.mean(axis=0)) / np.where(spread > 0, spread, 1.0)

    def silhouette(data, labels):
        """Euclidean silhouette on a fixed-size random subsample."""
        return silhouette_score(data, labels, sample_size=silhouette_rows,
                                random_state=seed)

    rows = []
    for hero_id, k in k_of.items():
        hero = sample[sample["hero_id"] == hero_id].dropna(
            subset=list(config.FEATURES))
        x = hero[list(config.FEATURES)].to_numpy(dtype=float)
        observed = silhouette(standardize(x), hero["archetype"])
        null = []
        for _ in range(draws):
            fake = standardize(_copula_sample(x, rng))
            labels = KMeans(k, n_init=2, random_state=seed).fit_predict(fake)
            null.append(silhouette(fake, labels))
        rows.append({"hero": names.get(hero_id, hero_id), "k": k,
                     "silhouette": observed, "null_mean": np.mean(null),
                     "null_max": np.max(null),
                     "p_value": (1 + sum(v >= observed for v in null))
                     / (draws + 1)})
    return pd.DataFrame(rows)


# ------------------------------------------------------------ outcomes
def _with_fight(rates: pd.DataFrame, named: pd.DataFrame) -> pd.DataFrame:
    """Join each archetype's win rate to its label and profile."""
    columns = ["hero_id", "archetype", "style", "fight_score",
               "z_souls_per_min", "z_early_deaths"]
    return rates.merge(named[columns], on=["hero_id", "archetype"])


def mark_significant(rates: pd.DataFrame) -> pd.DataFrame:
    """Flag archetypes whose Wilson interval excludes the hero's rate."""
    return rates.assign(significant=(rates["ci_low"] > rates["hero_win_rate"])
                        | (rates["ci_high"] < rates["hero_win_rate"]))


def style_gaps(rates: pd.DataFrame, named: pd.DataFrame) -> pd.DataFrame:
    """Games-weighted mean win-rate gap of each playstyle label."""
    merged = _with_fight(rates, named)
    return (merged.groupby("style")
            .apply(lambda g: pd.Series({
                "archetypes": len(g), "players": g["games"].sum(),
                "weighted_gap": np.average(g["gap"], weights=g["games"])}),
                include_groups=False)
            .reset_index())


def largest_gaps(rates: pd.DataFrame, named: pd.DataFrame, names: dict,
                 count: int = 2) -> pd.DataFrame:
    """The archetypes with the largest negative and positive gaps."""
    merged = rates.merge(named[["hero_id", "archetype", "label"]],
                         on=["hero_id", "archetype"]).sort_values("gap")
    extremes = pd.concat([merged.head(count), merged.tail(count)])
    return extremes.assign(hero=extremes["hero_id"].map(names))[
        ["hero", "label", "win_rate", "hero_win_rate", "gap"]]


def start_lane_mix(lane_mix: pd.DataFrame, named: pd.DataFrame
                   ) -> pd.DataFrame:
    """Share of each playstyle's players that start in each lane."""
    lanes = lane_mix.merge(named[["hero_id", "archetype", "style"]],
                           on=["hero_id", "archetype"])
    counts = (lanes.groupby(["style", "assigned_lane"])["count"].sum()
              .unstack(fill_value=0))
    shares = counts.div(counts.sum(axis=1), axis=0)
    shares.columns = [f"Lane {c}" for c in shares.columns]
    return shares.reset_index()


def tier_summary(tier_rates: pd.DataFrame, named: pd.DataFrame
                 ) -> pd.DataFrame:
    """Gap of each hero's most and least aggressive archetype, by rank.

    The gap compares an archetype with its hero in the same rank tier and is
    averaged over heroes weighted by games. The standard error is the
    conservative binomial one (p = 0.5) and ignores the uncertainty of the
    hero's own tier rate.
    """
    totals = tier_rates.groupby(["tier", "hero_id"])[["wins", "games"]].sum()
    hero_rate = (totals["wins"] / totals["games"]).rename("hero_tier_rate")
    rates = tier_rates.join(hero_rate, on=["tier", "hero_id"])
    rates = rates.assign(gap=rates["win_rate"] - rates["hero_tier_rate"])
    by_hero = named.groupby("hero_id")["fight_score"]
    marked = rates.merge(pd.concat([
        named.loc[by_hero.idxmax(), ["hero_id", "archetype"]]
        .assign(kind="Most aggressive"),
        named.loc[by_hero.idxmin(), ["hero_id", "archetype"]]
        .assign(kind="Most passive")]), on=["hero_id", "archetype"])
    summary = (marked.assign(weighted=marked["gap"] * marked["games"])
               .groupby(["kind", "tier"])
               .agg(weighted=("weighted", "sum"), games=("games", "sum"))
               .reset_index())
    return summary.assign(gap=summary["weighted"] / summary["games"],
                          se=np.sqrt(0.25 / summary["games"]))


def fight_gap_fit(rates: pd.DataFrame, named: pd.DataFrame
                  ) -> tuple[float, float]:
    """Slope and intercept of win-rate gap (points) on fight score.

    Archetypes are weighted by their games (numpy.polyfit squares the
    square-root weights passed to it).
    """
    merged = rates.merge(named[["hero_id", "archetype", "fight_score"]],
                         on=["hero_id", "archetype"])
    slope, intercept = np.polyfit(merged["fight_score"],
                                  merged["gap"] * 100, 1,
                                  w=np.sqrt(merged["games"]))
    return float(slope), float(intercept)


def tier_table(tier_summary: pd.DataFrame, ranks: dict) -> pd.DataFrame:
    """Gaps (pp) and games of the most aggressive and passive archetypes."""
    wide = tier_summary.pivot(index="tier", columns="kind",
                              values=["gap", "games"])
    wide.columns = [f"{kind}: {'gap' if value == 'gap' else 'games'}"
                    for value, kind in wide.columns]
    gaps = [c for c in wide.columns if c.endswith("gap")]
    wide[gaps] = wide[gaps] * 100
    rank = wide.index.map(lambda t: ranks.get(t, t))
    return wide.reset_index().assign(tier=rank).rename(
        columns={"tier": "Rank"})


def _normal_two_sided(z: np.ndarray) -> np.ndarray:
    """Two-sided p-value of a standard normal statistic."""
    return np.array([math.erfc(abs(v) / math.sqrt(2)) for v in z])


def holm(p_values: np.ndarray) -> np.ndarray:
    """Holm (1979) step-down adjustment of a family of p-values."""
    p_values = np.asarray(p_values, dtype=float)
    order = np.argsort(p_values)
    m = len(p_values)
    stepped = np.maximum.accumulate((m - np.arange(m)) * p_values[order])
    adjusted = np.empty(m)
    adjusted[order] = np.minimum(stepped, 1.0)
    return adjusted


def archetype_tests(rates: pd.DataFrame, alpha: float = 0.05
                    ) -> pd.DataFrame:
    """Test each archetype's win rate against the rest of its hero.

    A pooled two-proportion z-test compares the archetype with the other
    players of the same hero, which (unlike the archetype-vs-hero check)
    keeps the two groups disjoint. The p-values are Holm-adjusted across
    all archetypes.
    """
    hero = rates.groupby("hero_id")[["games", "wins"]].transform("sum")
    rest_games = hero["games"] - rates["games"]
    rest_rate = (hero["wins"] - rates["wins"]) / rest_games
    pooled = hero["wins"] / hero["games"]
    se = np.sqrt(pooled * (1 - pooled)
                 * (1 / rates["games"] + 1 / rest_games))
    z = (rates["win_rate"] - rest_rate) / se
    p = _normal_two_sided(z.to_numpy())
    testable = np.isfinite(p)  # a hero with one archetype has no "rest"
    p_holm = np.full(len(p), np.nan)
    p_holm[testable] = holm(p[testable])
    return rates.assign(rest_win_rate=rest_rate,
                        difference=rates["win_rate"] - rest_rate, z=z,
                        p_value=p, p_holm=p_holm,
                        significant_holm=p_holm < alpha)


def tests_by_style(tests: pd.DataFrame, named: pd.DataFrame
                   ) -> pd.DataFrame:
    """Count Holm-significant archetypes, and their sign, per playstyle."""
    merged = tests.merge(named[["hero_id", "archetype", "style"]],
                         on=["hero_id", "archetype"])
    significant = merged["significant_holm"]
    return (merged.assign(
                above=significant & (merged["difference"] > 0),
                below=significant & (merged["difference"] < 0))
            .groupby("style")
            .agg(archetypes=("archetype", "size"),
                 significant=("significant_holm", "sum"),
                 above=("above", "sum"), below=("below", "sum"))
            .reset_index().sort_values("archetypes", ascending=False))


def binomial_sign_test(successes: int, trials: int) -> float:
    """Exact two-sided sign test p-value (success probability 1/2)."""
    tail = min(successes, trials - successes)
    p = sum(math.comb(trials, k) for k in range(tail + 1)) / 2 ** trials
    return min(1.0, 2 * p)


def aggressive_sign_test(rates: pd.DataFrame, named: pd.DataFrame) -> dict:
    """Does each hero's most aggressive archetype beat its hero's rate?"""
    merged = _with_fight(rates, named)
    top = merged.loc[merged.groupby("hero_id")["fight_score"].idxmax()]
    top = top[top["gap"] != 0]  # the sign test drops exact ties
    above = int((top["gap"] > 0).sum())
    return {"heroes": len(top), "above": above,
            "p_value": binomial_sign_test(above, len(top))}


def _weighted_corr(x: pd.Series, y: pd.Series, w: pd.Series) -> float:
    """Pearson correlation with observation weights."""
    cov = np.cov(x, y, aweights=w)
    return cov[0, 1] / np.sqrt(cov[0, 0] * cov[1, 1])


def gap_correlations(rates: pd.DataFrame, named: pd.DataFrame
                     ) -> pd.DataFrame:
    """Correlate each archetype's gap with its fight, soul and death z."""
    merged = _with_fight(rates, named)
    rows = []
    for column, label in [("fight_score", "Fight score"),
                          ("z_souls_per_min", "Souls per minute (z)"),
                          ("z_early_deaths", "Early deaths (z)")]:
        rows.append({
            "profile": label,
            "r": merged[column].corr(merged["gap"]),
            "r_weighted": _weighted_corr(merged[column], merged["gap"],
                                         merged["games"])})
    return pd.DataFrame(rows)


def _wls(design: np.ndarray, y: np.ndarray, w: np.ndarray
         ) -> tuple[np.ndarray, np.ndarray, float]:
    """Weighted least squares: coefficients, standard errors and R^2."""
    root = np.sqrt(w)
    xw, yw = design * root[:, None], y * root
    coef, *_ = np.linalg.lstsq(xw, yw, rcond=None)
    resid = yw - xw @ coef
    dof = len(y) - design.shape[1]
    cov = (resid @ resid / dof) * np.linalg.inv(xw.T @ xw)
    mean = np.average(y, weights=w)
    r2 = 1 - (resid @ resid) / np.sum(w * (y - mean) ** 2)
    return coef, np.sqrt(np.diag(cov)), r2


def gap_regression(rates: pd.DataFrame, named: pd.DataFrame
                   ) -> pd.DataFrame:
    """Regress the gap (pp) on fight score, soul rate, or both.

    Weighted by games. The archetypes of one hero are not independent
    (their weighted gaps sum to zero), so the standard errors are a guide,
    not an exact test.
    """
    merged = _with_fight(rates, named)
    y = merged["gap"].to_numpy() * 100
    w = merged["games"].to_numpy(dtype=float)
    specs = {"Fight score only": ["fight_score"],
             "Souls per minute only": ["z_souls_per_min"],
             "Both": ["fight_score", "z_souls_per_min"]}
    rows = []
    for model, terms in specs.items():
        design = np.column_stack([np.ones(len(y))]
                                 + [merged[t].to_numpy() for t in terms])
        coef, se, r2 = _wls(design, y, w)
        for term, b, s in zip(["intercept"] + terms, coef, se):
            rows.append({"model": model, "term": term, "coef": b, "se": s,
                         "t": b / s, "r2": r2})
    return pd.DataFrame(rows)


# -------------------------------------------------------------- models
def feature_group(name: str) -> str:
    """Map a model column name to its feature group."""
    if name.startswith("rank"):
        return "Rank"
    return GROUP_PREFIXES.get(name.split("_")[0], "Soul lead")


def group_shares(values: pd.Series, label: str) -> pd.DataFrame:
    """Sum feature values (indexed by column name) into group shares."""
    totals = values.groupby(values.index.map(feature_group)).sum()
    return ((totals / totals.sum()).rename(label).rename_axis("group")
            .reset_index().sort_values(label, ascending=False))


# Pairs of models whose test AUC is compared with the bootstrap
MODEL_COMPARISONS = [
    ("B_logistic", "A_logistic"), ("D_logistic", "C_logistic"),
    ("C_logistic", "A_logistic"), ("B_gbt", "A_gbt"), ("D_gbt", "C_gbt"),
    ("C_gbt", "A_gbt")]


def model_comparisons(predictions: pd.DataFrame) -> list:
    """``MODEL_COMPARISONS`` for the models present in ``predictions``.

    The tree learner is XGBoost in new runs (``_xgb`` columns) and Spark
    GBT in old runs or the fallback; model E is compared with C if fitted.
    """
    tree = "xgb" if "A_xgb" in predictions else "gbt"
    pairs = [(new.replace("_gbt", f"_{tree}"), base.replace("_gbt",
                                                             f"_{tree}"))
             for new, base in MODEL_COMPARISONS]
    pairs += [(f"E_{learner}", f"C_{learner}")
              for learner in ("logistic", tree)]
    return [pair for pair in pairs
            if pair[0] in predictions and pair[1] in predictions]


def most_played(hero_summary: pd.DataFrame, count: int | None = None
                ) -> list:
    """Hero IDs from the most to the least played (optionally the top)."""
    order = hero_summary.sort_values("rows", ascending=False)["hero_id"]
    return order.tolist()[:count]


def two_archetype_heroes(hero_ids, k_of: pd.Series, count: int = 2) -> list:
    """The first ``count`` of ``hero_ids`` that have two archetypes."""
    return [h for h in hero_ids if k_of[h] == 2][:count]


def comparison_label(comparison: str) -> str:
    """Turn "B_logistic vs A_logistic" into "B vs A (logistic regression)"."""
    new, base = comparison.split(" vs ")
    learner = {"logistic": "logistic regression", "gbt": "boosted trees",
               "xgb": "XGBoost"}[new.split("_")[1]]
    return f"{new.split('_')[0]} vs {base.split('_')[0]} ({learner})"


def _feature_sets(columns) -> dict:
    """The model columns of feature sets A to D (as in predict.MODELS)."""
    base = ["rank_diff", "rank_mean"] + [
        c for c in columns if c.startswith(("h_", "b_"))]
    archetypes = [c for c in columns if c.startswith("a_")]
    # The soul-lead column was renamed when the snapshot became a setting
    lead = [c for c in columns if c.startswith("souls_lead")][:1]
    return {"A": base, "B": base + archetypes,
            "C": base + lead,
            "D": base + lead + archetypes}


def penalty_sensitivity(results, penalties=(0.001, 0.003, 0.01, 0.03, 0.1)
                        ) -> pd.DataFrame:
    """Test AUC of feature sets A to D over a range of L2 penalties.

    Refits logistic regression with scikit-learn on the training sample the
    pipeline saved and scores it on the saved test sample. With
    standardized features and ``C = 1 / (penalty * n)``, scikit-learn's
    objective matches Spark's mean log loss plus ``penalty / 2`` times the
    squared coefficients, so ``penalty = 0.01`` approximates the pipeline.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    train = report.load_parquet(results, "train_sample")
    test = report.load_parquet(results, "test_sample")
    sets = _feature_sets(train.columns)
    rows = []
    for penalty in penalties:
        row = {"penalty": penalty}
        for name, columns in sets.items():
            model = make_pipeline(StandardScaler(), LogisticRegression(
                C=1 / (penalty * len(train)), max_iter=2000))
            model.fit(train[columns], train["label"])
            row[name] = roc_auc_score(
                test["label"], model.predict_proba(test[columns])[:, 1])
        rows.append(row)
    table = pd.DataFrame(rows)
    return table.assign(b_minus_a=table["B"] - table["A"],
                        d_minus_c=table["D"] - table["C"])


def _stage_dir(model_dir: Path, kind: str) -> Path:
    """Folder of the saved pipeline stage whose name contains ``kind``."""
    return next(p for p in (model_dir / "stages").iterdir() if kind in p.name)


def load_spark_gbt(model_dir) -> tuple[list[str], dict]:
    """Read a saved Spark GBT pipeline into SHAP's tree format, without Spark.

    Spark saves each tree as Parquet rows (one per node) and each tree's
    weight separately. SHAP's TreeExplainer accepts the same trees as
    arrays: a node goes left when ``x[feature] <= threshold``, as in
    Spark's continuous splits. Leaf values are scaled by the tree weight,
    so the explained output is Spark's raw margin; the predicted
    probability of a Team 0 win is ``1 / (1 + exp(-2 * margin))``.
    Returns the model's input columns and the SHAP model dictionary.
    """
    import json

    import pyarrow.parquet as pq

    model_dir = Path(model_dir)
    assembler = _stage_dir(model_dir, "VectorAssembler") / "metadata"
    meta = json.loads(next(assembler.glob("part-*")).read_text())
    columns = meta["paramMap"]["inputCols"]
    booster = _stage_dir(model_dir, "GBT")
    weights = (pq.read_table(booster / "treesMetadata").to_pandas()
               .set_index("_1")["_3"])
    nodes = pq.read_table(booster / "data").to_pandas()
    trees = []
    for tree_id, group in nodes.groupby("treeID"):
        data = pd.DataFrame(list(group["nodeData"])).sort_values("id")
        position = {node: i for i, node in enumerate(data["id"])}
        left = [position.get(c, -1) for c in data["leftChild"]]
        right = [position.get(c, -1) for c in data["rightChild"]]
        splits = pd.DataFrame(list(data["split"]))
        if (splits["numCategories"] > 0).any():
            raise ValueError("categorical splits are not supported")
        leaf = np.array(left) < 0
        trees.append({
            "children_left": np.array(left),
            "children_right": np.array(right),
            "children_default": np.array(left),
            "features": np.where(leaf, -1, splits["featureIndex"]),
            "thresholds": np.array([t[0] if len(t) else 0.0 for t in
                                    splits["leftCategoriesOrThreshold"]]),
            "values": (data["prediction"].to_numpy()
                       * weights[tree_id]).reshape(-1, 1),
            "node_sample_weight": data["rawCount"].to_numpy(dtype=float)})
    return columns, {"trees": trees, "base_offset": 0.0,
                     "tree_output": "raw_value"}


def _xgb_shap(model_file: Path, test: pd.DataFrame, rows: int) -> tuple:
    """SHAP values (log-odds) of a saved XGBoost booster on test rows.

    XGBoost computes exact TreeSHAP itself (``pred_contribs``); the last
    column it returns is the bias term and is dropped. Returns the model's
    input columns, the SHAP values and the input matrix.
    """
    import xgboost as xgb

    booster = xgb.Booster()
    booster.load_model(str(model_file))
    columns = booster.feature_names
    x_test = test[columns].to_numpy(dtype=float)[:rows]
    contribs = booster.predict(xgb.DMatrix(x_test, feature_names=columns),
                               pred_contribs=True)
    return columns, contribs[:, :-1], x_test


class ShapResult(NamedTuple):
    """SHAP values of the test rows, with the inputs needed to plot them."""
    values: np.ndarray
    data: np.ndarray
    labels: list
    shares: pd.DataFrame


def shap_summary(results, names: dict, rows: int = 5000) -> ShapResult:
    """SHAP values (log-odds) of the full boosted-tree model on test matches.

    Uses the saved XGBoost model if present, otherwise the saved Spark GBT
    model, read directly from its files, so neither Spark nor Java is
    needed. ``shares`` sums the mean absolute SHAP value of each
    feature group.
    """
    test = report.load_parquet(results, "test_sample")
    xgb_file = Path(results) / "models" / "xgb_full" / "model.json"
    if xgb_file.exists():
        columns, values, x_test = _xgb_shap(xgb_file, test, rows)
    else:  # Spark GBT (older runs, or the fallback without xgboost)
        import shap

        columns, model = load_spark_gbt(Path(results) / "models" /
                                        "gbt_full")
        x_test = test[columns].to_numpy(dtype=float)[:rows]
        # TreeExplainer explains Spark's raw margin, which is half the
        # log-odds of a Team 0 win, so double it
        values = 2 * shap.TreeExplainer(model).shap_values(x_test)
    mean_abs = pd.Series(np.abs(values).mean(axis=0), index=columns)
    return ShapResult(values, x_test,
                      [report.readable_feature(f, names) for f in columns],
                      group_shares(mean_abs, "share"))


# -------------------------------------------- clustered gaps and windows
def significant_gaps(gaps: pd.DataFrame) -> pd.Series:
    """Archetypes whose match-clustered 95% interval excludes zero.

    With a q-value column (``q``, ``q_value`` or ``fdr_q``) the
    Benjamini-Hochberg q must also be below 0.05.
    """
    flag = (gaps["gap_low"] > 0) | (gaps["gap_high"] < 0)
    q_col = next((c for c in ("q", "q_value", "fdr_q") if c in gaps), None)
    if q_col:
        flag &= gaps[q_col] < 0.05
    return flag


def ranked_gaps(gaps: pd.DataFrame) -> pd.DataFrame:
    """The ranked rows of ``archetype_gaps_cluster`` (the main sample)."""
    if "ranked" not in gaps:
        return gaps
    return gaps[gaps["ranked"].astype(bool)]


def queue_gaps(gaps: pd.DataFrame) -> pd.DataFrame:
    """Significant and positive gaps in ranked and unranked matches."""
    flagged = gaps.assign(
        sig=significant_gaps(gaps), pos=gaps["gap"] > 0,
        branch=gaps["ranked"].astype(bool).map(
            {True: "Ranked (main)", False: "Unranked"}))
    rows = []
    for branch, group in flagged.groupby("branch"):
        rows.append({"Matches": branch, "Archetypes": len(group),
                     "Significant": int(group["sig"].sum()),
                     "Significant and positive":
                         int((group["sig"] & group["pos"]).sum()),
                     "Median |gap|": group["gap"].abs().median()})
    return pd.DataFrame(rows)


def shared_gaps(shared: pd.DataFrame) -> pd.DataFrame:
    """Games-weighted mean gap of each pooled shared archetype."""
    group = ["ranked"] if "ranked" in shared else []
    rows = []
    for keys, part in shared.groupby(group + ["shared_archetype"]):
        keys = keys if isinstance(keys, tuple) else (keys,)
        row = dict(zip(group + ["shared_archetype"], keys))
        row.update({"games": part["games"].sum(),
                    "gap": np.average(part["gap"], weights=part["games"]),
                    "heroes": part["hero_id"].nunique()})
        rows.append(row)
    out = pd.DataFrame(rows)
    if "ranked" in out:
        out["ranked"] = out["ranked"].map({True: "Ranked",
                                           False: "Unranked"})
    return out


class ChanceCriterion(NamedTuple):
    """Proportional chance criterion of a test set and each model's verdict.

    ``share`` is the share of Team 0 wins p, ``pcc`` = p^2 + (1 - p)^2,
    ``bar`` = 1.25 x PCC, and ``models`` has each model's accuracy and
    whether it reaches the bar.
    """

    share: float
    matches: int
    pcc: float
    bar: float
    models: pd.DataFrame


def chance_criterion(predictions: pd.DataFrame, metrics: pd.DataFrame
                     ) -> ChanceCriterion:
    """PCC from the test labels and the 1.25 x PCC accuracy bar."""
    p = predictions["label"].mean()
    pcc = p ** 2 + (1 - p) ** 2
    bar = 1.25 * pcc
    models = metrics[["model", "learner", "accuracy"]].copy()
    models["clears"] = models["accuracy"] >= bar
    return ChanceCriterion(p, len(predictions), pcc, bar, models)


def window_k(hero_6: pd.DataFrame, hero_9: pd.DataFrame) -> pd.DataFrame:
    """Archetypes per hero at 6:00 (``k6``) and 9:00 (``k9``)."""
    return (hero_6.set_index("hero_id")["k"].rename("k6").to_frame()
            .join(hero_9.set_index("hero_id")["k"].rename("k9")))


class StyleGaps(NamedTuple):
    """Ranked archetype gaps of one run, summarized by playstyle."""

    by_style: pd.DataFrame
    aggressive_beats: int
    heroes: int
    significant: int
    archetypes: int


def gap_by_style(results, gaps: pd.DataFrame) -> StyleGaps:
    """Weighted gap and significant count per style, for one run.

    ``results`` is the run's folder (its own archetype profiles name the
    archetypes); ``gaps`` is its ``archetype_gaps_cluster`` table.
    """
    named = report.name_archetypes(report.load_table(results,
                                                     "archetype_profiles"))
    ranked = ranked_gaps(gaps).merge(
        named[["hero_id", "archetype", "style", "fight_score"]],
        on=["hero_id", "archetype"], how="left")
    rows = []
    for style, part in ranked.groupby("style"):
        rows.append({"style": style, "archetypes": len(part),
                     "gap": np.average(part["gap"], weights=part["games"]),
                     "significant": int(part["significant"].sum())})
    top = ranked.loc[ranked.groupby("hero_id")["fight_score"].idxmax()]
    return StyleGaps(pd.DataFrame(rows), int((top["gap"] > 0).sum()),
                     len(top), int(ranked["significant"].sum()), len(ranked))
