"""The report's tables, ready to display.

Each function takes results that the notebook has loaded and returns a
``Table``: the frame with readable column names and the number format of
each column. The notebook shows one with ``table(*tables.name(...))``.
"""
from __future__ import annotations

from typing import NamedTuple

import pandas as pd

from . import analysis, config


class Table(NamedTuple):
    """A frame to display and the number format of its columns."""
    frame: pd.DataFrame
    formats: dict


# --------------------------------------------------------------- raw data
def raw_facts(profile: dict) -> Table:
    """Size and time span of the raw data (Table 1)."""
    frame = pd.DataFrame({
        "Quantity": ["Files", "Size", "Player-match rows", "Matches",
                     "Columns", "First match (UTC)", "Last match (UTC)"],
        "Value": [f"{profile['files']:,}", f"{profile['bytes'] / 1e9:.1f} GB",
                  f"{profile['rows']:,}", f"{profile['matches']:,}",
                  f"{profile['columns']}", str(profile["first_match"])[:16],
                  str(profile["last_match"])[:16]]})
    return Table(frame, {})


def modes(raw_modes: pd.DataFrame) -> Table:
    """Rows and matches per match and game mode."""
    return Table(raw_modes.rename(columns={
        "match_mode": "Match mode", "game_mode": "Game mode", "rows": "Rows",
        "matches": "Matches", "share_of_rows": "Share of rows"}),
        {"Rows": "{:,}", "Matches": "{:,}", "Share of rows": "{:.1%}"})


def column_families(columns: pd.DataFrame) -> Table:
    """Raw columns grouped by name prefix."""
    return Table(analysis.column_families(columns).rename(columns={
        "family": "Column family", "columns": "Columns",
        "arrays": "Array or map columns", "mean_length": "Mean array length",
        "with_nulls": "Columns with nulls"}),
        {"Mean array length": "{:.1f}"})


KEY_NUMBERS = ["duration_s", "average_badge", "kills", "deaths", "assists",
               "net_worth", "last_hits", "denies", "player_level"]


def key_numbers(columns: pd.DataFrame) -> Table:
    """Summary statistics of the main numeric raw columns."""
    numeric = columns[columns["column"].isin(KEY_NUMBERS)]
    return Table(
        numeric[["column", "type", "nulls", "mean", "sd", "min", "max"]]
        .rename(columns={"column": "Column", "type": "Type", "nulls": "Nulls",
                         "mean": "Mean", "sd": "Std. dev.", "min": "Min",
                         "max": "Max"}),
        {"Nulls": "{:,}", "Mean": "{:,.1f}", "Std. dev.": "{:,.1f}",
         "Min": "{:,.0f}", "Max": "{:,.0f}"})


CATEGORY_COLUMNS = ["match_outcome", "winning_team", "team",
                    "player_match_outcome", "not_scored", "low_pri_pool",
                    "new_player_pool", "ranked_type"]


def categories(raw_categories: pd.DataFrame) -> Table:
    """Value counts of the categorical columns used by the filters."""
    picked = raw_categories[raw_categories["column"].isin(CATEGORY_COLUMNS)]
    return Table(picked.rename(columns={
        "column": "Column", "value": "Value", "rows": "Rows",
        "share": "Share of rows"}),
        {"Rows": "{:,}", "Share of rows": "{:.2%}"})


def nulls(columns: pd.DataFrame) -> Table:
    """Raw columns that contain nulls."""
    frame = columns.loc[columns["nulls"] > 0,
                        ["column", "type", "nulls", "null_share"]]
    return Table(frame.rename(columns={
        "column": "Column", "type": "Type", "nulls": "Null rows",
        "null_share": "Share of rows"}),
        {"Null rows": "{:,}", "Share of rows": "{:.1%}"})


def empty_arrays(columns: pd.DataFrame, top: int = 12) -> Table:
    """Array columns most often empty."""
    frame = (columns.loc[columns["empty"].fillna(0) > 0,
                         ["column", "empty_share", "length"]]
             .sort_values("empty_share", ascending=False).head(top))
    return Table(frame.rename(columns={
        "column": "Column", "empty_share": "Share of rows empty",
        "length": "Mean length"}),
        {"Share of rows empty": "{:.1%}", "Mean length": "{:.1f}"})


def raw_columns(columns: pd.DataFrame) -> Table:
    """Profile of every raw column (appendix)."""
    return Table(columns.drop(columns=["family", "kind", "rows"]),
                 {"nulls": "{:,}", "empty": "{:,.0f}", "length": "{:.1f}",
                  "distinct": "{:,.0f}", "mean": "{:,.3g}", "sd": "{:,.3g}",
                  "min": "{:,.3g}", "max": "{:,.3g}", "null_share": "{:.1%}",
                  "empty_share": "{:.1%}"})


# ---------------------------------------------------------- cleaned data
def funnel(steps: pd.DataFrame, raw_rows: int) -> Table:
    """Rows and matches kept after each filtering step."""
    frame = steps.assign(share_of_raw=steps["rows"] / raw_rows)
    names = {
        "step": "Step (applied in order)", "rows": "Rows kept",
        "matches": "Matches kept", "rows_ranked": "Ranked rows",
        "rows_unranked": "Unranked rows", "matches_ranked": "Ranked matches",
        "matches_unranked": "Unranked matches",
        "share_of_previous": "% of previous step",
        "share_of_first": "% of first step",
        "share_of_ranked": "% of ranked rows",
        "share_of_raw": "% of raw rows"}
    counts = ("Rows kept", "Matches kept", "Ranked rows", "Unranked rows",
              "Ranked matches", "Unranked matches")
    shares = ("% of previous step", "% of first step", "% of ranked rows",
              "% of raw rows")
    frame = frame.rename(columns=names)
    # Older results have only the ranked branch, so format what is present
    return Table(frame, {c: "{:,}" for c in counts if c in frame}
                 | {c: "{:.2%}" for c in shares if c in frame})


FEATURE_NAMES = config.FEATURE_LABELS | {
    "heal_others_per_min": "Team healing per minute (log scale)",
    "self_heal_per_min": "Self-healing per minute (log scale)",
    "rank_flat": "Pre-match rank (rank_flat)"}


def feature_summary(filtered: pd.DataFrame, summary: pd.DataFrame
                    ) -> Table:
    """Nulls and summary statistics of every early-game feature."""
    stats = summary.set_index("summary").apply(pd.to_numeric,
                                               errors="coerce").T
    stats.insert(0, "Nulls", filtered.set_index("column")["nulls"])
    return Table(stats.rename(index=FEATURE_NAMES).reset_index()
                 .rename(columns={"index": "Feature"}),
                 {c: "{:,.3f}" for c in stats.columns if c != "count"}
                 | {"count": "{:,.0f}", "Nulls": "{:,}"})


def side_balance(balance: pd.DataFrame) -> Table:
    """Team 0 win rate overall and by group, with Wilson intervals."""
    return Table(analysis.side_balance(balance).rename(columns={
        "matches": "Group", "games": "Matches", "wins": "Team 0 wins",
        "win_rate": "Team 0 win rate", "ci_low": "95% CI low",
        "ci_high": "95% CI high"}),
        {"Matches": "{:,}", "Team 0 wins": "{:,}",
         "Team 0 win rate": "{:.2%}", "95% CI low": "{:.2%}",
         "95% CI high": "{:.2%}"})


# ------------------------------------------------------------ archetypes
def k_summary(k_table: pd.DataFrame) -> Table:
    """Median silhouette and stability for each k."""
    return Table(analysis.k_summary(k_table).rename(columns={
        "silhouette": "Median silhouette",
        "stability": "Median stability (ARI)",
        "stable_share": "Heroes where k is stable"}),
        {"Median silhouette": "{:.3f}", "Median stability (ARI)": "{:.3f}",
         "Heroes where k is stable": "{:.0%}"})


def styles(named: pd.DataFrame) -> Table:
    """Archetypes, heroes and fight score per playstyle label."""
    return Table(analysis.style_summary(named).rename(columns={
        "style": "Playstyle label", "archetypes": "Archetypes",
        "heroes": "Heroes", "mean_share": "Mean share of hero's players",
        "fight_score": "Mean fight score"}),
        {"Mean share of hero's players": "{:.0%}",
         "Mean fight score": "{:+.2f}"})


def robustness(checks: pd.DataFrame) -> Table:
    """K-means compared with HDBSCAN and the Gaussian mixture."""
    ari = ["ari_kmeans_hdbscan", "ari_kmeans_gmm"]
    frame = checks.assign(**{c: checks[c].round(2) + 0.0  # no "-0.00"
                             for c in ari})
    return Table(frame.rename(columns={
        "hero": "Hero", "k": "K-means k", "sample": "Players in sample",
        "hdbscan_clusters": "HDBSCAN clusters",
        "noise_share": "HDBSCAN noise share",
        "ari_kmeans_hdbscan": "ARI K-means vs HDBSCAN",
        "ari_kmeans_gmm": "ARI K-means vs GMM"}),
        {"Players in sample": "{:,}", "HDBSCAN noise share": "{:.0%}",
         "ARI K-means vs HDBSCAN": "{:.2f}", "ARI K-means vs GMM": "{:.2f}"})


def hdbscan_clusters(embeddings: dict, names: dict,
                     min_z: float = 1.0) -> Table:
    """HDBSCAN clusters that stand out in healing (Table 16).

    Only the clusters whose self-healing or team healing is at least
    ``min_z`` standard deviations from their hero's sample mean are shown:
    the groups the text discusses. Noise (cluster -1) and the main body of
    each hero are left out.
    """
    frame = analysis.hdbscan_profiles(embeddings, names)
    frame = frame[(frame["cluster"] >= 0)
                  & ((frame["self_heal_z"].abs() >= min_z)
                     | (frame["heal_others_z"].abs() >= min_z))]
    return Table(frame.reset_index(drop=True).rename(columns={
        "hero": "Hero", "cluster": "HDBSCAN cluster",
        "share": "Share of sample", "archetypes": "K-means archetypes in it",
        "self_heal_z": "Self-healing (z)",
        "heal_others_z": "Team healing (z)"}),
        {"Share of sample": "{:.0%}", "Self-healing (z)": "{:+.2f}",
         "Team healing (z)": "{:+.2f}"})


def null_test(result: pd.DataFrame, top: int = 10) -> Table:
    """Archetype silhouette against cluster-free cuts (Table 17).

    Shows the ``top`` heroes with the largest excess over the null mean;
    the summary lines printed under the table cover all heroes.
    """
    excess = result["silhouette"] - result["null_mean"]
    frame = (result.assign(excess=excess)
             .sort_values("excess", ascending=False).head(top)
             .reset_index(drop=True))
    return Table(frame.rename(columns={
        "hero": "Hero", "k": "k", "silhouette": "Archetype silhouette",
        "null_mean": "Null mean", "null_max": "Null maximum",
        "p_value": "p-value", "excess": "Excess over null mean"}),
        {"Archetype silhouette": "{:.3f}", "Null mean": "{:.3f}",
         "Null maximum": "{:.3f}", "p-value": "{:.2f}",
         "Excess over null mean": "{:+.3f}"})


# -------------------------------------------------------------- outcomes
def style_gaps(rates: pd.DataFrame, named: pd.DataFrame,
               tests: pd.DataFrame) -> Table:
    """Weighted gap and Holm-tested archetypes per playstyle label."""
    frame = analysis.style_gaps(rates, named).merge(
        analysis.tests_by_style(tests, named).drop(columns="archetypes"),
        on="style")
    frame = (frame.assign(weighted_gap=frame["weighted_gap"] * 100)
             .sort_values("archetypes", ascending=False))
    return Table(frame.rename(columns={
        "style": "Playstyle label", "archetypes": "Archetypes",
        "players": "Player-match rows",
        "weighted_gap": "Weighted mean gap (points)",
        "significant": "Significant (Holm)", "above": "Above rest of hero",
        "below": "Below rest of hero"}),
        {"Player-match rows": "{:,.0f}",
         "Weighted mean gap (points)": "{:+.2f}", "Archetypes": "{:.0f}"})


def gap_correlations(rates: pd.DataFrame, named: pd.DataFrame) -> Table:
    """Correlation of each profile feature with the win-rate gap."""
    return Table(analysis.gap_correlations(rates, named).rename(columns={
        "profile": "Archetype profile", "r": "Correlation with gap",
        "r_weighted": "Games-weighted correlation"}),
        {"Correlation with gap": "{:.3f}",
         "Games-weighted correlation": "{:.3f}"})


def gap_regression(rates: pd.DataFrame, named: pd.DataFrame) -> Table:
    """Regressions of the win-rate gap on the archetype profile."""
    result = analysis.gap_regression(rates, named)
    return Table(result[result["term"] != "intercept"].rename(columns={
        "model": "Model", "term": "Term", "coef": "Coefficient (pp)",
        "se": "Std. error", "t": "t", "r2": "R²"}),
        {"Coefficient (pp)": "{:+.2f}", "Std. error": "{:.2f}",
         "t": "{:.1f}", "R²": "{:.3f}"})


def tiers(tier_summary: pd.DataFrame, ranks: dict) -> Table:
    """Gaps of the most and least aggressive archetypes by rank."""
    return Table(analysis.tier_table(tier_summary, ranks),
                 {"Most aggressive: gap": "{:+.2f}",
                  "Most passive: gap": "{:+.2f}",
                  "Most aggressive: games": "{:,.0f}",
                  "Most passive: games": "{:,.0f}"})


def start_lanes(lane_mix: pd.DataFrame, named: pd.DataFrame) -> Table:
    """Starting lane of each playstyle label."""
    frame = analysis.start_lane_mix(lane_mix, named)
    return Table(frame.rename(columns={"style": "Playstyle label"}),
                 {c: "{:.1%}" for c in frame.columns if c.startswith("Lane")})


# ---------------------------------------------------------------- models
def models(metrics: pd.DataFrame) -> Table:
    """Size and test scores of every match model."""
    return Table(
        metrics[["model", "learner", "features", "train_matches",
                 "test_matches", "auc", "accuracy", "log_loss"]]
        .rename(columns={"model": "Model", "learner": "Learner",
                         "features": "Features", "train_matches": "Train",
                         "test_matches": "Test", "auc": "AUC",
                         "accuracy": "Accuracy", "log_loss": "Log loss"}),
        {"Train": "{:,}", "Test": "{:,}", "AUC": "{:.4f}",
         "Accuracy": "{:.4f}", "Log loss": "{:.4f}"})


def auc_gains(gains: pd.DataFrame) -> Table:
    """Bootstrap AUC gains between pairs of models."""
    frame = gains.assign(
        comparison=gains["comparison"].map(analysis.comparison_label))
    return Table(frame.rename(columns={
        "comparison": "Comparison", "auc_gain": "AUC gain",
        "ci_low": "95% CI low", "ci_high": "95% CI high"}),
        {"AUC gain": "{:+.4f}", "95% CI low": "{:+.4f}",
         "95% CI high": "{:+.4f}"})


def penalty_sensitivity(sensitivity: pd.DataFrame) -> Table:
    """Test AUC of the logistic models for several L2 penalties."""
    return Table(sensitivity.rename(columns={
        "penalty": "L2 penalty", "b_minus_a": "B - A", "d_minus_c": "D - C"}),
        {"L2 penalty": "{:g}", "A": "{:.4f}", "B": "{:.4f}", "C": "{:.4f}",
         "D": "{:.4f}", "B - A": "{:+.4f}", "D - C": "{:+.4f}"})


def importance_groups(importances: pd.DataFrame) -> Table:
    """Share of split gain per feature group."""
    shares = analysis.group_shares(
        importances.set_index("feature")["importance"], "importance")
    return Table(shares.rename(columns={
        "group": "Feature group", "importance": "Share of split gain"}),
        {"Share of split gain": "{:.1%}"})


def shap_groups(shares: pd.DataFrame) -> Table:
    """Share of mean absolute SHAP value per feature group."""
    return Table(shares.rename(columns={
        "group": "Feature group", "share": "Share of mean |SHAP|"}),
        {"Share of mean |SHAP|": "{:.1%}"})


# ------------------------------------------------- final-run additions
def pooled_criteria(pooled: dict) -> Table:
    """The pre-set existence criteria for shared playstyles (Table 18)."""
    summary, nulls = pooled["summary"], pooled["nulls"]
    agree = summary["agreement"]
    nulls = nulls[nulls["k"] == summary["chosen_k"]]
    rows = [{"Criterion": f"Silhouette above 95th percentile of {r.null} "
                          "null", "Value": r.real, "Threshold": r.null_p95,
             "Met": "yes" if r.exceeds_p95 else "no"}
            for r in nulls.itertuples()]
    for label, value, threshold in [
            ("Half-sample ARI", summary["half_sample_ari"], 0.6),
            ("ARI, K-means vs Gaussian mixture", agree["ari_kmeans_vs_gmm"],
             0.5),
            ("ARI, K-means vs HDBSCAN", agree["ari_kmeans_vs_hdbscan"],
             0.5)]:
        rows.append({"Criterion": label, "Value": value,
                     "Threshold": threshold,
                     "Met": "yes" if value >= threshold else "no"})
    rows.append({"Criterion": "ARI, pooled vs per-hero archetypes "
                              "(median over heroes)",
                 "Value": agree["ari_pooled_vs_hero_archetype_median"],
                 "Threshold": float("nan"), "Met": ""})
    return Table(pd.DataFrame(rows), {"Value": "{:.3f}",
                                      "Threshold": "{:.3f}"})


def fight_control(control: pd.DataFrame) -> Table:
    """Fight-score coefficient without and with the soul lead (Table 23)."""
    return Table(control.rename(columns={
        "model": "Model", "fight_score": "Fight-score coefficient",
        "lead": "Soul-lead coefficient"}),
        {"Fight-score coefficient": "{:+.4f}",
         "Soul-lead coefficient": "{:+.2e}"})


def queue_gaps(gaps: pd.DataFrame) -> Table:
    """Per-hero gaps in ranked and unranked matches (Table 24)."""
    return Table(analysis.queue_gaps(gaps),
                 {"Archetypes": "{:.0f}", "Significant": "{:.0f}",
                  "Significant and positive": "{:.0f}",
                  "Median |gap|": "{:.2%}"})


def shared_gaps(shared: pd.DataFrame) -> Table:
    """Weighted gap of each pooled shared archetype (Table 25)."""
    return Table(analysis.shared_gaps(shared).rename(columns={
        "ranked": "Matches", "shared_archetype": "Shared archetype",
        "games": "Games", "gap": "Weighted mean gap", "heroes": "Heroes"}),
        {"Games": "{:,.0f}", "Weighted mean gap": "{:+.2%}",
         "Heroes": "{:.0f}"})


def paired_gains(paired: pd.DataFrame) -> Table:
    """Paired bootstrap AUC differences against model A (Table 29)."""
    return Table(paired, {c: "{:.4f}" for c in paired.columns
                          if c not in ("base", "other")})


def log_loss(metrics: pd.DataFrame) -> Table:
    """AUC and log loss of every model and learner (Table 30)."""
    return Table(metrics[["model", "learner", "auc", "log_loss"]].rename(
        columns={"model": "Model", "learner": "Learner", "auc": "AUC",
                 "log_loss": "Log loss"}),
        {"AUC": "{:.4f}", "Log loss": "{:.4f}"})


PERMUTATION_GROUPS = {"archetypes": "Archetypes", "early_lead": "Soul lead",
                      "heroes": "Heroes", "rank": "Rank", "bans": "Bans"}


def permutation(permutation: pd.DataFrame) -> Table:
    """AUC drop when each feature group is shuffled (Table 33).

    One row per feature group and one column per model and learner, so the
    drops of a group can be read across models.
    """
    frame = permutation.assign(
        column=permutation["model"].str[0] + ", "
        + permutation["learner"].map({"logistic": "logistic"}).fillna(
            "XGBoost"))
    frame = frame.pivot(index="group", columns="column", values="auc_drop")
    order = [g for g in PERMUTATION_GROUPS if g in frame.index]
    columns = sorted(frame.columns,
                     key=lambda c: (c[0], c.endswith("XGBoost")))
    frame = frame.loc[order, columns].rename(index=PERMUTATION_GROUPS)
    frame = frame.rename_axis("Feature group (AUC drop)").reset_index()
    frame.columns.name = None
    return Table(frame, {c: "{:.4f}" for c in frame.columns[1:]})


LOCATION_COLUMNS = {"lane_frac": ("In own lane", "{:.3f}"),
                    "path_len": ("Distance (map units)", "{:,.0f}"),
                    "center_frac": ("Near centre", "{:.3f}"),
                    "opp_frac": ("Opponents' half", "{:.3f}")}


def location(location: pd.DataFrame, min_players: int = 50) -> Table:
    """Replay location metrics per archetype, all heroes (Table 34).

    One row per archetype with at least ``min_players`` replay players and
    one column per metric, each cell the mean with its 95% bootstrap
    interval.
    """
    top = location[(location["hero_id"].astype(str) == "all")
                   & (location["scheme"] == "archetype")
                   & ~location["archetype"].astype(str).str.contains(" - ")
                   & (location["n_players"] >= min_players)]
    rows = []
    for archetype, part in top.groupby("archetype", sort=False):
        row = {"Archetype": archetype,
               "Players": f"{int(part['n_players'].iloc[0]):,}"}
        for metric, (label, fmt) in LOCATION_COLUMNS.items():
            m = part[part["metric"] == metric]
            if len(m):
                m = m.iloc[0]
                row[label] = (f"{fmt.format(m['mean'])} "
                              f"[{fmt.format(m['ci_lo'])}, "
                              f"{fmt.format(m['ci_hi'])}]")
        rows.append(row)
    frame = pd.DataFrame(rows)
    return Table(frame.sort_values("Archetype").reset_index(drop=True), {})


def window_models(metrics: pd.DataFrame, w_metrics: pd.DataFrame) -> Table:
    """Every model at the 6:00 and the 9:00 window side by side (Table 35)."""
    def by_letter(frame):
        """Metrics keyed by model letter (A to E) instead of full name."""
        out = frame[["model", "learner", "auc", "accuracy", "log_loss"]]
        return out.assign(Model=out["model"].str[0]).drop(columns="model")
    both = by_letter(metrics).merge(by_letter(w_metrics),
                                    on=["Model", "learner"],
                                    suffixes=(" 6:00", " 9:00"))
    names = {"learner": "Learner"}
    for window in ("6:00", "9:00"):
        names.update({f"auc {window}": f"AUC {window}",
                      f"accuracy {window}": f"Accuracy {window}",
                      f"log_loss {window}": f"Log loss {window}"})
    both = both.rename(columns=names)[
        ["Model", "Learner", "AUC 6:00", "AUC 9:00", "Accuracy 6:00",
         "Accuracy 9:00", "Log loss 6:00", "Log loss 9:00"]]
    return Table(both, {c: ("{:.1%}" if c.startswith("Accuracy")
                            else "{:.4f}")
                        for c in both.columns if c not in ("Model",
                                                           "Learner")})
