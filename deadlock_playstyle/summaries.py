"""Short text summaries that the notebook prints under its figures.

Each function returns the lines to print, so the numbers quoted in the
report's prose come from one place and the notebook cells stay short.
"""
from __future__ import annotations

import pandas as pd

from . import analysis


def days(match_days: pd.DataFrame) -> list[str]:
    """Coverage of the kept matches by day (Figure 5a)."""
    d = analysis.matches_per_day(match_days)
    return [
        f"{d['days']} days with matches, {d['first']} to {d['last']}; fully "
        f"covered: {d['dense_from']} to {d['dense_to']} ({d['dense_min']:,} "
        f"to {d['dense_max']:,} matches a day, median "
        f"{d['dense_median']:,.0f})",
        "Thin days: " + ", ".join(f"{day} ({count:,})" for day, count in
                                  zip(d["thin"]["day"], d["thin"]["count"])),
        "Dates without matches: "
        + (", ".join(map(str, d["missing"])) or "none")]


def two_styles(named: pd.DataFrame) -> list[str]:
    """Heroes split into one Laner and one Fighter archetype (Figure 7)."""
    pairs = analysis.two_style_profiles(named)
    styles_of = named.groupby("hero_id")["style"].agg(set)
    both = styles_of.map(lambda s: {"Laner", "Fighter"} <= s).sum()
    return [
        f"{len(pairs)} heroes split into just one Laner and one Fighter "
        f"archetype (k = 2). Laner share of players: "
        f"{pairs['Laner share'].min():.0%} to "
        f"{pairs['Laner share'].max():.0%}; Laner lane-share z: "
        f"{pairs['Laner z_lane_share'].min():+.2f} to "
        f"{pairs['Laner z_lane_share'].max():+.2f}; Fighter kills+assists "
        f"z: {pairs['Fighter z_kill_participation'].min():+.2f} to "
        f"{pairs['Fighter z_kill_participation'].max():+.2f}",
        f"Heroes with at least one Laner and one Fighter archetype: "
        f"{both} of {len(styles_of)}"]


def gaps(rates: pd.DataFrame, hero_rates: pd.DataFrame,
         named: pd.DataFrame, names: dict) -> list[str]:
    """Archetype win-rate gaps to their heroes (Figure 9)."""
    lines = [f"Archetypes whose 95% interval excludes their hero's win "
             f"rate: {rates['significant'].sum()} of {len(rates)}"]
    for row in analysis.largest_gaps(rates, named, names).itertuples():
        lines.append(f"{row.hero}, {row.label}: {row.win_rate:.1%} against "
                     f"the hero's {row.hero_win_rate:.1%} "
                     f"({row.gap * 100:+.1f} points)")
    lines.append(f"Hero win rates: {hero_rates['win_rate'].min():.1%} to "
                 f"{hero_rates['win_rate'].max():.1%}; archetype gaps: "
                 f"{rates['gap'].min() * 100:+.1f} to "
                 f"{rates['gap'].max() * 100:+.1f} points")
    styled = rates.merge(named[["hero_id", "archetype", "style"]],
                         on=["hero_id", "archetype"])
    for style in ["Fighter", "Laner"]:
        part = styled[styled["style"] == style]
        lines.append(f"{style} archetypes above their hero's win rate: "
                     f"{(part['gap'] > 0).sum()} of {len(part)}")
    return lines


def fight(rates: pd.DataFrame, named: pd.DataFrame, tests: pd.DataFrame,
          names: dict) -> list[str]:
    """Slope, Holm tests and sign test of the fight score (Figure 10)."""
    slope, _ = analysis.fight_gap_fit(rates, named)
    sign = analysis.aggressive_sign_test(rates, named)
    lines = [
        f"Weighted slope: {slope:+.2f} percentage points of win rate per "
        f"unit of fight score",
        f"Significant after Holm correction: "
        f"{tests['significant_holm'].sum()} of {len(tests)} archetypes",
        f"Most aggressive archetype above its hero: {sign['above']} of "
        f"{sign['heroes']} heroes (exact sign test p = "
        f"{sign['p_value']:.1e})"]
    top = (rates.merge(named, on=["hero_id", "archetype"])
           .sort_values("fight_score").groupby("hero_id").tail(1))
    for row in top[top["gap"] <= 0].itertuples():
        lines.append(f"Exception: {names.get(row.hero_id, row.hero_id)}, "
                     f"whose most aggressive archetype is labeled "
                     f"{row.label} ({row.gap * 100:+.2f} points)")
    return lines


def tiers(tier_summary: pd.DataFrame, ranks: dict) -> list[str]:
    """Share of the two groups' games played by the aggressive archetypes."""
    games = tier_summary.pivot(index="tier", columns="kind", values="games")
    share = games["Most aggressive"] / games.sum(axis=1)
    return ["Most aggressive archetypes' share of the two groups' games: "
            + ", ".join(f"{ranks.get(t, t)} {s:.0%}"
                        for t, s in share.items())]


def death_heroes(deaths: pd.DataFrame, named: pd.DataFrame,
                 count: int = 3) -> list:
    """Heroes with a Fighter archetype and the most sampled deaths."""
    with_fighters = set(named.loc[named["style"] == "Fighter", "hero_id"])
    by_deaths = deaths.groupby("hero_id").size().sort_values(
        ascending=False).index
    return [h for h in by_deaths if h in with_fighters][:count]


def k_choice(hero_summary: pd.DataFrame, k_table: pd.DataFrame
             ) -> list[str]:
    """How many heroes got each k, and how many had no stable k."""
    counts = hero_summary["k"].value_counts().sort_index().to_dict()
    no_stable = (~k_table.groupby("hero_id")["stable"].any()).sum()
    return [f"Heroes per chosen k: {counts}",
            f"Heroes with no stable k (k chosen by silhouette alone): "
            f"{no_stable}"]


def healers(named: pd.DataFrame, names: dict) -> list[str]:
    """Each Healer archetype's share and healing, and the build tags."""
    hero_players = named.groupby("hero_id")["players"].transform("sum")
    lines = [f"Healer archetype of {names.get(row.hero_id, row.hero_id)}: "
             f"{row.players / hero_players[row.Index]:.1%} of its players, "
             f"team healing z = {row.z_heal_others_per_min:+.2f}"
             for row in named[named["style"] == "Healer"].itertuples()]
    lines.append(f"Archetypes with a build tag (spirit-minus-weapon tilt "
                 f"beyond 0.5): {(named['build'] != 'mixed').sum()} of "
                 f"{len(named)}")
    return lines


def gmm_agreement(hero_summary: pd.DataFrame) -> list[str]:
    """Agreement of K-means and the Gaussian mixture across heroes."""
    gmm = hero_summary["gmm_ari"].describe()
    return [f"K-means vs GMM agreement across heroes: median ARI "
            f"{gmm['50%']:.2f} (quartiles {gmm['25%']:.2f} to "
            f"{gmm['75%']:.2f})"]


def null_test(result: pd.DataFrame) -> list[str]:
    """How many heroes' archetypes beat every cluster-free null draw."""
    excess = result["silhouette"] - result["null_mean"]
    return [f"Archetypes above every null draw (p = 0.05): "
            f"{(result['p_value'] <= 0.05).sum()} of {len(result)} heroes; "
            f"median excess {excess.median():+.3f}; null means "
            f"{result['null_mean'].min():.3f} to "
            f"{result['null_mean'].max():.3f}"]


def fight_and_souls(rates: pd.DataFrame, named: pd.DataFrame) -> list[str]:
    """Correlation of fight score and souls per minute."""
    merged = rates.merge(named, on=["hero_id", "archetype"])
    return [f"Correlation of fight score and souls per minute across "
            f"archetypes: "
            f"{merged['fight_score'].corr(merged['z_souls_per_min']):.2f}"]


def test_balance(predictions: pd.DataFrame) -> list[str]:
    """Share of test matches won by Team 1."""
    return [f"Team 1 wins {1 - predictions['label'].mean():.1%} of the "
            f"{len(predictions):,} test matches"]


def run_log(log: dict) -> list[str]:
    """Spark version and the pipeline's own log lines."""
    return [f"Spark {log['spark_version']}", *log["log"]]


# ------------------------------------------------- final-run additions
def pooled_verdict(pooled: dict) -> list[str]:
    """The pooled clustering's size, k, verdict and HDBSCAN clusters."""
    summary = pooled["summary"]
    return [f"k = {summary['chosen_k']}, {summary['rows']:,} players, "
            f"{summary['heroes']} heroes; verdict: {summary['verdict']}; "
            f"HDBSCAN clusters: {summary['agreement']['hdbscan_clusters']}"]


def significant_gaps(gaps: pd.DataFrame) -> list[str]:
    """How many ranked archetype gaps are significant (clustered, FDR)."""
    ranked = analysis.ranked_gaps(gaps)
    return [f"Archetypes with a significant gap (match-clustered 95% "
            f"interval and FDR q < 0.05): "
            f"{analysis.significant_gaps(ranked).sum()} of {len(ranked)}"]


def chance(predictions: pd.DataFrame, metrics: pd.DataFrame) -> list[str]:
    """The proportional chance criterion and each model's accuracy."""
    result = analysis.chance_criterion(predictions, metrics)
    lines = [f"Team 0 wins {result.share:.2%} of {result.matches:,} test "
             f"matches: PCC = {result.pcc:.4f}, 1.25 x PCC = "
             f"{result.bar:.4f}"]
    for row in result.models.itertuples():
        verdict = "clears" if row.clears else "below"
        lines.append(f"  {row.model.split(':')[0]} {row.learner:8s} accuracy "
                     f"{row.accuracy:.2%}  {verdict} the bar (margin "
                     f"{100 * (row.accuracy - result.bar):+.2f} points)")
    return lines


def location_differences(location: pd.DataFrame) -> list[str]:
    """Fighter and Jungler minus Laner, pooled over heroes, with CIs."""
    diff = location[(location["hero_id"].astype(str) == "all")
                    & (location["scheme"] == "archetype")
                    & location["archetype"].isin(["Fighter - Laner",
                                                  "Jungler - Laner"])]
    return ["Differences between archetypes (mean, 95% interval):"] + [
        f"  {r.archetype:16s} {r.metric:12s} {r.mean:+10.3f} "
        f"[{r.ci_lo:+.3f}, {r.ci_hi:+.3f}]" for r in diff.itertuples()]


def window_k(k_both: pd.DataFrame) -> list[str]:
    """Number of archetypes per hero at 6:00 and at 9:00."""
    return [
        "Heroes by number of archetypes, 6:00: "
        f"{k_both['k6'].value_counts().sort_index().to_dict()} | 9:00: "
        f"{k_both['k9'].value_counts().sort_index().to_dict()}",
        f"Same k at 6:00 and 9:00 for {(k_both.k6 == k_both.k9).sum()} of "
        f"{len(k_both)} heroes",
        "Rows: k at 6:00, columns: k at 9:00",
        pd.crosstab(k_both["k6"], k_both["k9"]).to_string()]


def window_gaps(label: str, gaps: analysis.StyleGaps) -> list[str]:
    """Ranked gaps by playstyle for one window (6:00 or 9:00)."""
    styles = "; ".join(f"{r.style} {100 * r.gap:+.1f} "
                       f"({r.significant}/{r.archetypes})"
                       for r in gaps.by_style.itertuples())
    return [f"{label}: ranked archetype gaps (games-weighted mean, points; "
            f"significant/archetypes): {styles}",
            f"      most aggressive archetype beats its hero in "
            f"{gaps.aggressive_beats} of {gaps.heroes} heroes; "
            f"{gaps.significant} of {gaps.archetypes} archetypes "
            "significant"]


def window_permutation(permutation: pd.DataFrame) -> list[str]:
    """XGBoost permutation importance of the 9:00 run (AUC drop)."""
    return ["Permutation importance at 9:00 (XGBoost only; AUC drop)",
            permutation.pivot_table(index="group", columns="model",
                                    values="auc_drop").round(4).to_string()]


def death_sample(deaths: pd.DataFrame, names: dict) -> list[str]:
    """Heroes and size of the saved death sample (Figures 15 and 16)."""
    heroes = deaths["hero_id"].map(names).value_counts()
    early = (deaths["t"] < 480).sum()
    return [f"Death sample: {len(deaths):,} deaths of {len(heroes)} heroes ("
            + ", ".join(f"{hero} {count:,}" for hero, count in heroes.items())
            + f"), {early:,} of them in the first eight minutes"]


def replay_run(summary: dict) -> list[str]:
    """What the replay job sampled, parsed and saved (Section 3.12)."""
    rows = summary["merged_rows"]
    return [
        f"Replay job: {summary['matches_sampled']} matches sampled, "
        f"{summary['matches_with_salts']} with salts, {summary['ok']} "
        f"parsed, {summary['failed']} failed",
        f"Downloaded {summary['download_mb'] / 1000:.1f} GB "
        f"({summary['decompressed_mb'] / 1000:.1f} GB decompressed) on "
        f"{summary['hosts']} core nodes in {summary['elapsed_s']:.0f} s",
        f"Saved {rows['positions']:,} position rows and {rows['deaths']:,} "
        "deaths"]


def window_split(metrics: pd.DataFrame, w_metrics: pd.DataFrame
                 ) -> list[str]:
    """Train and test matches of the 6:00 and 9:00 runs (Section 3.11)."""
    lines = []
    for label, frame in (("6:00", metrics), ("9:00", w_metrics)):
        logistic = frame[frame["learner"] == "logistic"].iloc[0]
        tree = frame.loc[frame["learner"] != "logistic", "n_train_used"]
        used = (f"{int(tree.min()):,}" if tree.min() == tree.max()
                else f"{int(tree.min()):,} to {int(tree.max()):,}")
        lines.append(
            f"{label} run: {int(logistic['train_matches']):,} training and "
            f"{int(logistic['test_matches']):,} test matches; XGBoost "
            f"trained on {used} of them")
    return lines
