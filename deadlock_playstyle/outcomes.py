"""Win and pick rates per archetype, with Wilson confidence intervals."""
import pandas as pd
from pyspark.ml import Pipeline
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.feature import OneHotEncoder, StringIndexer, VectorAssembler
from pyspark.sql import Window
from pyspark.sql import functions as F

from .cluster_se import (  # noqa: F401  (re-exported)
    Z_95, add_fdr, gap_with_cluster_se_pandas)


def wilson_bounds(wins, games, z=Z_95):
    """Lower and upper Wilson score bounds for a win rate (Wilson, 1927)."""
    rate = wins / games
    denominator = 1 + z ** 2 / games
    center = (rate + z ** 2 / (2 * games)) / denominator
    half = z * F.sqrt(rate * (1 - rate) / games
                      + z ** 2 / (4 * games ** 2)) / denominator
    return center - half, center + half


def rate_table(frame, groups):
    """Games, wins, win rate and its 95% interval for each group."""
    table = frame.groupBy(*groups).agg(
        F.count("*").alias("games"),
        F.sum(F.col("won").cast("long")).alias("wins"))
    low, high = wilson_bounds(F.col("wins"), F.col("games"))
    return (table.withColumn("win_rate", F.col("wins") / F.col("games"))
            .withColumn("ci_low", low).withColumn("ci_high", high))


def archetype_rates(labeled):
    """Win rate, pick share and gap to the hero's own win rate.

    ``labeled`` has one row per player with ``hero_id``, ``archetype`` and
    ``won``. The gap (archetype win rate minus hero win rate) is the
    archetype effect within a hero, which removes hero strength.
    """
    clustered = labeled.filter(F.col("archetype").isNotNull())
    table = rate_table(clustered, ["hero_id", "archetype"])
    hero = Window.partitionBy("hero_id")
    hero_games = F.sum("games").over(hero)
    hero_rate = F.sum("wins").over(hero) / hero_games
    return (table.withColumn("pick_share", F.col("games") / hero_games)
            .withColumn("hero_win_rate", hero_rate)
            .withColumn("gap", F.col("win_rate") - F.col("hero_win_rate"))
            .orderBy("hero_id", "archetype"))


def tier_rates(labeled):
    """Archetype win rates within each rank tier (badge // 10)."""
    tiered = (labeled.filter(F.col("archetype").isNotNull())
              .withColumn("tier", F.floor(F.col("average_badge") / 10)))
    return rate_table(tiered, ["tier", "hero_id", "archetype"])


def lane_mix(labeled):
    """How each archetype is spread over the three assigned lanes."""
    return (labeled.filter(F.col("archetype").isNotNull())
            .groupBy("hero_id", "archetype", "assigned_lane").count())


def hero_rates(players):
    """Win rate and pick rate (share of matches) of every hero."""
    matches = players.select("match_id").distinct().count()
    return (rate_table(players, ["hero_id"])
            .withColumn("pick_rate", F.col("games") / F.lit(matches))
            .orderBy(F.desc("games")))


def match_overview(players):
    """One row per match: duration, rank badge, day, bans and the winner."""
    team0_won = (F.col("team") == "Team0") & F.col("won")
    return players.groupBy("match_id").agg(
        F.first("duration_s").alias("duration_s"),
        F.first("average_badge").alias("average_badge"),
        F.to_date(F.first("start_time")).alias("day"),
        F.max(F.size("banned_hero_ids")).alias("bans"),
        F.max(team0_won.cast("int")).alias("team0_won"))


def match_tables(overview):
    """Duration, rank, day and side-balance tables from ``match_overview``.

    Returns a dict of small Spark DataFrames: matches per minute of
    duration, matches and Team 0 win rate per rank badge, matches per day,
    and the overall Team 0 win rate with and without hero bans.
    """
    minutes = F.floor(F.col("duration_s") / 60).alias("minutes")
    side = rate_table(overview.withColumn("won", F.col("team0_won") == 1)
                      .withColumn("with_bans", F.col("bans") > 0),
                      ["with_bans"])
    return {
        "match_durations": overview.groupBy(minutes).count()
        .orderBy("minutes"),
        "match_badges": overview.groupBy("average_badge").agg(
            F.count("*").alias("matches"),
            F.avg("team0_won").alias("team0_win_rate"))
        .orderBy("average_badge"),
        "match_days": overview.groupBy("day").count().orderBy("day"),
        "side_balance": side,
    }


def gap_with_cluster_se(labeled, archetype_col="archetype", by=None):
    """Archetype-minus-hero win-rate gap with a match-clustered SE (Spark).

    Same formula as ``gap_with_cluster_se_pandas``: per match influence
    terms for the archetype and the hero, summed over matches, with the
    M / (M - 1) correction. ``by`` (e.g. a ranked flag column) computes
    everything within each of its values. Returns hero_id, [by],
    archetype, games, wins, win_rate, hero_win_rate, gap, gap_se, gap_low,
    gap_high and z; pass the collected table to ``add_fdr`` for p and q.
    """
    by = [by] if by else []
    hk = ["hero_id"] + by
    rows = (labeled.filter(F.col(archetype_col).isNotNull())
            .select(*hk, "match_id", F.col(archetype_col).alias("a"),
                    F.col("won").cast("long").alias("won")))
    am = rows.groupBy(*hk, "match_id", "a").agg(
        F.count("*").alias("g"), F.sum("won").alias("w"))
    hm = am.groupBy(*hk, "match_id").agg(
        F.sum("g").alias("gh"), F.sum("w").alias("wh"))
    a_tot = am.groupBy(*hk, "a").agg(
        F.sum("g").alias("G_a"), F.sum("w").alias("W_a"))
    h_tot = hm.groupBy(*hk).agg(
        F.sum("gh").alias("G_h"), F.sum("wh").alias("W_h"),
        F.count("*").alias("M"))
    h_tot = h_tot.withColumn("p_h", F.col("W_h") / F.col("G_h"))
    a_tot = a_tot.withColumn("p_a", F.col("W_a") / F.col("G_a"))

    hm = hm.join(h_tot, hk).withColumn(
        "h_m", (F.col("wh") - F.col("p_h") * F.col("gh")) / F.col("G_h"))
    s_h = hm.groupBy(*hk).agg(F.sum(F.col("h_m") ** 2).alias("S_h"))

    am = (am.join(a_tot, hk + ["a"])
          .join(hm.select(*hk, "match_id", "h_m"), hk + ["match_id"])
          .withColumn("a_m", (F.col("w") - F.col("p_a") * F.col("g"))
                      / F.col("G_a")))
    sums = am.groupBy(*hk, "a").agg(
        F.sum(F.col("a_m") ** 2).alias("S_a"),
        F.sum(F.col("a_m") * F.col("h_m")).alias("S_ah"))

    out = (a_tot.join(sums, hk + ["a"])
           .join(h_tot.select(*hk, "p_h", "M"), hk)
           .join(s_h, hk))
    var = ((F.col("S_a") - 2 * F.col("S_ah") + F.col("S_h"))
           * F.col("M") / (F.col("M") - 1))
    out = (out.withColumn("gap", F.col("p_a") - F.col("p_h"))
           .withColumn("gap_se", F.sqrt(F.greatest(var, F.lit(0.0))))
           .withColumn("gap_low", F.col("gap") - Z_95 * F.col("gap_se"))
           .withColumn("gap_high", F.col("gap") + Z_95 * F.col("gap_se"))
           .withColumn("z", F.when(F.col("gap_se") > 0,
                                   F.col("gap") / F.col("gap_se"))))
    return out.select(
        *hk, F.col("a").alias(archetype_col),
        F.col("G_a").alias("games"), F.col("W_a").alias("wins"),
        F.col("p_a").alias("win_rate"), F.col("p_h").alias("hero_win_rate"),
        "gap", "gap_se", "gap_low", "gap_high", "z"
    ).orderBy(*hk, archetype_col)


def fight_score(labeled):
    """Add ``fight_score``: mean within-hero z of kills+assists and damage.

    The z-scores of ``kill_participation`` and ``player_damage_share`` are
    taken within each hero, matching the archetype-level fight gap figure.
    """
    hero = Window.partitionBy("hero_id")
    zs = []
    for name in ("kill_participation", "player_damage_share"):
        zs.append((F.col(name) - F.mean(name).over(hero))
                  / F.stddev(name).over(hero))
    return labeled.withColumn("fight_score", (zs[0] + zs[1]) / 2)


def fight_score_control(labeled, lead_col="net_worth_early"):
    """Fight-score coefficient with and without the early soul lead.

    Player-level logistic regressions (no regularisation) of ``won`` on
    hero one-hot, ``rank_flat`` and ``fight_score``; the second model adds
    the player's team lead (team sum of ``lead_col`` minus the other
    team's, per match). Returns a pandas table of the coefficients of
    interest. Standard errors are not reported because rows are clustered
    by match: this is a coefficient comparison only. Call it on ranked
    rows only (``rank_flat`` is null in unranked matches and is dropped).
    """
    team = Window.partitionBy("match_id", "team")
    match = Window.partitionBy("match_id")
    lead = 2 * F.sum(lead_col).over(team) - F.sum(lead_col).over(match)
    data = (fight_score(labeled).withColumn("lead", lead)
            .withColumn("label", F.col("won").cast("double"))
            .withColumn("hero", F.col("hero_id").cast("string"))
            .select("hero", "label", "rank_flat", "fight_score", "lead")
            .dropna())  # drops unranked rows (null rank_flat)
    rows = []
    for name, extra in (("fight score + rank", ["rank_flat", "fight_score"]),
                        ("+ early soul lead",
                         ["rank_flat", "fight_score", "lead"])):
        stages = [
            StringIndexer(inputCol="hero", outputCol="hero_idx"),
            OneHotEncoder(inputCols=["hero_idx"], outputCols=["hero_vec"]),
            VectorAssembler(inputCols=["hero_vec"] + extra,
                            outputCol="features"),
            LogisticRegression(regParam=0.0, maxIter=100)]
        model = Pipeline(stages=stages).fit(data).stages[-1]
        coefs = list(model.coefficients)
        n_extra = len(extra)
        row = {"model": name,
               "fight_score": coefs[-n_extra + extra.index("fight_score")],
               "lead": None}
        if "lead" in extra:
            row["lead"] = coefs[-1]
        rows.append(row)
    return pd.DataFrame(rows)


def fight_deciles(labeled):
    """Win rate by within-hero fight-score decile (1 = lowest, 10).

    Returns a small Spark DataFrame with players, matches and win rate for
    each decile, pooled over heroes.
    """
    order = Window.partitionBy("hero_id").orderBy("fight_score")
    scored = (fight_score(labeled).filter(F.col("fight_score").isNotNull())
              .withColumn("pr", F.percent_rank().over(order))
              .withColumn("decile",
                          F.least(F.floor(F.col("pr") * 10), F.lit(9)) + 1))
    return scored.groupBy("decile").agg(
        F.count("*").alias("players"),
        F.countDistinct("match_id").alias("matches"),
        F.avg(F.col("won").cast("double")).alias("win_rate")
    ).orderBy("decile")
