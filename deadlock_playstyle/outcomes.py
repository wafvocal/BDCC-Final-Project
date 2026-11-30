"""Win and pick rates per archetype, with Wilson confidence intervals."""
from pyspark.sql import Window
from pyspark.sql import functions as F

Z_95 = 1.959964  # two-sided 95% normal quantile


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
