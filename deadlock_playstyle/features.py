"""Early-game features for each player in each Normal-mode match.

Each row of ``match_player`` holds per-tick stats arrays (``stats.*``), the
items a player bought or unlocked (``items.*``) and their deaths
(``death_details.*``). Stats are running totals, so the value at the early
stats tick (``config.EARLY_TICK_S``, default 6:00) is everything the player
did up to then. Items and deaths carry exact game times and are cut at
``config.EARLY_EVENT_S`` (default 8:00).
"""
import itertools

from pyspark.sql import functions as F

from . import config
from .prepare import col


# Stats read at the early stats tick
TICK_STATS = [
    "net_worth", "gold_lane_creep", "gold_lane_creep_orbs",
    "gold_neutral_creep", "gold_neutral_creep_orbs",
    "gold_source_breakable_gold", "gold_player", "gold_player_orbs",
    "gold_source_assists_gold", "player_damage", "creep_damage",
    "neutral_damage", "boss_damage", "self_healing", "teammate_healing",
    "teammate_barriering", "kills", "assists",
]

# Match and player columns carried through the pipeline
KEYS = [
    "match_id", "start_time", "duration_s", "average_badge", "team", "won",
    "hero_id", "account_id", "player_slot", "assigned_lane",
    "banned_hero_ids",
]


# Map lookup that gives null for a missing key. try_element_at needs Spark
# 3.5+; older versions run without ANSI mode, where element_at does the same.
map_lookup = getattr(F, "try_element_at", F.element_at)


def ranked_filter():
    """Condition for ranked and unranked matches in the Normal game mode."""
    return ((F.col("match_mode").isin("Ranked", "Unranked"))
            & (F.col("game_mode") == "Normal"))


def literal_map(mapping, key_type="long"):
    """Spark map literal built from a Python dict."""
    pairs = ((F.lit(key).cast(key_type), F.lit(value))
             for key, value in mapping.items())
    return F.create_map(*itertools.chain.from_iterable(pairs))


def safe_div(numerator, denominator):
    """Divide, giving 0.0 when the denominator is 0."""
    return F.when(denominator > 0, numerator / denominator).otherwise(0.0)


def tick_value(name):
    """Read a stats array at the early tick (null if there is no tick)."""
    return F.when(F.col("tick_pos") > 0,
                  F.element_at(col(f"stats.{name}"), F.col("tick_pos")))


def item_columns(shop):
    """Item-build features from shop purchases up to the early cutoff.

    ``shop`` maps item ID to (slot, cost) for shop items only, so ability
    unlocks recorded in the same arrays are skipped.
    """
    costs = literal_map({k: v[1] for k, v in shop.items()})
    slots = literal_map({k: v[0] for k, v in shop.items()})
    events = F.zip_with(col("items.game_time_s"), col("items.item_id"),
                        lambda t, i: F.struct(t.alias("t"),
                                              i.cast("long").alias("id")))
    early = F.filter(events,
                     lambda e: (e["t"] <= config.EARLY_EVENT_S)
                     & map_lookup(costs, e["id"]).isNotNull())

    def spend(slot=None):
        """Total cost of early shop items, optionally for one slot only."""
        def add(total, e):
            """Fold one early purchase into the running total."""
            cost = map_lookup(costs, e["id"]).cast("long")
            if slot is None:
                return total + cost
            in_slot = map_lookup(slots, e["id"]) == slot
            return total + F.when(in_slot, cost).otherwise(
                F.lit(0).cast("long"))
        return F.aggregate(early, F.lit(0).cast("long"), add)

    first_buy = F.coalesce(F.array_min(F.transform(early, lambda e: e["t"])),
                           F.lit(config.EARLY_EVENT_S))
    return [
        F.size(early).alias("early_items"),
        spend().alias("early_spend"),
        spend("weapon").alias("weapon_spend"),
        spend("spirit").alias("spirit_spend"),
        first_buy.cast("double").alias("first_buy_s"),
    ]


def death_columns():
    """Early death count plus every death's time and map position."""
    times = col("death_details.game_time_s")
    positions = col("death_details.death_pos")
    return [
        F.size(F.filter(times, lambda t: t <= config.EARLY_EVENT_S))
        .alias("early_deaths"),
        times.alias("death_t"),
        F.transform(positions, lambda p: p.getField("1")).alias("death_x"),
        F.transform(positions, lambda p: p.getField("2")).alias("death_y"),
    ]


def build_players(raw, shop):
    """One row per player in each Normal-mode match, with flags and features.

    ``ranked`` marks ranked matches; the rank columns are null for unranked
    ones.
    The flags (``decisive``, ``scored``, ``abandoned``, ``has_early_tick``)
    are kept so ``prepare.filter_funnel`` can count what each filter drops.
    """
    normal = (raw.filter(ranked_filter())
              .withColumn("tick_pos",
                          F.array_position(col("stats.time_stamp_s"),
                                           config.EARLY_TICK_S).cast("int")))
    base = normal.select(
        *KEYS,
        (F.col("match_mode") == "Ranked").alias("ranked"),
        col("player_rank_initial_flat_progress").alias("rank_flat"),
        col("player_rank_initial_display_rank").alias("rank_display"),
        ((F.col("match_outcome") == "TeamWin")
         & F.col("winning_team").isin("Team0", "Team1")).alias("decisive"),
        (~F.coalesce(F.col("not_scored"), F.lit(False))).alias("scored"),
        (F.coalesce(F.col("abandon_match_time_s"), F.lit(0)) > 0)
        .alias("abandoned"),
        (F.col("tick_pos") > 0).alias("has_early_tick"),
        *[tick_value(name).alias(f"s_{name}") for name in TICK_STATS],
        *item_columns(shop),
        *death_columns(),
    )
    minutes = config.EARLY_TICK_S / 60.0
    lane = F.col("s_gold_lane_creep") + F.col("s_gold_lane_creep_orbs")
    jungle = (F.col("s_gold_neutral_creep")
              + F.col("s_gold_neutral_creep_orbs"))
    breakable = F.col("s_gold_source_breakable_gold")
    kill_gold = (F.col("s_gold_player") + F.col("s_gold_player_orbs")
                 + F.col("s_gold_source_assists_gold"))
    sourced = lane + jungle + breakable + kill_gold
    damage = (F.col("s_player_damage") + F.col("s_creep_damage")
              + F.col("s_neutral_damage") + F.col("s_boss_damage"))
    support = F.col("s_teammate_healing") + F.col("s_teammate_barriering")
    return base.select(
        *KEYS, F.to_date("start_time").alias("match_day"),
        "ranked", "rank_flat", "rank_display", "decisive", "scored",
        "abandoned", "has_early_tick", "death_t", "death_x", "death_y",
        "early_items", "early_spend",
        F.col("s_net_worth").alias("net_worth_early"),
        (F.col("s_net_worth") / minutes).alias("souls_per_min"),
        safe_div(lane, sourced).alias("lane_share"),
        safe_div(jungle, sourced).alias("jungle_share"),
        safe_div(breakable, sourced).alias("breakable_share"),
        safe_div(kill_gold, sourced).alias("kill_gold_share"),
        safe_div(F.col("s_player_damage"), damage)
        .alias("player_damage_share"),
        F.log1p(support / minutes).alias("heal_others_per_min"),
        F.log1p(F.col("s_self_healing") / minutes).alias("self_heal_per_min"),
        (F.col("s_kills") + F.col("s_assists")).cast("double")
        .alias("kill_participation"),
        F.col("early_deaths").cast("double").alias("early_deaths"),
        safe_div(F.col("weapon_spend"), F.col("early_spend"))
        .alias("weapon_spend_share"),
        safe_div(F.col("spirit_spend"), F.col("early_spend"))
        .alias("spirit_spend_share"),
        "first_buy_s",
    )
