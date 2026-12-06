"""Profile the raw files, count nulls, and filter to the matches we use."""
import pandas as pd
from pyspark import StorageLevel
from pyspark.sql import functions as F
from pyspark.sql.types import (ArrayType, BooleanType, ByteType,
                               DecimalType, DoubleType, FloatType,
                               IntegerType, LongType, MapType, ShortType,
                               StringType, TimestampType)

from . import config

NUMERIC = (ByteType, ShortType, IntegerType, LongType, FloatType, DoubleType,
           DecimalType)
CATEGORICAL = (StringType, BooleanType)
ID_COLUMNS = {"match_id", "account_id"}  # numbers that are really labels


def col(name):
    """Column by name; backticks keep dotted names like stats.net_worth."""
    return F.col(f"`{name}`")


def input_size(spark, path):
    """Total bytes and file count under a local folder or S3 prefix."""
    jvm = spark.sparkContext._jvm
    hadoop_path = jvm.org.apache.hadoop.fs.Path(path)
    conf = spark.sparkContext._jsc.hadoopConfiguration()
    summary = hadoop_path.getFileSystem(conf).getContentSummary(hadoop_path)
    return summary.getLength(), summary.getFileCount()


def profile_raw(raw):
    """Rows, matches, date range and match-mode mix of the raw table."""
    overall = raw.agg(
        F.count("*").alias("rows"),
        F.countDistinct("match_id").alias("matches"),
        F.min("start_time").alias("first_match"),
        F.max("start_time").alias("last_match"),
    ).collect()[0].asDict()
    modes = (raw.groupBy("match_mode", "game_mode")
             .agg(F.count("*").alias("rows"),
                  F.countDistinct("match_id").alias("matches"))
             .orderBy(F.desc("rows"))
             .toPandas())
    modes["share_of_rows"] = modes["rows"] / overall["rows"]
    return overall, modes


def column_profile(frame):
    """Profile every column of a DataFrame in one pass over the data.

    Each column gets its null count. Arrays and maps also get how many are
    empty and their mean length; numbers get their mean, standard
    deviation, minimum and maximum; text, true/false and ID columns get an
    approximate count of distinct values; timestamps get their range.
    Reading every column also makes this the step that scans all of the raw
    bytes, not just the columns the analysis needs.
    """
    exprs = [F.count("*").alias("rows")]
    for i, field in enumerate(frame.schema.fields):
        column, kind = col(field.name), field.dataType
        exprs.append(F.sum(column.isNull().cast("long")).alias(f"null{i}"))
        if isinstance(kind, (ArrayType, MapType)):
            length = F.when(column.isNotNull(), F.size(column))
            exprs += [F.sum((length == 0).cast("long")).alias(f"empty{i}"),
                      F.avg(length).alias(f"length{i}")]
        elif field.name in ID_COLUMNS or isinstance(kind, CATEGORICAL):
            exprs.append(F.approx_count_distinct(column)
                         .alias(f"distinct{i}"))
        elif isinstance(kind, NUMERIC):
            value = column.cast("double")
            exprs += [F.avg(value).alias(f"mean{i}"),
                      F.stddev(value).alias(f"sd{i}"),
                      F.min(value).alias(f"min{i}"),
                      F.max(value).alias(f"max{i}")]
        elif isinstance(kind, TimestampType):
            exprs += [F.min(column).cast("string").alias(f"min{i}"),
                      F.max(column).cast("string").alias(f"max{i}")]
    values = frame.agg(*exprs).collect()[0].asDict()
    rows = []
    for i, field in enumerate(frame.schema.fields):
        row = {"column": field.name,
               "type": field.dataType.simpleString()[:60],
               "nulls": values[f"null{i}"]}
        for stat in ("empty", "length", "distinct", "mean", "sd", "min",
                     "max"):
            row[stat] = values.get(f"{stat}{i}")
        rows.append(row)
    profile = pd.DataFrame(rows)
    profile["rows"] = values["rows"]
    profile["null_share"] = profile["nulls"] / values["rows"]
    profile["empty_share"] = profile["empty"] / values["rows"]
    return profile


def category_counts(frame, profile, max_distinct=60):
    """Count each value of the text and true/false columns with few values.

    ``profile`` is the output of ``column_profile`` for the same frame; it
    says which columns are categorical and how many rows there are.
    """
    is_category = (profile["type"].isin(["string", "boolean"])
                   & (profile["distinct"].fillna(0) <= max_distinct))
    names = profile.loc[is_category, "column"].tolist()
    if not names:
        return pd.DataFrame(columns=["column", "value", "rows", "share"])
    pairs = F.explode(F.array(*[
        F.struct(F.lit(name).alias("column"),
                 col(name).cast("string").alias("value"))
        for name in names]))
    counts = (frame.select(pairs.alias("pair"))
              .groupBy("pair.column", "pair.value").count()
              .withColumnRenamed("count", "rows").toPandas())
    counts["value"] = counts["value"].fillna("(null)")
    counts["share"] = counts["rows"] / profile["rows"].iloc[0]
    return counts.sort_values(["column", "rows"], ascending=[True, False])


def match_flags(players):
    """One row per match with everything the match filters look at.

    A flag counts as true for a match only if it is true for every player
    in it, so a missing value on any player drops the match.
    """
    def every(condition):
        """1 if the condition holds for every player in the match, else 0."""
        return F.min(F.coalesce(condition.cast("int"), F.lit(0)))

    return players.groupBy("match_id").agg(
        F.count("*").alias("rows"),
        F.max(F.col("ranked").cast("int")).alias("ranked"),
        F.sum((F.col("team") == "Team0").cast("int")).alias("team0_rows"),
        every(F.col("decisive") & F.col("scored")).alias("decisive"),
        every(~F.col("abandoned")).alias("no_abandon"),
        F.min("duration_s").alias("duration_s"),
        every(F.col("has_early_tick")).alias("early_tick"),
    )


def filter_funnel(players):
    """Apply each filter in turn and record how much data it keeps.

    ``players`` is the per-player table from ``features.build_players``,
    limited to ranked and unranked matches in the Normal game mode. Every
    filter keeps or drops whole matches, so the filters run on a small table
    with one row per match, and the players of the surviving matches are
    kept. Each step reports all matches and the ranked and unranked parts.
    """
    team_size = config.PLAYERS_PER_TEAM
    steps = [
        ("Normal mode (ranked + unranked)", None),
        ("Decisive and scored result", F.col("decisive") == 1),
        ("Complete teams (6 vs 6)",
         (F.col("rows") == 2 * team_size)
         & (F.col("team0_rows") == team_size)),
        ("No player left the match", F.col("no_abandon") == 1),
        (f"At least {config.MIN_DURATION_S // 60} minutes long",
         F.col("duration_s") >= config.MIN_DURATION_S),
        (f"{config.TICK_LABEL} stats present for every player",
         F.col("early_tick") == 1),
    ]
    matches = match_flags(players).persist(StorageLevel.MEMORY_AND_DISK)
    ranked = F.col("ranked") == 1
    kept = matches
    funnel = []
    for name, condition in steps:
        if condition is not None:
            kept = kept.filter(condition)
        totals = kept.agg(
            F.count("*").alias("matches"),
            F.sum("rows").alias("rows"),
            F.count(F.when(ranked, 1)).alias("matches_ranked"),
            F.sum(F.when(ranked, F.col("rows"))).alias("rows_ranked"),
        ).collect()[0]
        rows, matches_all = int(totals["rows"] or 0), int(totals["matches"])
        rows_ranked = int(totals["rows_ranked"] or 0)
        matches_ranked = int(totals["matches_ranked"])
        first = funnel[0]["rows"] if funnel else rows
        previous = funnel[-1]["rows"] if funnel else rows
        funnel.append({"step": name, "rows": rows, "matches": matches_all,
                       "rows_ranked": rows_ranked,
                       "rows_unranked": rows - rows_ranked,
                       "matches_ranked": matches_ranked,
                       "matches_unranked": matches_all - matches_ranked,
                       "share_of_previous": rows / previous if previous
                       else 0.0,
                       "share_of_first": rows / first if first else 0.0})
    survivors = players.join(kept.select("match_id"), "match_id",
                             "left_semi")
    return survivors, pd.DataFrame(funnel)
