"""Load the pipeline's results and name the archetypes.

The Spark pipeline (``scripts/run_pipeline.py``) saves small tables as JSON
and larger samples as Parquet. The report notebook copies them from S3 and
uses the functions here to read them, name the archetypes and run the
checks that need a single machine (bootstrap intervals, UMAP with
HDBSCAN). The figures are drawn by ``figures``.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from . import config

# An archetype whose best style score is below this many standard
# deviations is close to its hero's average player and is called "Typical"
TYPICAL_BELOW = 0.25
# Standardized features that describe each playstyle
STYLE_AXES = {
    "Fighter": ["z_kill_participation", "z_player_damage_share"],
    "Laner": ["z_lane_share"],
    "Jungler": ["z_jungle_share"],
    "Box runner": ["z_breakable_share"],
    "Healer": ["z_heal_others_per_min"],
}
SHORT_LABELS = {
    "souls_per_min": "Souls/min",
    "lane_share": "Lane souls",
    "jungle_share": "Jungle souls",
    "breakable_share": "Box souls",
    "player_damage_share": "Hero damage",
    "heal_others_per_min": "Team healing",
    "self_heal_per_min": "Self-healing",
    "kill_participation": "Kills+assists",
    "early_deaths": "Deaths",
    "weapon_spend_share": "Weapon spend",
    "spirit_spend_share": "Spirit spend",
    "first_buy_s": "First buy time",
}


# ----------------------------------------------------------------- loading
def load_table(results, name):
    """Load a JSON result saved by the pipeline (a table or a dict)."""
    part = sorted(Path(results, name).glob("part-*"))[0]
    data = json.loads(part.read_text())
    return pd.DataFrame(data) if isinstance(data, list) else data


def optional_table(results, name):
    """Like ``load_table``, but None (with a TBD note) if it is missing.

    Lets the notebook run before every table of a new Spark run exists.
    """
    try:
        return load_table(results, name)
    except (IndexError, FileNotFoundError, ValueError):
        print(f"<TBD: result table '{name}' not produced yet>")
        return None


def load_parquet(results, name):
    """Load a Parquet result folder written by Spark into pandas."""
    return pd.read_parquet(Path(results, name))


def load_pooled(results):
    """The outputs of ``scripts/pooled_analysis.py``, or None if missing.

    Returns a dict with ``summary`` (the JSON verdict), ``nulls``
    (``pooled_null_comparison.csv``) and ``pca`` (``pca_variance.csv``).
    """
    folder = Path(results, "pooled_analysis")
    if not (folder / "summary.json").exists():
        print("<TBD: pooled_analysis/ (scripts/pooled_analysis.py) "
              "not produced yet>")
        return None
    return {"summary": json.loads((folder / "summary.json").read_text()),
            "nulls": pd.read_csv(folder / "pooled_null_comparison.csv"),
            "pca": pd.read_csv(folder / "pca_variance.csv")}


def load_location(results):
    """``location_check.csv`` of ``scripts/verify_location.py``, or None."""
    path = Path(results, "location_check.csv")
    if not path.exists():
        print("<TBD: location_check.csv (scripts/verify_location.py) "
              "not produced yet>")
        return None
    return pd.read_csv(path)


def load_replay_summary(results):
    """``replays/run_summary.json`` of the replay job, or None if missing."""
    path = Path(results, "replays", "run_summary.json")
    if not path.exists():
        print("<TBD: replays/run_summary.json not produced yet>")
        return None
    return json.loads(path.read_text())


def replay_players(results, named):
    """Archetype and playstyle of every player in the replayed matches.

    Joins the replay players (``replays/positions.parquet``) to their
    per-hero archetype assignments on ``(match_id, hero_id)`` and names
    the archetypes. The assignments are large and stay in S3 by default,
    so the result is cached in ``replays/players.parquet``; returns None
    when neither the cache nor the assignments are available.
    """
    cache = Path(results, "replays", "players.parquet")
    if cache.exists():
        return pd.read_parquet(cache)
    folder = Path(results, "assignments")
    if not folder.exists():
        print("<TBD: replays/players.parquet needs results/full/assignments>")
        return None
    key = ["match_id", "hero_id"]
    players = pd.read_parquet(Path(results, "replays", "positions.parquet"),
                              columns=key).drop_duplicates()
    assigned = pd.read_parquet(
        folder, columns=["match_id", "archetype"] + ["hero_id"],
        filters=[("match_id", "in", players["match_id"].unique().tolist())])
    assigned["hero_id"] = assigned["hero_id"].astype("int64")
    out = (players.merge(assigned, on=key, how="inner")
           .merge(named[["hero_id", "archetype", "style"]],
                  on=["hero_id", "archetype"], how="left"))
    out.to_parquet(cache, index=False)
    return out


def replay_positions(results, players):
    """Replay positions while alive, with ``t`` and each player's style.

    ``players`` is the output of ``replay_players``.
    """
    positions = pd.read_parquet(Path(results, "replays", "positions.parquet"))
    positions = positions[positions["alive"].astype(bool)].rename(
        columns={"game_time_s": "t"})
    return positions.merge(players[["match_id", "hero_id", "style"]],
                           on=["match_id", "hero_id"])


def hero_names(assets_dir):
    """Map hero ID to hero name from the saved heroes asset list."""
    heroes = json.loads(Path(assets_dir, "heroes.json").read_text())
    return {hero["id"]: hero["name"] for hero in heroes}


def rank_names(assets_dir):
    """Map rank tier number to its name from the saved ranks asset list."""
    ranks = json.loads(Path(assets_dir, "ranks.json").read_text())
    return {rank["tier"]: rank["name"] for rank in ranks}


# -------------------------------------------------------------- archetypes
def name_archetypes(profiles):
    """Give each archetype a playstyle label and a fight score.

    The label is the style whose standardized features are highest for
    that archetype (for example, a "Fighter" has above-average kill
    participation and hero damage for its hero), or "Typical" if no style
    score reaches ``TYPICAL_BELOW``. The build tag notes a clear tilt
    towards spirit or weapon items. ``fight_score`` is the
    Fighter score itself, used to compare archetypes across heroes.
    """
    named = profiles.copy()
    scores = pd.DataFrame({style: named[columns].mean(axis=1)
                           for style, columns in STYLE_AXES.items()})
    named["style"] = scores.idxmax(axis=1).where(
        scores.max(axis=1) >= TYPICAL_BELOW, "Typical")
    named["fight_score"] = scores["Fighter"]
    tilt = named["z_spirit_spend_share"] - named["z_weapon_spend_share"]
    named["build"] = np.select([tilt > 0.5, tilt < -0.5],
                               ["spirit", "weapon"], "mixed")
    suffix = named["build"].map({"spirit": ", spirit items",
                                 "weapon": ", weapon items", "mixed": ""})
    named["label"] = named["style"] + suffix
    return named


def adjusted_rand(labels_a, labels_b):
    """Compute the adjusted Rand index of two labelings (scikit-learn)."""
    from sklearn.metrics import adjusted_rand_score
    return adjusted_rand_score(labels_a, labels_b)


def umap_hdbscan(sample, hero_id, seed=config.SEED):
    """Embed one hero's sample with UMAP and cluster it with HDBSCAN.

    Returns the sample rows for the hero with ``umap_x``, ``umap_y`` and
    ``hdbscan`` (cluster number, -1 for noise) added. Features are
    standardized first, as for K-means.
    """
    import umap
    from sklearn.cluster import HDBSCAN
    from sklearn.preprocessing import StandardScaler

    rows = sample[sample["hero_id"] == hero_id].dropna(
        subset=config.FEATURES).copy()
    scaled = StandardScaler().fit_transform(rows[config.FEATURES])
    embedding = umap.UMAP(n_neighbors=30, min_dist=0.0,
                          random_state=seed).fit_transform(scaled)
    rows["umap_x"], rows["umap_y"] = embedding[:, 0], embedding[:, 1]
    rows["hdbscan"] = HDBSCAN(min_cluster_size=max(25, len(rows) // 50),
                              copy=True).fit_predict(embedding)
    return rows


# ---------------------------------------------------------------- models
def bootstrap_auc(predictions, comparisons, rounds=500, seed=config.SEED):
    """Paired bootstrap of test-set AUCs and their differences.

    ``predictions`` has the true ``label`` and one probability column per
    model (for example ``A_gbt``). ``comparisons`` is a list of
    (new, base) column pairs. Matches are resampled with replacement, the
    same rows for every model, so the differences are paired. Returns one
    row per comparison with the observed AUC difference and its 95%
    percentile interval.
    """
    rng = np.random.default_rng(seed)
    labels = predictions["label"].to_numpy()
    columns = sorted({c for pair in comparisons for c in pair})
    scores = {c: predictions[c].to_numpy() for c in columns}
    draws = {pair: [] for pair in comparisons}
    for _ in range(rounds):
        index = rng.integers(0, len(labels), len(labels))
        auc = {c: roc_auc_score(labels[index], scores[c][index])
               for c in columns}
        for new, base in comparisons:
            draws[(new, base)].append(auc[new] - auc[base])
    rows = []
    for (new, base), values in draws.items():
        observed = (roc_auc_score(labels, scores[new])
                    - roc_auc_score(labels, scores[base]))
        low, high = np.percentile(values, [2.5, 97.5])
        rows.append({"comparison": f"{new} vs {base}",
                     "auc_gain": observed, "ci_low": low, "ci_high": high})
    return pd.DataFrame(rows)


def readable_feature(name, names):
    """Turn a model column name (h_13, a_13_2, b_7, ...) into words."""
    if name.startswith("h_"):
        return f"Hero: {names.get(int(name[2:]), name[2:])}"
    if name.startswith("b_"):
        return f"Ban: {names.get(int(name[2:]), name[2:])}"
    if name.startswith("a_"):
        hero, archetype = name[2:].split("_")
        return f"{names.get(int(hero), hero)}, archetype {archetype}"
    return {"rank_diff": "Rank difference (Team 0 - Team 1)",
            "rank_mean": "Average rank of the match",
            "souls_lead_early": f"Team 0 soul lead at {config.TICK_LABEL}",
            "souls_lead_6": f"Team 0 soul lead at {config.TICK_LABEL}",
            }.get(name, name)
