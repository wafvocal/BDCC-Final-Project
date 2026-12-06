"""Load the pipeline's results and draw the report's figures.

The Spark pipeline (``scripts/run_pipeline.py``) saves small tables as JSON
and larger samples as Parquet. The report notebook copies them from S3 and
uses the functions here to read them, name the archetypes, run the checks
that need a single machine (bootstrap intervals, UMAP with HDBSCAN) and draw
every figure in one consistent style.
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch
from sklearn.metrics import roc_auc_score

from . import config

# Colors used throughout the report
BLUE, ORANGE, GREEN, RED, PURPLE, GREY = (
    "#2f6fb0", "#e08a2c", "#3b9a5b", "#c0423a", "#7a5aa6", "#8a8a8a")
STYLE_COLORS = {"Fighter": RED, "Laner": BLUE, "Jungler": GREEN,
                "Box runner": ORANGE, "Healer": PURPLE, "Typical": GREY}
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


def use_report_style():
    """Set the matplotlib style shared by every figure."""
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 160, "font.size": 10,
        "axes.titlesize": 11, "axes.titleweight": "bold",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.alpha": 0.25, "legend.frameon": False,
    })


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
        print(f"⟨TBD: result table '{name}' not produced yet⟩")
        return None


def load_parquet(results, name):
    """Load a Parquet result folder written by Spark into pandas."""
    return pd.read_parquet(Path(results, name))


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


# ----------------------------------------------------------------- figures
def _box(ax, xy, width, height, text, color):
    """Draw one rounded, labeled box of the pipeline diagram."""
    ax.add_patch(FancyBboxPatch(xy, width, height,
                                boxstyle="round,pad=0.02,rounding_size=0.05",
                                facecolor=color, edgecolor="none",
                                alpha=0.92))
    ax.text(xy[0] + width / 2, xy[1] + height / 2, text, ha="center",
            va="center", fontsize=8, color="white")


def _arrow(ax, start, end):
    """Draw an arrow between two points of the pipeline diagram."""
    ax.annotate("", xy=end, xytext=start,
                arrowprops={"arrowstyle": "-|>", "color": "#444444",
                            "lw": 1.2, "shrinkA": 0, "shrinkB": 0})


def _row(ax, y, boxes, width, height=0.8, x0=0.2, gap=0.3):
    """Draw a left-to-right row of boxes joined by arrows.

    Returns the (x, y) centers of the left and right edges of each box.
    """
    edges = []
    for index, (text, color) in enumerate(boxes):
        x = x0 + index * (width + gap)
        _box(ax, (x, y), width, height, text, color)
        edges.append(((x, y + height / 2), (x + width, y + height / 2)))
        if index:
            _arrow(ax, edges[index - 1][1], edges[index][0])
    return edges


def pipeline_figure(raw_profile=None):
    """Draw the whole pipeline, from the data lake to the report.

    ``raw_profile`` may hold ``files``, ``size_gb``, ``rows`` and
    ``columns`` of the raw data; missing keys fall back to the defaults.
    """
    raw = {"files": 264, "size_gb": 100.4, "rows": 65.4e6, "columns": 164}
    raw.update(raw_profile or {})
    fig, ax = plt.subplots(figsize=(12, 5.2))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 5.2)
    ax.axis("off")
    source = _row(ax, 4.2, [
        ("Deadlock API data lake\n(match_player, Parquet)", GREY),
        (f"EMR step: copy the newest\n{raw['files']} files (copy_to_s3.py)",
         GREY),
        (f"Amazon S3: raw/\n{raw['size_gb']:.1f} GB, "
         f"{raw['rows'] / 1e6:.1f}M rows", ORANGE)],
        width=3.6, x0=0.2, gap=0.4)
    ax.add_patch(FancyBboxPatch((0.1, 1.55), 11.8, 2.1,
                                boxstyle="round,pad=0.02",
                                facecolor="#f3f5f8", edgecolor="#c5ccd6"))
    ax.text(6.0, 3.38, "Apache Spark 4.1 on Amazon EMR: 1 primary + 3 core "
            "m5.xlarge nodes (4 vCPU, 16 GiB each)", ha="center",
            fontsize=9, weight="bold", color="#333333")
    spark = _row(ax, 2.05, [
        (f"1. Profile all\n{raw['columns']} columns", BLUE),
        ("2. Filter: Normal\nmode, ranked +\nunranked", BLUE),
        (f"3. Early-game\nfeatures\n(first {config.TICK_LABEL}-"
         f"{config.EVENT_LABEL})", BLUE),
        ("4. Archetypes:\nper hero + pooled\nK-means", PURPLE),
        ("5. Win-rate gaps,\nclustered SEs,\nFDR", GREEN),
        ("6. Models A-E:\ntuned by CV,\nlogistic + GBT", RED)],
        width=1.6, height=1.0, x0=0.4, gap=0.3)
    results = _row(ax, 0.25, [
        ("Amazon S3: results/\n(JSON tables, Parquet\nsamples, models)",
         ORANGE),
        ("Jojie: bootstrap AUC,\nUMAP + HDBSCAN,\nSHAP, replay maps", GREEN),
        ("Report: main.ipynb\nand HTML export", GREY)],
        width=3.6, x0=0.2, gap=0.4)
    raw_x = source[2][0][0] + 1.8  # center of the S3 raw box
    _arrow(ax, (raw_x, 4.2), (raw_x, 3.65))
    results_x = results[0][0][0] + 1.8  # center of the S3 results box
    _arrow(ax, (results_x, 1.55), (results_x, 1.05))
    del spark  # the stage boxes need no further arrows
    return fig


def overview_figure(days, durations, badges, ranks):
    """Plot matches per day, match length and rank of the kept matches."""
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))
    days = days.assign(day=pd.to_datetime(days["day"])).set_index("day")
    # A day with no kept matches has no row; show it as zero
    every_day = pd.date_range(days.index.min(), days.index.max(), freq="D")
    days = days["count"].reindex(every_day, fill_value=0)
    axes[0].plot(days.index, days.values, color=BLUE, marker="o",
                 markersize=3)
    axes[0].set_title("(a) Matches per day")
    axes[0].set_ylabel("Matches")
    axes[0].tick_params(axis="x", rotation=30)
    axes[1].bar(durations["minutes"], durations["count"], width=1.0,
                color=BLUE, alpha=0.8)
    axes[1].axvline(config.MIN_DURATION_S / 60, color=RED, ls="--", lw=1)
    axes[1].set_title("(b) Match length")
    axes[1].set_xlabel("Minutes")
    badges = badges.dropna(subset=["average_badge"])  # unranked: no badge
    tiers = (badges.assign(tier=badges["average_badge"] // 10)
             .groupby("tier", as_index=False)["matches"].sum())
    axes[2].bar(tiers["tier"].astype(str), tiers["matches"], color=BLUE,
                alpha=0.8)
    axes[2].set_xticks(range(len(tiers)))
    axes[2].set_xticklabels([ranks.get(t, t) for t in tiers["tier"]],
                            rotation=45, ha="right")
    axes[2].set_title("(c) Average rank of the match")
    for ax in axes[1:]:
        ax.set_ylabel("Matches")
    fig.tight_layout()
    return fig


def funnel_figure(funnel):
    """Plot the rows kept after each filtering step, by queue if known."""
    fig, ax = plt.subplots(figsize=(9, 3.2))
    steps = funnel.iloc[::-1]
    share = ("share_of_first" if "share_of_first" in steps
             else "share_of_ranked")  # old funnel JSON
    if "rows_ranked" in steps:
        ax.barh(steps["step"], steps["rows_ranked"] / 1e6, color=BLUE,
                alpha=0.85, label="Ranked")
        ax.barh(steps["step"], steps["rows_unranked"] / 1e6,
                left=steps["rows_ranked"] / 1e6, color=ORANGE, alpha=0.85,
                label="Unranked")
        ax.legend(fontsize=8, loc="lower right")
    else:
        ax.barh(steps["step"], steps["rows"] / 1e6, color=BLUE, alpha=0.85)
    for y, row in enumerate(steps.itertuples()):
        ax.text(row.rows / 1e6, y, f"  {row.rows:,} rows, "
                f"{row.matches:,} matches ({getattr(row, share):.1%})",
                va="center", fontsize=8.5)
    ax.set_xlabel("Player rows (millions)")
    ax.set_xlim(0, steps["rows"].max() / 1e6 * 1.6)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    return fig


def decile_figure(deciles, control=None):
    """Win rate by within-hero fight-score decile (1 = most passive).

    ``deciles`` has ``decile`` and ``win_rate``; ``control`` (optional,
    the ``fight_control`` table) adds the fight-score coefficient without
    and with the early soul lead to the title.
    """
    fig, ax = plt.subplots(figsize=(6, 3.4))
    ax.plot(deciles["decile"], deciles["win_rate"] * 100, "o-", color=RED)
    ax.axhline(50, color=GREY, lw=0.8, ls="--")
    ax.set_xticks(range(1, 11))
    ax.set_xlabel("Fight-score decile within hero (1 = most passive)")
    ax.set_ylabel("Win rate (%)")
    if control is not None and len(control) > 1:
        ax.set_title("Fight-score coefficient (logit): "
                     f"{control['fight_score'].iloc[0]:+.3f} before, "
                     f"{control['fight_score'].iloc[1]:+.3f} with soul lead",
                     fontsize=9)
    fig.tight_layout()
    return fig


def location_figure(table, metric="lane_frac", scheme="archetype"):
    """Mean of a replay-position metric per archetype with bootstrap CIs.

    ``table`` is the CSV written by ``scripts/verify_location.py``; only the
    all-heroes rows of one scheme and single archetypes (not differences)
    are drawn.
    """
    top = table[(table["hero_id"].astype(str) == "all")
                & (table["scheme"] == scheme) & (table["metric"] == metric)
                & ~table["archetype"].astype(str).str.contains(" - ")]
    fig, ax = plt.subplots(figsize=(6, 3.2))
    err = [top["mean"] - top["ci_lo"], top["ci_hi"] - top["mean"]]
    ax.bar(top["archetype"].astype(str), top["mean"], yerr=err, capsize=3,
           color=BLUE, alpha=0.85)
    ax.set_ylabel(metric.replace("_", " "))
    ax.set_xlabel("Archetype")
    fig.tight_layout()
    return fig


def k_selection_figure(k_table, summary):
    """Plot silhouette and stability for each k, and the chosen k."""
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.3))
    ks = sorted(k_table["k"].unique())
    for ax, metric, title in [(axes[0], "silhouette", "(a) Silhouette"),
                              (axes[1], "stability",
                               "(b) Half-sample stability (ARI)")]:
        ax.boxplot([k_table.loc[k_table["k"] == k, metric] for k in ks],
                   tick_labels=[str(k) for k in ks], widths=0.5,
                   medianprops={"color": RED})
        ax.set_title(title)
        ax.set_xlabel("Number of archetypes k")
    axes[1].axhline(config.STABILITY_MIN, color=GREY, ls="--", lw=1)
    counts = summary["k"].value_counts().reindex(ks, fill_value=0)
    axes[2].bar([str(k) for k in ks], counts, color=PURPLE, alpha=0.85)
    axes[2].set_title("(c) Chosen k across heroes")
    axes[2].set_xlabel("Number of archetypes k")
    axes[2].set_ylabel("Heroes")
    fig.tight_layout()
    return fig


def radar_figure(named, hero_ids, names, clip=1.5):
    """Plot each archetype's standardized profile, one panel per hero."""
    angles = np.linspace(0, 2 * np.pi, len(config.FEATURES),
                         endpoint=False)
    closed = np.append(angles, angles[0])
    columns = 4
    rows = int(np.ceil(len(hero_ids) / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(13, 3.6 * rows),
                             subplot_kw={"polar": True})
    for ax, hero_id in zip(np.ravel(axes), hero_ids):
        hero = named[named["hero_id"] == hero_id].sort_values("archetype")
        for row in hero.itertuples():
            values = np.clip([getattr(row, f"z_{f}")
                              for f in config.FEATURES], -clip, clip)
            color = STYLE_COLORS.get(row.style, GREY)
            ax.plot(closed, np.append(values, values[0]), color=color,
                    lw=1.6, label=f"{row.archetype}. {row.label} "
                    f"({row.players / hero['players'].sum():.0%})")
            ax.fill(closed, np.append(values, values[0]), color=color,
                    alpha=0.12)
        ring = np.linspace(0, 2 * np.pi, 120)
        ax.plot(ring, np.zeros_like(ring), color="#333333", lw=0.8,
                ls="--")
        ax.set_xticks(angles)
        ax.set_xticklabels([SHORT_LABELS[f] for f in config.FEATURES],
                           fontsize=7)
        ax.set_ylim(-clip, clip)
        ax.set_yticks([-1, 0, 1])
        ax.set_yticklabels(["-1", "0", "+1"], fontsize=6)
        ax.set_title(names.get(hero_id, hero_id), pad=14)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08),
                  fontsize=7)
    for ax in np.ravel(axes)[len(hero_ids):]:
        ax.set_visible(False)
    fig.tight_layout()
    return fig


def gap_figure(rates, named, names, top=16):
    """Plot each archetype's win-rate gap to its hero (top heroes).

    Uses the match-clustered ``gap_low``/``gap_high`` if ``rates`` has them,
    otherwise the Wilson interval of the archetype's win rate.
    """
    clustered = "gap_low" in rates and rates["gap_low"].notna().all()
    merged = rates.merge(named[["hero_id", "archetype", "style",
                                "label"]], on=["hero_id", "archetype"])
    heroes = (merged.groupby("hero_id")["games"].sum()
              .sort_values(ascending=False).head(top).index[::-1])
    fig, ax = plt.subplots(figsize=(9, 0.42 * len(heroes) + 1.2))
    for y, hero_id in enumerate(heroes):
        hero = merged[merged["hero_id"] == hero_id]
        offsets = np.linspace(-0.22, 0.22, len(hero))
        for offset, row in zip(offsets, hero.itertuples()):
            if clustered:  # match-clustered interval of the gap itself
                low, high = row.gap_low * 100, row.gap_high * 100
            else:  # Wilson interval of the rate (player level, too narrow)
                low = (row.ci_low - row.hero_win_rate) * 100
                high = (row.ci_high - row.hero_win_rate) * 100
            color = STYLE_COLORS.get(row.style, GREY)
            ax.plot([low, high], [y + offset] * 2, color=color, lw=1.4)
            ax.plot(row.gap * 100, y + offset, "o", color=color, ms=4)
    ax.axvline(0, color="#333333", lw=0.8)
    ax.set_yticks(range(len(heroes)))
    ax.set_yticklabels([names.get(h, h) for h in heroes])
    ax.set_xlabel("Archetype win rate minus hero win rate "
                  "(percentage points, 95% CI)")
    handles = [plt.Line2D([], [], color=c, marker="o", lw=1.4, label=s)
               for s, c in STYLE_COLORS.items()
               if s in set(merged["style"])]
    ax.legend(handles=handles, loc="lower right", fontsize=8)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    return fig


def fight_gap_figure(rates, named):
    """Plot every archetype's fight score against its win-rate gap."""
    merged = rates.merge(named[["hero_id", "archetype", "fight_score",
                                "style"]], on=["hero_id", "archetype"])
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for style, group in merged.groupby("style"):
        ax.scatter(group["fight_score"], group["gap"] * 100,
                   s=np.sqrt(group["games"]) / 2, alpha=0.7,
                   color=STYLE_COLORS.get(style, GREY), label=style)
    slope, intercept = np.polyfit(merged["fight_score"],
                                  merged["gap"] * 100, 1,
                                  w=np.sqrt(merged["games"]))
    xs = np.linspace(merged["fight_score"].min(),
                     merged["fight_score"].max(), 50)
    ax.plot(xs, intercept + slope * xs, color="#333333", lw=1)
    ax.axhline(0, color=GREY, lw=0.8)
    ax.set_xlabel("Fight score (mean z of kills+assists and hero damage)")
    ax.set_ylabel("Win-rate gap to hero (pp)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig, slope


def tier_figure(tier_rates, named, ranks):
    """Plot the gap of the most and least aggressive archetypes by rank."""
    rates = tier_rates.dropna(subset=["tier"]).copy()  # skip unranked
    totals = rates.groupby(["tier", "hero_id"])[["wins", "games"]].sum()
    hero_rate = (totals["wins"] / totals["games"]).rename("hero_tier_rate")
    rates = rates.join(hero_rate, on=["tier", "hero_id"])
    rates["gap"] = rates["win_rate"] - rates["hero_tier_rate"]
    extremes = named.loc[named.groupby("hero_id")["fight_score"].idxmax(),
                         ["hero_id", "archetype"]].assign(kind="Most "
                                                          "aggressive")
    passive = named.loc[named.groupby("hero_id")["fight_score"].idxmin(),
                        ["hero_id", "archetype"]].assign(kind="Most passive")
    marked = rates.merge(pd.concat([extremes, passive]),
                         on=["hero_id", "archetype"])
    summary = (marked.assign(weighted=marked["gap"] * marked["games"])
               .groupby(["kind", "tier"])
               .agg(weighted=("weighted", "sum"), games=("games", "sum"))
               .reset_index())
    summary["gap"] = summary["weighted"] / summary["games"]
    summary["se"] = np.sqrt(0.25 / summary["games"])
    fig, ax = plt.subplots(figsize=(8, 3.8))
    for (kind, group), color in zip(summary.groupby("kind"), [RED, BLUE]):
        ax.errorbar(group["tier"], group["gap"] * 100,
                    yerr=1.96 * group["se"] * 100, marker="o", capsize=3,
                    color=color, label=kind)
    ax.axhline(0, color=GREY, lw=0.8)
    tiers = sorted(summary["tier"].unique())
    ax.set_xticks(tiers)
    ax.set_xticklabels([ranks.get(t, t) for t in tiers], rotation=30,
                       ha="right")
    ax.set_ylabel("Win-rate gap to hero (pp)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig, summary


def _density(points, extent, bins=60, smooth=1.0):
    """Smoothed 2-D histogram of death positions that sums to 1."""
    from scipy.ndimage import gaussian_filter
    counts, _, _ = np.histogram2d(points["x"], points["y"], bins=bins,
                                  range=[extent[:2], extent[2:]])
    counts = gaussian_filter(counts.T, sigma=smooth)
    return counts / max(counts.sum(), 1e-12)


def death_figure(deaths, named, hero_ids, names, max_time=None):
    """Map where each hero's most passive and most aggressive archetypes die.

    Each row shows one hero: the death density of its archetype with the
    lowest fight score, of its archetype with the highest fight score, and
    their difference (red: the passive archetype dies there relatively more
    often, blue: the aggressive one does). ``max_time`` keeps only deaths
    up to that game time in seconds.
    """
    if max_time is not None:
        deaths = deaths[deaths["t"] <= max_time]
    extent = (deaths["x"].quantile(0.002), deaths["x"].quantile(0.998),
              deaths["y"].quantile(0.002), deaths["y"].quantile(0.998))
    fig, axes = plt.subplots(len(hero_ids), 3,
                             figsize=(10.5, 3.4 * len(hero_ids)),
                             squeeze=False)
    for row, hero_id in enumerate(hero_ids):
        hero = named[named["hero_id"] == hero_id]
        pair = hero.loc[[hero["fight_score"].idxmin(),
                         hero["fight_score"].idxmax()]]
        maps = []
        for col_index, (kind, info) in enumerate(
                zip(("Most passive", "Most aggressive"), pair.itertuples())):
            points = deaths[(deaths["hero_id"] == hero_id)
                            & (deaths["archetype"] == info.archetype)]
            density = _density(points, extent)
            maps.append(density)
            ax = axes[row, col_index]
            ax.imshow(np.log1p(density * 1e4), origin="lower",
                      extent=extent, cmap="magma", aspect="equal")
            ax.set_title(f"{names.get(hero_id, hero_id)}, {kind.lower()}: "
                         f"{info.archetype}. {info.label}\n"
                         f"{len(points):,} deaths", fontsize=8.5)
        difference = maps[0] - maps[1]
        limit = np.abs(difference).max() or 1.0
        axes[row, 2].imshow(difference, origin="lower", extent=extent,
                            cmap="RdBu_r", vmin=-limit, vmax=limit,
                            aspect="equal")
        axes[row, 2].set_title("Difference (red: passive dies there more,\n"
                               "blue: aggressive dies there more)",
                               fontsize=8.5)
        for ax in axes[row]:
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
    fig.tight_layout()
    return fig


def model_figure(metrics):
    """Plot the test-set AUC of every model for both learners."""
    fig, ax = plt.subplots(figsize=(8, 3.6))
    models = list(dict.fromkeys(metrics["model"]))
    # The tree learner is XGBoost, or Spark GBT in older results/fallback
    tree = "xgb" if (metrics["learner"] == "xgb").any() else "gbt"
    width = 0.38
    for offset, (learner, color) in zip((-width / 2, width / 2),
                                        [("logistic", BLUE),
                                         (tree, ORANGE)]):
        part = metrics[metrics["learner"] == learner].set_index("model")
        values = part.loc[models, "auc"]
        bars = ax.bar(np.arange(len(models)) + offset, values, width,
                      color=color, label={"logistic": "Logistic regression",
                                          "gbt": "Gradient-boosted trees",
                                          "xgb": "XGBoost"}[learner])
        ax.bar_label(bars, fmt="%.3f", fontsize=8)
    ax.set_xticks(range(len(models)))
    ax.set_xticklabels(models, fontsize=8.5)
    ax.set_ylabel("Test AUC")
    ax.set_ylim(0.5, max(metrics["auc"]) + 0.04)
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    return fig


def importance_figure(importances, names, top=15):
    """Plot the most important features of the full boosted-tree model."""
    best = importances.nlargest(top, "importance").iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 0.33 * top + 1))
    colors = [RED if f.startswith("a_")
              else ORANGE if f.startswith("souls_lead")
              else BLUE if f.startswith("rank") else GREY
              for f in best["feature"]]
    ax.barh([readable_feature(f, names) for f in best["feature"]],
            best["importance"], color=colors)
    ax.set_xlabel("Share of total split gain")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    return fig
