"""Draw every figure of the report in one consistent style.

Each function takes tables that the notebook has already loaded (see
``report`` and ``analysis``) and returns a matplotlib figure. Titles are
short and say what the figure shows; the prose under each figure explains
it. Colors, fonts and helpers come from ``style``.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import FuncFormatter, MultipleLocator

from . import analysis, config
from .report import SHORT_LABELS, readable_feature
from .style import (DIVERGING, GOLD, GRID, INK, INK_SOFT, MAP_DIVERGING,
                    MAP_SEQUENTIAL, MUTED, NARROW, SEQUENTIAL, SHAP_MAP,
                    SLATE, SLATE_LIGHT, STYLE_COLORS, STYLE_MARKERS, TEAL,
                    TERRACOTTA, VIOLET, WIDE, align_to_labels, bare, note,
                    style_handles, title, top_legend, use_report_style,
                    value_grid)

__all__ = ["use_report_style"]  # re-exported for the notebook's setup cell

THOUSANDS = FuncFormatter(lambda v, _: f"{v / 1000:,.0f}k" if v else "0")
ROW_SHADE = "#F5F7F9"


# --------------------------------------------------------------- pipeline
RAW_DEFAULTS = {"files": 264, "size_gb": 100.4, "rows": 65.4e6,
                "columns": 164}


def _pipeline_stages(raw):
    """The pipeline stages, with the raw-data numbers filled in."""
    return [
        ("Ingest", f"Newest {raw['files']} Parquet files\nfrom the data "
                   f"lake\n{raw['size_gb']:.1f} GB, "
                   f"{raw['rows'] / 1e6:.1f}M rows", "to S3 raw/"),
        ("Clean", f"Profile {raw['columns']} columns;\nkeep complete\n"
                  "Normal-mode matches\n(ranked + unranked)", ""),
        ("Describe", "12 early-game features\nper player-match\n"
                     f"(first {config.TICK_LABEL} to {config.EVENT_LABEL})",
         ""),
        ("Model", "K-means per hero and\npooled; clustered SEs,\nFDR; "
                  "models A to E\n(XGBoost, logistic)", "to S3 results/"),
        ("Report", "Bootstrap AUC, UMAP,\nSHAP, replay maps\n"
                   "(notebook on Jojie)", ""),
    ]


def _stage(ax, x, y, width, height, number, stage):
    """One stage of the pipeline: a white card with a numbered heading."""
    name, text, output = stage
    ax.add_patch(FancyBboxPatch((x, y), width, height,
                                boxstyle="round,pad=0,rounding_size=0.06",
                                facecolor="white", edgecolor="#CBD2D9",
                                lw=1.0, zorder=2))
    ax.text(x + 0.12, y + height - 0.18, f"{number}  {name.upper()}",
            fontsize=8.8, weight="semibold", color=SLATE, va="top",
            zorder=3)
    ax.text(x + 0.12, y + height - 0.5, text, fontsize=8, color=INK,
            va="top", linespacing=1.5, zorder=3)
    if output:
        ax.text(x + 0.12, y + 0.14, output, fontsize=7.5, color=INK_SOFT,
                style="italic", zorder=3)


def pipeline_figure(raw_profile=None):
    """The five stages of the pipeline, from the data lake to the report.

    ``raw_profile`` may hold ``files``, ``size_gb``, ``rows`` and
    ``columns`` of the raw data; missing keys fall back to the defaults.
    """
    raw = {**RAW_DEFAULTS, **(raw_profile or {})}
    stages = _pipeline_stages(raw)
    fig, ax = plt.subplots(figsize=(WIDE, 3.2))
    ax.set_xlim(0, 10.5)
    ax.set_ylim(-0.5, 2.7)
    ax.axis("off")
    width, gap, y, height = 1.84, 0.3, 0.25, 1.75
    xs = [0.02 + i * (width + gap) for i in range(len(stages))]
    band = (xs[1] - 0.12, xs[3] + width + 0.12)
    ax.add_patch(FancyBboxPatch((band[0], 0.08), band[1] - band[0], 2.47,
                                boxstyle="round,pad=0,rounding_size=0.08",
                                facecolor="#EEF2F5", edgecolor="none"))
    ax.text(band[0] + 0.14, 2.43, "Apache Spark 4.1 on Amazon EMR  "
            "(1 primary + 15 core m5.xlarge nodes)", fontsize=8,
            color=INK_SOFT, va="top")
    for i, (x, stage) in enumerate(zip(xs, stages)):
        _stage(ax, x, y, width, height, i + 1, stage)
        if i:
            ax.annotate("", xy=(x - 0.02, y + height / 2),
                        xytext=(xs[i - 1] + width + 0.02, y + height / 2),
                        arrowprops={"arrowstyle": "-|>", "color": INK_SOFT,
                                    "lw": 1.1, "shrinkA": 0, "shrinkB": 0})
    # Side jobs that ran on the same cluster but outside the main flow
    ax.add_patch(FancyBboxPatch((band[0], -0.42), band[1] - band[0], 0.38,
                                boxstyle="round,pad=0,rounding_size=0.06",
                                facecolor="white", edgecolor="#CBD2D9",
                                lw=1.0, ls=(0, (3, 2))))
    ax.text(band[0] + 0.14, -0.23, "Side jobs:  stages 2 to 4 rerun "
            "with a 9:00 window  ·  replays parsed (293 matches)",
            fontsize=7.8, color=INK_SOFT, va="center")
    title(ax, "Data pipeline", pad=2)
    return fig


# ------------------------------------------------------------- data checks
def funnel_figure(funnel):
    """Matches removed by each filtering step, and matches kept after it.

    With ``rows_ranked``/``rows_unranked`` columns, each bar is stacked by
    queue; ``share_of_first`` falls back to ``share_of_ranked`` (old JSON).
    """
    start = funnel.iloc[0]
    steps = funnel.iloc[1:].assign(
        removed=-funnel["matches"].diff().iloc[1:].astype(int))
    share = ("share_of_first" if "share_of_first" in funnel
             else "share_of_ranked")
    by_queue = {"rows_ranked", "rows_unranked"} <= set(funnel.columns)
    fig, ax = plt.subplots(figsize=(NARROW, 2.9))
    y = np.arange(len(steps))[::-1]
    largest = steps["removed"].idxmax()
    if by_queue:  # stacked removed-row bars, ranked then unranked
        removed = -funnel[["rows_ranked", "rows_unranked"]].diff().iloc[1:]
        ax.barh(y, removed["rows_ranked"], color=SLATE, height=0.62,
                label="Ranked")
        ax.barh(y, removed["rows_unranked"], left=removed["rows_ranked"],
                color=SLATE_LIGHT, height=0.62, label="Unranked")
        ax.legend(loc="lower right")
        removed_rows = removed.sum(axis=1)
        limit = removed_rows.max()
    else:
        colors = [SLATE if i == largest else SLATE_LIGHT
                  for i in steps.index]
        ax.barh(y, steps["removed"], color=colors, height=0.62)
        limit = steps["removed"].max()
    for yi, row in zip(y, steps.itertuples()):
        pos = (removed_rows[row.Index] if by_queue else row.removed)
        label = f"−{row.removed:,}" if row.removed else "0"
        ax.text(pos + limit * 0.015, yi, label, va="center", fontsize=8.5,
                color=INK)
        ax.text(1.02, yi, f"{row.matches:,} ({getattr(row, share):.0%})",
                va="center", fontsize=8.5, color=INK_SOFT,
                transform=ax.get_yaxis_transform())
    ax.text(1.02, len(steps) - 0.35, "Kept", fontsize=8.5, weight="bold",
            color=INK_SOFT, transform=ax.get_yaxis_transform())
    ax.set_yticks(y, steps["step"])
    ax.set_xlim(0, limit * 1.2)
    ax.set_xticks([])
    bare(ax)
    title(ax, "Matches removed at each filtering step",
          sub=f"Start: {start['matches']:,} Normal-mode matches "
              "(ranked and unranked)")
    fig.tight_layout()
    align_to_labels(fig, ax)
    return fig


def _day_labels(index):
    """Short horizontal date labels ("Nov 13") every fifth day."""
    ticks = index[::5]
    return ticks, [f"{d:%b} {d.day}" for d in ticks]


def overview_figure(days, durations, badges, ranks):
    """Matches per day, match length and average rank of the kept matches."""
    fig, axes = plt.subplots(1, 3, figsize=(WIDE, 3.3),
                             gridspec_kw={"width_ratios": [1.25, 1, 1]})
    days = days.assign(day=pd.to_datetime(days["day"])).set_index("day")
    every_day = pd.date_range(days.index.min(), days.index.max(), freq="D")
    counts = days["count"].reindex(every_day, fill_value=0)
    thin = counts < 0.5 * counts.max()
    axes[0].bar(counts.index, counts, width=0.75,
                color=np.where(thin, SLATE_LIGHT, SLATE))
    ticks, labels = _day_labels(counts.index)
    axes[0].set_xticks(ticks, labels)
    note(axes[0], 0.99, 0.97, "Light bars: under half\nthe busiest day",
         transform=axes[0].transAxes, ha="right", va="top", fontsize=7.5)
    title(axes[0], "Matches per day", "a")

    axes[1].bar(durations["minutes"], durations["count"], width=1.0,
                color=SLATE, edgecolor="white", linewidth=0.3)
    cut = config.MIN_DURATION_S / 60
    axes[1].axvline(cut, color=TERRACOTTA, lw=1.1, ls=(0, (3, 2)))
    note(axes[1], cut + 1.5, durations["count"].max() * 0.95,
         "10-min\nminimum", va="top", fontsize=7.5)
    order = durations.sort_values("minutes")
    median = order["minutes"].iloc[
        np.searchsorted(order["count"].cumsum(), order["count"].sum() / 2)]
    note(axes[1], 0.99, 0.97, f"Median {median:.0f} min",
         transform=axes[1].transAxes, ha="right", va="top", fontsize=7.5)
    axes[1].set_xlabel("Minutes")
    axes[1].xaxis.set_major_locator(MultipleLocator(20))
    title(axes[1], "Match length", "b")

    badges = badges.dropna(subset=["average_badge"])  # unranked: no badge
    tiers = (badges.assign(tier=badges["average_badge"] // 10)
             .groupby("tier", as_index=False)["matches"].sum())
    axes[2].barh(np.arange(len(tiers)), tiers["matches"], color=SLATE,
                 height=0.68)
    axes[2].set_yticks(np.arange(len(tiers)),
                       [ranks.get(t, t) for t in tiers["tier"]])
    axes[2].invert_yaxis()
    axes[2].xaxis.set_major_formatter(THOUSANDS)
    value_grid(axes[2], "x")
    bare(axes[2], "left")
    axes[2].spines["left"].set_color(MUTED)
    title(axes[2], "Average rank of the match", "c")
    for ax in axes[:2]:
        ax.yaxis.set_major_formatter(THOUSANDS)
        value_grid(ax, "y")
        bare(ax, "bottom")
    axes[0].set_ylabel("Matches")
    axes[2].set_xlabel("Matches")
    fig.tight_layout(w_pad=2.5)
    return fig


def _strip(ax, groups, ks, color=SLATE_LIGHT, seed=0):
    """Jittered dots per k with a dark bar at each median."""
    rng = np.random.default_rng(seed)
    for k, values in zip(ks, groups):
        ax.scatter(k + rng.uniform(-0.16, 0.16, len(values)), values, s=10,
                   color=color, alpha=0.75, linewidths=0)
        ax.plot([k - 0.26, k + 0.26], [np.median(values)] * 2, color=SLATE,
                lw=2.4, solid_capstyle="butt")


def decile_figure(deciles, control=None):
    """Win rate by within-hero fight-score decile (1 = most passive).

    ``deciles`` has ``decile`` and ``win_rate``; ``control`` (optional,
    the ``fight_control`` table) adds the fight-score coefficient without
    and with the early soul lead to the subtitle.
    """
    fig, ax = plt.subplots(figsize=(NARROW, 2.9))
    x, rate = deciles["decile"], deciles["win_rate"] * 100
    ax.axhline(50, color=MUTED, lw=0.8, ls=(0, (3, 2)), zorder=1)
    ax.plot(x, rate, "-", color=SLATE_LIGHT, lw=1.6, zorder=2)
    ax.scatter(x, rate, s=34, color=[TEAL] + [SLATE] * (len(x) - 2)
               + [TERRACOTTA], edgecolor="white", linewidth=0.6, zorder=3)
    for xi, yi, align in [(x.iloc[0], rate.iloc[0], "left"),
                          (x.iloc[-1], rate.iloc[-1], "right")]:
        ax.annotate(f"{yi:.1f}%", (xi, yi), xytext=(0, 8),
                    textcoords="offset points", ha="center", fontsize=8.5,
                    color=INK, weight="semibold")
    ax.set_xticks(range(1, 11))
    ax.set_xlim(0.5, 10.5)
    ax.set_ylim(rate.min() - 1.5, rate.max() + 2)
    ax.set_xlabel("Fight-score decile within hero "
                  "(1 = most passive, 10 = most aggressive)")
    ax.set_ylabel("Win rate (%)")
    value_grid(ax, "y")
    bare(ax, "bottom")
    sub = "Ranked players in tenths of their hero's fight score"
    if control is not None and len(control) > 1:
        sub += ("; coefficient "
                f"{control['fight_score'].iloc[0]:+.3f}, "
                f"{control['fight_score'].iloc[1]:+.3f} with the 6:00 soul "
                "lead")
    title(ax, "Win rate rises steadily with how much a player fights",
          sub=sub)
    fig.tight_layout()
    return fig


LOCATION_LABELS = {
    "lane_frac": "Share of the first eight minutes spent in the own lane",
    "path_len": "Distance travelled in the first eight minutes (map units)",
    "center_frac": "Share of the first eight minutes near the map centre",
    "opp_frac": "Share of the first eight minutes on the opponents' half"}


def location_figure(table, metric="lane_frac", scheme="archetype",
                    min_players=50):
    """Replay-position metric per archetype: mean and bootstrap 95% CI.

    ``table`` is the CSV written by ``scripts/verify_location.py``; only the
    all-heroes rows of one scheme and single archetypes (not differences)
    are drawn. Groups with fewer than ``min_players`` replay players are
    drawn hollow and grey, because their intervals are too wide to read.
    """
    top = table[(table["hero_id"].astype(str) == "all")
                & (table["scheme"] == scheme) & (table["metric"] == metric)
                & ~table["archetype"].astype(str).str.contains(" - ")]
    top = top.assign(small=top["n_players"] < min_players).sort_values(
        ["small", "mean"], ascending=[True, False]).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(NARROW, 0.36 * len(top) + 1.2))
    y = np.arange(len(top))
    for yi, row in zip(y, top.itertuples()):
        style = str(row.archetype)
        color = MUTED if row.small else STYLE_COLORS.get(style, SLATE)
        ax.hlines(yi, row.ci_lo, row.ci_hi, color=color, lw=2.2,
                  alpha=0.45 if row.small else 0.9, zorder=2)
        ax.plot(row.mean, yi, STYLE_MARKERS.get(style, "o"), ms=7,
                color=color, mfc="white" if row.small else color,
                mec=color, mew=1.2, zorder=3)
        label = f"{row.mean:.3f}   n = {int(row.n_players):,}"
        if row.small:
            label = f"n = {int(row.n_players):,}, too few to read"
        note(ax, 1.01, yi, label, transform=ax.get_yaxis_transform(),
             va="center", fontsize=8)
    ax.set_yticks(y, top["archetype"].astype(str))
    ax.invert_yaxis()
    ax.set_xlabel(LOCATION_LABELS.get(metric, metric.replace("_", " ")))
    value_grid(ax, "x")
    bare(ax, "bottom")
    fighter = top.loc[top["archetype"] == "Fighter", "mean"]
    laner = top.loc[top["archetype"] == "Laner", "mean"]
    heading = "Share of time in the own lane, by archetype"
    if metric == "lane_frac" and len(fighter) and len(laner):
        heading = ("Fighters spend slightly less of the early game in their "
                   "own lane than Laners")
    title(ax, heading, sub="293 replayed matches, all heroes pooled; "
          "lines: bootstrap 95% intervals over matches")
    fig.tight_layout()
    align_to_labels(fig, ax)
    return fig


def k_selection_figure(k_table, summary):
    """Silhouette and stability for each k, and the k chosen per hero."""
    fig, axes = plt.subplots(1, 3, figsize=(WIDE, 3.2))
    ks = sorted(k_table["k"].unique())
    for ax, metric, text, panel in [
            (axes[0], "silhouette", "Silhouette", "a"),
            (axes[1], "stability", "Half-sample stability (ARI)", "b")]:
        _strip(ax, [k_table.loc[k_table["k"] == k, metric] for k in ks], ks)
        title(ax, text, panel)
        value_grid(ax, "y")
    axes[1].axhline(config.STABILITY_MIN, color=TERRACOTTA, lw=1.0,
                    ls=(0, (3, 2)))
    note(axes[1], ks[0] - 0.4, config.STABILITY_MIN + 0.02,
         f"Stable at {config.STABILITY_MIN}", va="bottom", fontsize=7.5)
    note(axes[0], 0.99, 0.97, "Dots: heroes\nBars: median",
         transform=axes[0].transAxes, ha="right", va="top", fontsize=7.5)
    counts = summary["k"].value_counts().reindex(ks, fill_value=0)
    bars = axes[2].bar(ks, counts, color=SLATE, width=0.6)
    axes[2].bar_label(bars, padding=2, fontsize=8.5, color=INK)
    axes[2].set_yticks([])
    bare(axes[2], "bottom")
    title(axes[2], "Heroes per chosen k", "c")
    for ax in axes:
        ax.set_xticks(ks)
        ax.set_xlabel("Number of archetypes, k")
        if ax is not axes[2]:
            bare(ax, "bottom")
    fig.tight_layout(w_pad=2.5)
    return fig


# --------------------------------------------------------------- archetypes
def radar_figure(named, hero_ids, names, clip=1.5):
    """Each archetype's standardized profile, one panel per hero."""
    angles = np.linspace(0, 2 * np.pi, len(config.FEATURES), endpoint=False)
    closed = np.append(angles, angles[0])
    columns = 4
    rows = int(np.ceil(len(hero_ids) / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(WIDE, 3.1 * rows + 0.9),
                             subplot_kw={"polar": True})
    ring = np.linspace(0, 2 * np.pi, 120)
    for index, (ax, hero_id) in enumerate(zip(np.ravel(axes), hero_ids)):
        hero = named[named["hero_id"] == hero_id].sort_values("archetype")
        seen = {}
        handles = []
        for row in hero.itertuples():
            values = np.clip([getattr(row, f"z_{f}")
                              for f in config.FEATURES], -clip, clip)
            color = STYLE_COLORS.get(row.style, MUTED)
            repeat = seen.get(row.style, 0)
            dash = ["-", (0, (4, 2)), (0, (1, 1.5))][repeat % 3]
            seen[row.style] = repeat + 1
            share = row.players / hero["players"].sum()
            # One decimal for groups under 1%, so none reads as 0%
            share_text = f"{share:.0%}" if share >= 0.01 else f"{share:.1%}"
            line, = ax.plot(closed, np.append(values, values[0]),
                            color=color, lw=1.5, ls=dash,
                            label=f"{row.archetype} {row.style} {share_text}")
            ax.fill(closed, np.append(values, values[0]), color=color,
                    alpha=0.07)
            handles.append(line)
        ax.plot(ring, np.zeros_like(ring), color=INK_SOFT, lw=0.7,
                ls=(0, (2, 2)))
        ax.set_xticks(angles, [SHORT_LABELS[f] for f in config.FEATURES],
                      fontsize=6.8, color=INK_SOFT)
        ax.tick_params(axis="x", pad=-1)
        ax.set_ylim(-clip, clip)
        ax.set_yticks([-1, 0, 1], ["−1", "0", "+1"] if index == 0
                      else [], fontsize=6.5, color=MUTED)
        ax.set_rlabel_position(90)
        ax.grid(color=GRID, lw=0.7)
        ax.spines["polar"].set_visible(False)
        ax.set_title(names.get(hero_id, hero_id), loc="center", pad=16,
                     fontsize=10)
        ax.legend(handles=handles, loc="upper center",
                  bbox_to_anchor=(0.5, -0.06), fontsize=7, ncol=2,
                  handlelength=1.6, columnspacing=0.8)
    for ax in np.ravel(axes)[len(hero_ids):]:
        ax.set_visible(False)
    styles = set(named.loc[named["hero_id"].isin(hero_ids), "style"])
    handles = [plt.Line2D([], [], color=STYLE_COLORS[s], lw=2, label=s)
               for s in STYLE_COLORS if s in styles]
    handles.append(plt.Line2D([], [], color=INK_SOFT, lw=0.8,
                              ls=(0, (2, 2)), label="Hero average (z = 0)"))
    fig.legend(handles=handles, loc="upper left", ncol=len(handles),
               bbox_to_anchor=(0.005, 0.965))
    fig.suptitle("Archetype profiles of the eight most-played heroes",
                 x=0.01, y=0.995, ha="left", fontsize=11, weight="semibold")
    fig.subplots_adjust(left=0.06, right=0.94, top=0.86, bottom=0.1,
                        wspace=0.55, hspace=0.55)
    return fig


HDBSCAN_COLORS = [SLATE, GOLD, VIOLET, TEAL, TERRACOTTA]


def umap_figure(embeddings, hero_ids, names, named):
    """Each hero's UMAP map, colored by K-means archetype and HDBSCAN."""
    fig, axes = plt.subplots(len(hero_ids), 2,
                             figsize=(NARROW + 1.3, 3.6 * len(hero_ids)),
                             squeeze=False)
    for row, hero_id in enumerate(hero_ids):
        embedded = embeddings[hero_id]
        styles = (named[named["hero_id"] == hero_id]
                  .set_index("archetype")["style"])
        hero = names.get(hero_id, hero_id)
        for ax, column, text in [(axes[row, 0], "archetype",
                                  "K-means archetypes"),
                                 (axes[row, 1], "hdbscan",
                                  "HDBSCAN clusters")]:
            handles = []
            noise = embedded[column] < 0
            if noise.any():
                ax.scatter(embedded.loc[noise, "umap_x"],
                           embedded.loc[noise, "umap_y"], s=2,
                           color="#D9DEE3", linewidths=0, rasterized=True)
                handles.append(plt.Line2D(
                    [], [], ls="none", marker="o", ms=5, color="#D9DEE3",
                    label=f"Noise {noise.mean():.0%}"))
            for i, (label, group) in enumerate(
                    embedded[~noise].groupby(column)):
                if column == "archetype":
                    style = styles.get(label, "")
                    color = STYLE_COLORS.get(style, MUTED)
                    name = f"{label} {style}"
                else:
                    color = HDBSCAN_COLORS[i % len(HDBSCAN_COLORS)]
                    name = f"Cluster {label + 1}"
                ax.scatter(group["umap_x"], group["umap_y"], s=3,
                           color=color, alpha=0.8, linewidths=0,
                           rasterized=True)
                handles.append(plt.Line2D(
                    [], [], ls="none", marker="o", ms=5, color=color,
                    label=f"{name} {len(group) / len(embedded):.0%}"))
            ax.legend(handles=handles, loc="best", fontsize=7.5,
                      handletextpad=0.2, borderaxespad=0.2)
            # Leave out the few stray points far from every cluster
            for axis, setter in [("umap_x", ax.set_xlim),
                                 ("umap_y", ax.set_ylim)]:
                low, high = embedded[axis].quantile([0.005, 0.995])
                margin = (high - low) * 0.06
                setter(low - margin, high + margin)
            ax.set_xticks([])
            ax.set_yticks([])
            bare(ax)
            title(ax, f"{hero}: {text}")
    fig.tight_layout(h_pad=2.5, w_pad=2.0)
    return fig


# ---------------------------------------------------------------- outcomes
def gap_figure(rates, named, names, top=16, limit=6.0):
    """Each archetype's win-rate gap to its hero, for the top heroes.

    Intervals wider than ``limit`` points are cut at the edge and end in
    an arrowhead. Uses the match-clustered ``gap_low``/``gap_high`` if
    ``rates`` has them, otherwise the Wilson interval of the win rate.
    """
    clustered = "gap_low" in rates and rates["gap_low"].notna().all()
    merged = rates.merge(named[["hero_id", "archetype", "style"]],
                         on=["hero_id", "archetype"])
    heroes = (merged.groupby("hero_id")["games"].sum()
              .sort_values(ascending=False).head(top).index[::-1])
    fig, ax = plt.subplots(figsize=(NARROW, 0.4 * len(heroes) + 1.3))
    for y, hero_id in enumerate(heroes):
        if y % 2:
            ax.axhspan(y - 0.5, y + 0.5, color=ROW_SHADE, lw=0, zorder=0)
        hero = merged[merged["hero_id"] == hero_id]
        offsets = np.linspace(-0.24, 0.24, len(hero)) if len(hero) > 1 \
            else [0.0]
        for offset, row in zip(offsets, hero.itertuples()):
            if clustered:  # match-clustered interval of the gap itself
                low, high = row.gap_low * 100, row.gap_high * 100
            else:  # Wilson interval of the rate (player level, narrow)
                low = (row.ci_low - row.hero_win_rate) * 100
                high = (row.ci_high - row.hero_win_rate) * 100
            color = STYLE_COLORS.get(row.style, MUTED)
            yy = y + offset
            ax.plot([max(low, -limit), min(high, limit)], [yy, yy],
                    color=color, lw=1.3, solid_capstyle="butt")
            for end, cut, marker in [(low, -limit, "<"), (high, limit, ">")]:
                if abs(end) > limit and np.sign(end) == np.sign(cut):
                    ax.plot(cut, yy, marker=marker, ms=4, color=color)
            ax.plot(row.gap * 100, yy, STYLE_MARKERS.get(row.style, "o"),
                    color=color, ms=4.5, mec="white", mew=0.5)
            if len(hero) > 2:  # number the points of multi-archetype heroes
                ax.annotate(str(row.archetype),
                            (min(high, limit), yy), xytext=(4, 0),
                            textcoords="offset points", va="center",
                            fontsize=6.5, color=INK_SOFT)
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_xlim(-limit - 0.4, limit + 0.6)
    ax.set_ylim(-0.6, len(heroes) - 0.4)
    ax.set_yticks(range(len(heroes)), [names.get(h, h) for h in heroes])
    ax.xaxis.set_major_locator(MultipleLocator(2))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:+.0f}"
                                               if v else "0"))
    ax.set_xlabel("Archetype win rate minus hero win rate "
                  "(percentage points, 95% CI)")
    value_grid(ax, "x")
    bare(ax, "bottom")
    top_legend(ax, style_handles(merged["style"]))
    title(ax, "Win-rate gap of each archetype to its hero", pad=26)
    fig.tight_layout()
    align_to_labels(fig, ax)
    return fig


def fight_gap_figure(rates, named):
    """Every archetype's fight score against its win-rate gap."""
    merged = rates.merge(named[["hero_id", "archetype", "fight_score",
                                "style"]], on=["hero_id", "archetype"])
    slope, intercept = analysis.fight_gap_fit(rates, named)
    fig, ax = plt.subplots(figsize=(NARROW, 4.4))
    for style, group in merged.groupby("style"):
        ax.scatter(group["fight_score"], group["gap"] * 100,
                   s=np.sqrt(group["games"]) / 2.2,
                   marker=STYLE_MARKERS.get(style, "o"),
                   color=STYLE_COLORS.get(style, MUTED), alpha=0.8,
                   edgecolors="white", linewidths=0.5, zorder=3)
    xs = np.linspace(merged["fight_score"].min(),
                     merged["fight_score"].max(), 50)
    ax.plot(xs, intercept + slope * xs, color=INK, lw=1.1, zorder=4)
    ax.annotate(f"Weighted fit: {slope:+.1f} points\nper unit of fight score",
                (xs[-8], intercept + slope * xs[-8]), xytext=(-150, 18),
                textcoords="offset points", fontsize=8.5, color=INK,
                arrowprops={"arrowstyle": "-", "color": INK_SOFT,
                            "lw": 0.7})
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.set_xlabel("Fight score (mean z of kills+assists and hero damage)")
    ax.set_ylabel("Win-rate gap to hero (points)")
    value_grid(ax, "y")
    top_legend(ax, style_handles(merged["style"]))
    note(ax, 1.0, 1.035, "Area: games (square-root scale)",
         transform=ax.transAxes,
         ha="right", va="bottom", fontsize=7.5)
    title(ax, "Fight score and win-rate gap of every archetype", pad=26)
    fig.tight_layout()
    return fig


def tier_figure(summary, ranks):
    """Win-rate gap of the most and least aggressive archetypes by rank."""
    summary = summary.dropna(subset=["tier"])  # skip unranked matches
    tiers = sorted(summary["tier"].unique())
    fig, ax = plt.subplots(figsize=(NARROW, 4.3))
    # Passive first, so the legend reads left to right as the data do
    kinds = [("Most passive", TEAL, "s", 0.13),
             ("Most aggressive", TERRACOTTA, "o", -0.13)]
    for kind, color, marker, offset in kinds:
        group = summary[summary["kind"] == kind].set_index("tier")
        group = group.reindex(tiers)
        y = np.arange(len(tiers)) + offset
        half = 1.96 * group["se"] * 100
        ax.hlines(y, group["gap"] * 100 - half, group["gap"] * 100 + half,
                  color=color, lw=1.3)
        ax.plot(group["gap"] * 100, y, marker, color=color, ms=5.5,
                mec="white", mew=0.6, label=f"{kind} archetype")
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_yticks(np.arange(len(tiers)), [ranks.get(t, t) for t in tiers])
    ax.invert_yaxis()
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:+.0f}"
                                               if v else "0"))
    ax.set_xlabel("Win-rate gap to hero in the same rank (points, 95% CI)")
    value_grid(ax, "x")
    bare(ax, "bottom")
    top_legend(ax, ax.get_legend_handles_labels()[0])
    title(ax, "Win-rate gap by rank tier", pad=26)
    fig.tight_layout()
    align_to_labels(fig, ax)
    return fig


def _density(points, extent, bins=60, smooth=1.0):
    """Smoothed 2-D histogram of death positions that sums to 1."""
    from scipy.ndimage import gaussian_filter
    counts, _, _ = np.histogram2d(points["x"], points["y"], bins=bins,
                                  range=[extent[:2], extent[2:]])
    counts = gaussian_filter(counts.T, sigma=smooth)
    return counts / max(counts.sum(), 1e-12)


def _death_maps(deaths, named, hero_ids, extent):
    """Density maps of each hero's most passive and most aggressive pair."""
    maps = []
    for hero_id in hero_ids:
        hero = named[named["hero_id"] == hero_id]
        pair = hero.loc[[hero["fight_score"].idxmin(),
                         hero["fight_score"].idxmax()]]
        row = []
        for info in pair.itertuples():
            points = deaths[(deaths["hero_id"] == hero_id)
                            & (deaths["archetype"] == info.archetype)]
            row.append((info, len(points), _density(points, extent)))
        maps.append(row)
    return maps


def death_figure(deaths, named, hero_ids, names, max_time=None):
    """Where each hero's most passive and most aggressive archetypes die.

    Columns: death density of the archetype with the lowest fight score,
    of the one with the highest, and their difference (teal: the passive
    archetype dies there relatively more often; terracotta: the aggressive
    one does). ``max_time`` keeps deaths up to that game time in seconds.
    """
    if max_time is not None:
        deaths = deaths[deaths["t"] <= max_time]
    extent = (deaths["x"].quantile(0.002), deaths["x"].quantile(0.998),
              deaths["y"].quantile(0.002), deaths["y"].quantile(0.998))
    maps = _death_maps(deaths, named, hero_ids, extent)
    scale = max(np.log1p(m * 1e4).max() for row in maps for _, _, m in row)
    limit = np.quantile(np.abs(np.concatenate(
        [(row[0][2] - row[1][2]).ravel() for row in maps])), 0.999)
    rows = len(hero_ids)
    fig = plt.figure(figsize=(WIDE, 2.55 * rows + 1.1))
    grid = GridSpec(rows + 1, 3, figure=fig,
                    height_ratios=[1] * rows + [0.05], hspace=0.22,
                    wspace=0.06, top=0.92, bottom=0.06, left=0.06,
                    right=0.99)
    headers = ["Most passive archetype", "Most aggressive archetype",
               "Difference (passive − aggressive)"]
    for r, (hero_id, row) in enumerate(zip(hero_ids, maps)):
        for c in range(3):
            ax = fig.add_subplot(grid[r, c])
            if c < 2:
                info, count, density = row[c]
                image = ax.imshow(np.log1p(density * 1e4), origin="lower",
                                  extent=extent, cmap=SEQUENTIAL, vmin=0,
                                  vmax=scale, aspect="equal")
                caption = f"{info.archetype}. {info.label}, {count:,} deaths"
                density_image = image
            else:
                diff_image = ax.imshow(row[0][2] - row[1][2], origin="lower",
                                       extent=extent, cmap=DIVERGING,
                                       vmin=-limit, vmax=limit,
                                       aspect="equal")
                caption = ""
            note(ax, 0, -0.03, caption, transform=ax.transAxes, va="top",
                 fontsize=7.8)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(True)
                spine.set_color(GRID)
            if r == 0:
                ax.set_title(headers[c], fontsize=9.5, pad=8)
            if c == 0:
                ax.set_ylabel(names.get(hero_id, hero_id), fontsize=10.5,
                              color=INK, weight="bold", labelpad=8)
    for image, cell, ends in [
            (density_image, grid[rows, :2], ("Fewer deaths", "More deaths")),
            (diff_image, grid[rows, 2], ("Aggressive dies more",
                                         "Passive dies more"))]:
        bar = fig.colorbar(image, cax=fig.add_subplot(cell),
                           orientation="horizontal")
        bar.set_ticks([])
        bar.outline.set_visible(False)
        for x, text, align in [(0, ends[0], "left"), (1, ends[1], "right")]:
            note(bar.ax, x, -0.6, text, transform=bar.ax.transAxes, ha=align,
                 va="top", fontsize=8)
    fig.suptitle("Death locations in the first 15 minutes", x=0.06,
                 ha="left", y=0.99, fontsize=11, weight="semibold")
    return fig


# ------------------------------------------------------------------ models
def model_figure(metrics, gains=None):
    """Test AUC of every model for both learners.

    The two learners land within 0.002 AUC of each other, so their values
    are printed in two aligned columns to the right of the plot instead of
    next to the markers, where they would overlap. ``gains`` (optional,
    the bootstrap table with ``comparison`` and ``auc_gain``) supplies the
    archetype gains in the last column; without it they are computed from
    ``metrics``.
    """
    models = list(dict.fromkeys(metrics["model"]))
    # The tree learner is XGBoost, or Spark GBT in older results
    tree = "xgb" if (metrics["learner"] == "xgb").any() else "gbt"
    tree_label = {"xgb": "XGBoost", "gbt": "Gradient-boosted trees"}[tree]
    learners = [("logistic", "Logistic regression", SLATE, "o"),
                (tree, tree_label, GOLD, "D")]
    table = metrics.pivot(index="model", columns="learner",
                          values="auc").loc[models]
    letters = [m.split(":")[0] for m in models]
    gain_text = {}
    for target, base in [("B", "A"), ("D", "C")]:
        if {target, base} <= set(letters):
            value = (table["logistic"].iloc[letters.index(target)]
                     - table["logistic"].iloc[letters.index(base)])
            if gains is not None:  # same value as the bootstrap table
                match = gains[gains["comparison"] == f"{target}_logistic vs "
                              f"{base}_logistic"]
                if len(match):
                    value = float(match["auc_gain"].iloc[0])
            digits = 3 if abs(value) >= 0.01 else 4
            gain_text[target] = f"+{value:.{digits}f} vs {base}"
    fig, ax = plt.subplots(figsize=(NARROW, 0.5 * len(models) + 1.35))
    y = np.arange(len(models))
    # Each learner gets its own lane within a feature set, so the markers
    # never sit on top of each other even when the AUCs are equal
    start = metrics["auc"].min() - 0.006
    for (learner, label, color, marker), offset in zip(learners,
                                                       (-0.15, 0.15)):
        ax.hlines(y + offset, start, table[learner], color=color, lw=2.2,
                  alpha=0.55, zorder=1)
        ax.plot(table[learner], y + offset, marker, color=color, ms=6.5,
                mec="white", mew=0.7, label=label, zorder=3)
    for yi in y[1::2]:
        ax.axhspan(yi - 0.5, yi + 0.5, color=ROW_SHADE, lw=0, zorder=0)
    columns = [(1.03, "Logistic", table["logistic"]),
               (1.2, tree_label.split()[0], table[tree])]
    for x, header, values in columns:
        note(ax, x, -0.85, header, transform=ax.get_yaxis_transform(),
             va="center", fontsize=8, weight="semibold")
        for yi, value in zip(y, values):
            note(ax, x, yi, f"{value:.3f}", transform=ax.get_yaxis_transform(),
                 va="center", fontsize=8.5, color=INK, clip_on=False)
    note(ax, 1.4, -0.85, "Gain from\narchetypes", fontsize=8,
         weight="semibold", transform=ax.get_yaxis_transform(),
         va="center", linespacing=1.1)
    for yi, letter in zip(y, letters):
        if letter in gain_text:
            note(ax, 1.4, yi, gain_text[letter], fontsize=8.5,
                 transform=ax.get_yaxis_transform(), va="center",
                 color=TERRACOTTA if letter == "D" else INK)
    ax.set_yticks(y, models)
    ax.invert_yaxis()
    ax.set_ylim(len(models) - 0.45, -1.3)
    ax.set_xlim(start, metrics["auc"].max() + 0.006)
    ax.xaxis.set_major_locator(MultipleLocator(0.01))
    ax.set_xlabel("Test AUC (142,412 ranked test matches)")
    value_grid(ax, "x")
    bare(ax, "bottom")
    top_legend(ax, ax.get_legend_handles_labels()[0], y=1.0)
    title(ax, "Archetypes add little once the 6:00 soul lead is known",
          sub="Test AUC of the five feature sets; the soul lead (C) adds more "
              "than the archetypes (B)", pad=24)
    fig.tight_layout()
    fig.subplots_adjust(right=0.6)
    align_to_labels(fig, ax)
    return fig


CALIBRATION_STYLE = {"A": (SLATE_LIGHT, "o", "A: rank, heroes, bans"),
                     "C": (GOLD, "s", "C: A + 6:00 soul lead"),
                     "D": (SLATE, "D", "D: C + archetypes")}


def calibration_figure(calibration, models=("A", "C", "D"),
                       learner="logistic"):
    """Calibration error of the logistic models, one panel per model.

    Each panel shows, for ten equal-size probability bins, the observed
    minus the mean predicted Team 0 win rate in percentage points, as a
    stem from zero (perfect calibration). The panels share one scale, so
    the models compare directly; bins more than one point off are drawn
    in terracotta, and each panel names its mean absolute error.
    """
    parts = {m: calibration[calibration["model"] == f"{m}_{learner}"]
             .sort_values("mean_pred") for m in models}
    parts = {m: p for m, p in parts.items() if len(p)}
    errors = {m: (p["observed"] - p["mean_pred"]).to_numpy() * 100
              for m, p in parts.items()}
    worst = max(np.abs(e).max() for e in errors.values())
    limit = max(2.0, np.ceil(worst + 0.4))
    fig, axes = plt.subplots(1, len(parts), figsize=(WIDE, 3.0),
                             sharey=True)
    for ax, (model, part) in zip(np.atleast_1d(axes), parts.items()):
        pred, error = part["mean_pred"].to_numpy() * 100, errors[model]
        off = np.abs(error) > 1
        ax.axhspan(-1, 1, color=ROW_SHADE, lw=0, zorder=0)
        ax.axhline(0, color=INK_SOFT, lw=0.9, zorder=1)
        ax.vlines(pred, 0, error, color=np.where(off, TERRACOTTA, SLATE),
                  lw=1.6, zorder=2)
        ax.scatter(pred, error, s=26, c=np.where(off, TERRACOTTA, SLATE),
                   edgecolors="white", linewidths=0.6, zorder=3)
        ax.set(xlim=(15, 85), ylim=(-limit, limit),
               xlabel="Predicted Team 0 win chance (%)")
        value_grid(ax, "y")
        bare(ax, "bottom")
        label = CALIBRATION_STYLE.get(model, (None, None, model))[2]
        title(ax, label, sub=f"mean error {np.abs(error).mean():.2f} points, "
              f"largest {np.abs(error).max():.1f}", pad=6)
    first = np.atleast_1d(axes)[0]
    first.set_ylabel("Observed − predicted win rate (points)")
    note(first, 16, 1.06, "within ±1 point", ha="left", va="bottom",
         fontsize=7.8)
    fig.suptitle("Predicted win chances can be taken at face value: every "
                 f"bin is within {worst:.1f} points of the observed rate",
                 x=0.01, ha="left", y=0.995, fontsize=11, weight="semibold")
    fig.tight_layout(w_pad=2.5, rect=(0, 0, 1, 0.94))
    return fig


GROUP_COLORS = {"Soul lead": GOLD, "Rank": SLATE, "Archetypes": VIOLET,
                "Heroes": SLATE_LIGHT, "Bans": "#D3DBE1"}


def importance_figure(importances, names, top=15):
    """The features of the full boosted-tree model with the most gain."""
    best = importances.nlargest(top, "importance").iloc[::-1]
    groups = best["feature"].map(analysis.feature_group)
    fig, ax = plt.subplots(figsize=(NARROW, 0.27 * top + 1.2))
    y = np.arange(len(best))
    bars = ax.barh(y, best["importance"], height=0.68,
                   color=[GROUP_COLORS.get(g, MUTED) for g in groups])
    ax.bar_label(bars, labels=[f"{v:.1%}" for v in best["importance"]],
                 padding=3, fontsize=8, color=INK)
    ax.set_yticks(y, [readable_feature(f, names) for f in best["feature"]])
    ax.set_xticks([])
    ax.set_xlim(0, best["importance"].max() * 1.15)
    bare(ax)
    handles = [plt.Rectangle((0, 0), 1, 1, color=GROUP_COLORS[g], label=g)
               for g in GROUP_COLORS if g in set(groups)]
    top_legend(ax, handles, y=1.0)
    title(ax, f"Top {top} features by share of split gain", pad=26)
    fig.tight_layout()
    align_to_labels(fig, ax)
    return fig


def shap_figure(result, rows=12):
    """SHAP summary (beeswarm) of the full boosted-tree model."""
    import shap
    fig = plt.figure(figsize=(NARROW, 4.8))
    shap.summary_plot(result.values, result.data, max_display=rows,
                      feature_names=result.labels, show=False,
                      plot_size=None, cmap=SHAP_MAP, alpha=0.8,
                      color_bar_label="Feature value")
    ax, bar = fig.axes[0], fig.axes[-1]
    ax.tick_params(axis="y", labelsize=9, colors=INK)
    ax.tick_params(axis="x", labelsize=9, colors=INK_SOFT)
    ax.set_xlabel("SHAP value (effect on the log-odds of a Team 0 win)",
                  fontsize=9.5, color=INK_SOFT)
    for spine in ("left", "top", "right"):
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color(MUTED)
    bar.tick_params(labelsize=8, colors=INK_SOFT)
    bar.set_ylabel("Feature value", fontsize=8.5, color=INK_SOFT,
                   labelpad=-4)
    title(ax, "Effect of each feature on the predicted win")
    align_to_labels(fig, ax)
    return fig


# ---------------------------------------------------------- shared styles
NULL_LABELS = {"gaussian": "Gaussian", "permutation": "Permutation",
               "copula": "Gaussian copula"}


def pooled_null_figure(null_table, k):
    """Pooled silhouette of the real data against three cluster-free nulls.

    ``null_table`` is ``pooled_null_comparison.csv`` from
    ``scripts/pooled_analysis.py`` (one row per k and null: ``real``,
    ``null_mean``, ``null_p95``, ``null_max``, ``p_value``). Each row is a
    dumbbell from the null's 95th percentile (hollow) to the real
    silhouette (diamond), labelled with the margin, so the length of the
    bar is the evidence for clustering. The right column counts the null
    draws that reach the real value.
    """
    rows = null_table[null_table["k"] == k].copy()
    rows["margin"] = rows["real"] - rows["null_p95"]
    rows = rows.sort_values("margin", ascending=False).reset_index(drop=True)
    real = float(rows["real"].iloc[0])
    fig, ax = plt.subplots(figsize=(NARROW, 0.55 * len(rows) + 1.45))
    y = np.arange(len(rows))
    for yi, row in zip(y, rows.itertuples()):
        ax.hlines(yi, row.null_p95, real, color=SLATE_LIGHT, lw=2.6,
                  zorder=1)
        ax.plot(row.null_p95, yi, "o", ms=8, mfc="white", mec=SLATE,
                mew=1.6, zorder=2)
        ax.plot(real, yi, "D", color=TERRACOTTA, ms=8, mec="white", mew=0.7,
                zorder=3)
        note(ax, (row.null_p95 + real) / 2, yi - 0.2, f"+{row.margin:.3f}",
             ha="center", va="bottom", fontsize=8, color=INK)
        draws = int(round(row.p_value * 101)) - 1  # draws >= real of 100
        label = (f"p = {row.p_value:.2f}; no draw reaches it" if draws == 0
                 else f"p = {row.p_value:.2f}; {draws} draws reach it "
                      f"(up to {row.null_max:.2f})")
        note(ax, 1.02, yi, label, transform=ax.get_yaxis_transform(),
             va="center", fontsize=8)
    ax.set_yticks(y, [NULL_LABELS.get(n, n) for n in rows["null"]])
    ax.set_ylim(len(rows) - 0.5, -0.85)
    ax.set_xlim(rows["null_p95"].min() - 0.008, real + 0.008)
    ax.set_xlabel("Silhouette (Euclidean), pooled K-means")
    value_grid(ax, "x")
    bare(ax, "bottom")
    handles = [plt.Line2D([], [], ls="none", marker="o", mfc="white",
                          mec=SLATE, mew=1.6, label="Null, 95th percentile"),
               plt.Line2D([], [], ls="none", marker="D", color=TERRACOTTA,
                          label="Real data")]
    top_legend(ax, handles, y=0.98)
    title(ax, "The real data are more clustered than every cluster-free "
          "null", sub=f"k = {k}, within-hero standardized features; "
          "100 draws per null; label: margin over the 95th percentile",
          pad=22)
    fig.tight_layout()
    fig.subplots_adjust(right=0.66)
    align_to_labels(fig, ax)
    return fig


def pca_variance_figure(pca, names, label_extremes=2):
    """Variance on the first two principal components, hero by hero.

    ``pca`` is ``pca_variance.csv`` from ``scripts/pooled_analysis.py``
    (``hero_id``, ``pc1``, ``pc2``; one row is ``pooled``). Each dot is a
    hero; the bar is the median and the diamond the pooled value, so the
    figure shows whether one axis dominates equally in every hero.
    """
    heroes = pca[pca["hero_id"].astype(str) != "pooled"].copy()
    heroes["hero_id"] = heroes["hero_id"].astype(int)
    pooled = pca[pca["hero_id"].astype(str) == "pooled"].iloc[0]
    fig, ax = plt.subplots(figsize=(NARROW, 2.6))
    rng = np.random.default_rng(0)
    for yi, (column, label) in enumerate([("pc1", "First component"),
                                          ("pc2", "Second component")]):
        values = heroes[column] * 100
        ax.scatter(values, yi + rng.uniform(-0.13, 0.13, len(values)), s=16,
                   color=SLATE_LIGHT, alpha=0.85, linewidths=0, zorder=2)
        ax.plot([values.median()] * 2, [yi - 0.24, yi + 0.24], color=SLATE,
                lw=2.4, solid_capstyle="butt", zorder=3)
        ax.plot(pooled[column] * 100, yi, "D", color=TERRACOTTA, ms=7,
                mec="white", mew=0.7, zorder=4)
        ordered = heroes.sort_values(column)
        extremes = pd.concat([ordered.head(label_extremes // 2),
                              ordered.tail(label_extremes // 2)])
        for hero in extremes.itertuples():
            note(ax, getattr(hero, column) * 100, yi - 0.3,
                 names.get(hero.hero_id, hero.hero_id), ha="center",
                 va="bottom", fontsize=7.5)
    ax.set_yticks([0, 1], ["First component", "Second component"])
    ax.invert_yaxis()
    ax.set_ylim(1.5, -0.7)
    ax.set_xlabel("Share of variance (%)")
    value_grid(ax, "x")
    bare(ax, "bottom")
    handles = [plt.Line2D([], [], ls="none", marker="o", color=SLATE_LIGHT,
                          label="One hero"),
               plt.Line2D([], [], color=SLATE, lw=2.4, label="Median hero"),
               plt.Line2D([], [], ls="none", marker="D", color=TERRACOTTA,
                          label=f"All heroes pooled "
                                f"({pooled['pc1'] * 100:.1f}% on the first)")]
    top_legend(ax, handles, y=0.98)
    title(ax, "One main axis of the same size in every hero",
          sub="Principal components of the 12 within-hero standardized "
              "features (127,786-player sample)", pad=22)
    fig.tight_layout()
    align_to_labels(fig, ax)
    return fig


# ------------------------------------------------- maps by time window
WINDOWS = [(0, 120), (120, 240), (240, 360), (360, 480)]


def _window_maps(points, rows, windows, extent, bins, smooth, count_by):
    """Density map and count of each row group in each time window."""
    maps = {}
    for label, mask in rows:
        group = points[mask]
        for c, (start, end) in enumerate(windows):
            part = group[(group["t"] >= start) & (group["t"] < end)]
            count = (len(part) if count_by is None
                     else len(part[count_by].drop_duplicates()))
            maps[label, c] = (_density(part, extent, bins, smooth), count)
    return maps


def window_density_figure(points, style_col="style", windows=WINDOWS,
                          heading="", sub="", unit="deaths", bins=60,
                          smooth=1.2, count_by=None,
                          scale_ends=("Fewer deaths", "More deaths")):
    """Laner and Fighter maps by time window, and their difference.

    ``points`` holds ``x``, ``y``, ``t`` (game seconds) and a playstyle
    column. Rows: the density of Laners, of Fighters (one shared log
    scale) and Laners minus Fighters (teal: Laners there relatively more
    often; terracotta: Fighters). Columns: the time ``windows``. Densities
    are normalized within each map, so the rows compare where the groups
    are, not how many of them there are. Each map is labelled with its
    count of rows, or of distinct ``count_by`` values (for example
    players), followed by ``unit``; ``scale_ends`` labels the two ends of
    the density color scale.
    """
    extent = (points["x"].quantile(0.002), points["x"].quantile(0.998),
              points["y"].quantile(0.002), points["y"].quantile(0.998))
    rows = [(style, points[style_col] == style)
            for style in ("Laner", "Fighter")]
    maps = _window_maps(points, rows, windows, extent, bins, smooth,
                        count_by)
    scale = max(np.log1p(m * 3e4).max() for m, _ in maps.values())
    diffs = [maps["Laner", c][0] - maps["Fighter", c][0]
             for c in range(len(windows))]
    limit = np.quantile(np.abs(np.concatenate([d.ravel() for d in diffs])),
                        0.998)
    aspect = (extent[3] - extent[2]) / (extent[1] - extent[0])
    cell = 1.45  # map width in inches
    width = len(windows) * cell * 1.06 + 0.75
    height = 3 * cell * aspect * 1.1 + 1.45
    fig = plt.figure(figsize=(width, height))
    grid = GridSpec(4, len(windows), figure=fig,
                    height_ratios=[1, 1, 1, 0.06], hspace=0.12,
                    wspace=0.06, top=1 - 0.95 / height,
                    bottom=0.42 / height, left=0.7 / width, right=0.99)
    row_names = ["Laners", "Fighters", "Laners − Fighters"]
    for r in range(3):
        for c, (start, end) in enumerate(windows):
            ax = fig.add_subplot(grid[r, c])
            if r < 2:
                density, count = maps[("Laner", "Fighter")[r], c]
                dens_img = ax.imshow(np.log1p(density * 3e4), origin="lower",
                                     extent=extent, cmap=MAP_SEQUENTIAL,
                                     vmin=0, vmax=scale, aspect="equal")
                note(ax, 0.02, 0.03, f"{count:,} {unit}",
                     transform=ax.transAxes, fontsize=7.2, va="bottom")
            else:
                diff_img = ax.imshow(diffs[c], origin="lower", extent=extent,
                                     cmap=MAP_DIVERGING, vmin=-limit,
                                     vmax=limit, aspect="equal")
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(True)
                spine.set_color(GRID)
            if r == 0:
                ax.set_title(f"{start // 60}–{end // 60} min", fontsize=9.5,
                             pad=6, loc="center")
            if c == 0:
                ax.set_ylabel(row_names[r], fontsize=9.5, color=INK,
                              weight="semibold", labelpad=8)
    half = len(windows) // 2
    for image, cell_spec, ends in [
            (dens_img, grid[3, :half], scale_ends),
            (diff_img, grid[3, half:], ("Fighters relatively more",
                                        "Laners relatively more"))]:
        bar = fig.colorbar(image, cax=fig.add_subplot(cell_spec),
                           orientation="horizontal")
        bar.set_ticks([])
        bar.outline.set_visible(False)
        for x, text, align in [(0, ends[0], "left"), (1, ends[1], "right")]:
            note(bar.ax, x, -0.7, text, transform=bar.ax.transAxes, ha=align,
                 va="top", fontsize=8)
    fig.text(0.01, 1 - 0.12 / height, heading, ha="left", va="top",
             fontsize=11, weight="semibold", color=INK)
    if sub:
        fig.text(0.01, 1 - 0.38 / height, sub, ha="left", va="top",
                 fontsize=8.5, color=INK_SOFT)
    return fig
