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
        f"{len(pairs)} heroes have exactly one Laner and one Fighter "
        f"archetype. Laner share of players: "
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
