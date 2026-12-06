"""Match-clustered standard errors for archetype win-rate gaps (pandas).

Teammates share the match result, so player-row intervals are too narrow.
Here the gap (archetype win rate minus hero win rate, within a hero) gets a
linearised variance that sums influence terms per match.
"""
import math

import numpy as np

Z_95 = 1.959964  # two-sided 95% normal quantile
GAP_COLUMNS = ["games", "wins", "win_rate", "hero_win_rate", "gap",
               "gap_se", "gap_low", "gap_high", "z"]


def gap_with_cluster_se_pandas(df, archetype_col="archetype", by=None):
    """Gap of each archetype to its hero with a match-clustered SE.

    ``df`` has one row per player: ``hero_id``, ``match_id``, ``won`` and
    ``archetype_col`` (rows with a null archetype are ignored). Per hero h,
    archetype a and match m the influence terms are
    ``a_m = (w_am - p_a g_am) / G_a`` and ``h_m = (w_hm - p_h g_hm) / G_h``
    and ``Var = (S_a - 2 S_ah + S_h) * M / (M - 1)`` with M the matches of
    the hero. ``by`` (a column name, e.g. a ranked flag) repeats everything
    within each of its values. Returns one row per (hero, [by], archetype).
    """
    by = [by] if by else []
    hk = ["hero_id"] + by
    keys = hk + [archetype_col]
    rows = df.loc[df[archetype_col].notna(),
                  hk + ["match_id", archetype_col, "won"]].copy()
    rows["won"] = rows["won"].astype(float)
    rows["g"] = 1.0
    am = rows.groupby(keys + ["match_id"], as_index=False).agg(
        g=("g", "sum"), w=("won", "sum"))
    hm = am.groupby(hk + ["match_id"], as_index=False).agg(
        gh=("g", "sum"), wh=("w", "sum"))
    a_tot = am.groupby(keys, as_index=False).agg(
        G_a=("g", "sum"), W_a=("w", "sum"))
    h_tot = hm.groupby(hk, as_index=False).agg(
        G_h=("gh", "sum"), W_h=("wh", "sum"), M=("gh", "size"))
    h_tot["p_h"] = h_tot["W_h"] / h_tot["G_h"]
    a_tot["p_a"] = a_tot["W_a"] / a_tot["G_a"]

    hm = hm.merge(h_tot, on=hk)
    hm["h_m"] = (hm["wh"] - hm["p_h"] * hm["gh"]) / hm["G_h"]
    s_h = (hm.assign(sq=hm["h_m"] ** 2).groupby(hk, as_index=False)
           ["sq"].sum().rename(columns={"sq": "S_h"}))

    am = (am.merge(a_tot, on=keys)
          .merge(hm[hk + ["match_id", "h_m"]], on=hk + ["match_id"]))
    am["a_m"] = (am["w"] - am["p_a"] * am["g"]) / am["G_a"]
    am["aa"] = am["a_m"] ** 2
    am["ah"] = am["a_m"] * am["h_m"]
    sums = am.groupby(keys, as_index=False).agg(
        S_a=("aa", "sum"), S_ah=("ah", "sum"))

    out = (a_tot.merge(sums, on=keys)
           .merge(h_tot[hk + ["p_h", "M"]], on=hk)
           .merge(s_h, on=hk))
    var = ((out["S_a"] - 2 * out["S_ah"] + out["S_h"])
           * out["M"] / (out["M"] - 1))
    out["gap"] = out["p_a"] - out["p_h"]
    out["gap_se"] = np.sqrt(var.clip(lower=0))
    out["gap_low"] = out["gap"] - Z_95 * out["gap_se"]
    out["gap_high"] = out["gap"] + Z_95 * out["gap_se"]
    out["z"] = out["gap"] / out["gap_se"].replace(0, np.nan)
    out = out.rename(columns={"G_a": "games", "W_a": "wins",
                              "p_a": "win_rate", "p_h": "hero_win_rate"})
    out["games"] = out["games"].astype(int)
    out["wins"] = out["wins"].astype(int)
    return (out[keys + GAP_COLUMNS].sort_values(keys)
            .reset_index(drop=True))


def add_fdr(table, alpha=0.05):
    """Add two-sided ``p_value``, BH ``q_value`` and ``significant``.

    ``table`` needs a ``z`` column (gap / clustered SE). The
    Benjamini-Hochberg correction runs over all rows of the table.
    """
    out = table.copy()
    z = out["z"].to_numpy(dtype=float)
    out["p_value"] = [math.erfc(abs(v) / math.sqrt(2)) if v == v else np.nan
                      for v in z]
    p = out["p_value"].to_numpy()
    valid = ~np.isnan(p)
    q = np.full(len(p), np.nan)
    pv = p[valid]
    order = np.argsort(pv)
    scaled = pv[order] * len(pv) / np.arange(1, len(pv) + 1)
    # Enforce monotonicity from the largest p-value downwards.
    adjusted = np.minimum.accumulate(scaled[::-1])[::-1]
    result = np.empty(len(pv))
    result[order] = np.minimum(adjusted, 1.0)
    q[valid] = result
    out["q_value"] = q
    out["significant"] = out["q_value"] < alpha
    return out
