"""Check the match-clustered gap SE against a bootstrap over matches.

Simulates players whose results are correlated within a match (both teams
present, Team0 wins iff Team1 loses), computes the analytic clustered SE
from ``deadlock_playstyle.cluster_se`` and compares it with a bootstrap over
matches and with the naive binomial SE that treats players as independent.
Needs only numpy and pandas:
    python scripts/check_cluster_se.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from deadlock_playstyle.cluster_se import (  # noqa: E402
    gap_with_cluster_se_pandas)

N_MATCHES = 3000
N_BOOT = 500
HEROES = (1, 2, 3)  # analysed heroes; hero 0 is filler
EFFECT = {1: 0.15, 2: 0.0, 3: -0.15}  # archetype effect on team logit
SEED = 7


def simulate(rng):
    """Synthetic table: 2 teams of 6, the result is shared by a team.

    Each hero (and the filler) appears at most twice per match. A team
    wins with a logistic probability driven by its archetype mix, and the
    other team loses, so teammates' outcomes are perfectly correlated.
    """
    pool = np.array([h for h in HEROES for _ in range(2)] + [0] * 10)
    heroes = np.stack([rng.permutation(pool)[:12]
                       for _ in range(N_MATCHES)])
    arch = rng.integers(1, 4, size=(N_MATCHES, 12))
    eff = np.vectorize(EFFECT.get)(arch)
    logit = eff[:, :6].sum(axis=1) - eff[:, 6:].sum(axis=1)
    team0_wins = rng.random(N_MATCHES) < 1 / (1 + np.exp(-logit))
    won = np.zeros((N_MATCHES, 12), dtype=bool)
    won[:, :6] = team0_wins[:, None]
    won[:, 6:] = ~team0_wins[:, None]
    ranked = rng.random(N_MATCHES) < 0.5  # match-level queue flag
    df = pd.DataFrame({
        "match_id": np.repeat(np.arange(N_MATCHES), 12),
        "hero_id": heroes.ravel(), "archetype": arch.ravel(),
        "won": won.ravel(), "ranked": np.repeat(ranked, 12)})
    return df[df["hero_id"] > 0].reset_index(drop=True)


def bootstrap_se(df, by, rng):
    """Bootstrap SE of every gap, resampling whole matches."""
    keys = ["hero_id"] + ([by] if by else []) + ["archetype"]
    starts = df.groupby("match_id").indices
    ids = np.arange(N_MATCHES)
    index = [starts.get(m, np.array([], dtype=int)) for m in ids]
    gaps = []
    for _ in range(N_BOOT):
        pick = rng.choice(ids, size=N_MATCHES, replace=True)
        rows = np.concatenate([index[m] for m in pick])
        lens = [len(index[m]) for m in pick]
        part = df.iloc[rows].copy()
        part["match_id"] = np.repeat(np.arange(N_MATCHES), lens)
        table = gap_with_cluster_se_pandas(part, "archetype", by)
        gaps.append(table.set_index(keys)["gap"])
    return pd.concat(gaps, axis=1).std(axis=1, ddof=1)


def check(df, by, rng):
    """Print the comparison table and return True if all ratios pass."""
    keys = ["hero_id"] + ([by] if by else []) + ["archetype"]
    table = gap_with_cluster_se_pandas(df, "archetype", by)
    table = table.set_index(keys)
    table["boot_se"] = bootstrap_se(df, by, rng)
    # Naive SE: binomial SE of the archetype rate, players independent.
    table["naive_se"] = np.sqrt(table["win_rate"] * (1 - table["win_rate"])
                                / table["games"])
    table["ratio"] = table["gap_se"] / table["boot_se"]
    print("\nby =", by)
    print(table[["games", "gap", "gap_se", "boot_se", "ratio",
                 "naive_se"]].round(4).to_string())
    return bool(table["ratio"].between(0.85, 1.15).all())


def main():
    """Run the comparison with and without ``by``; exit 1 on failure."""
    rng = np.random.default_rng(SEED)
    df = simulate(rng)
    ok = [check(df, None, rng), check(df, "ranked", rng)]
    if not all(ok):
        print("FAIL: SE ratio outside 0.85-1.15")
        sys.exit(1)
    print("OK: analytic/bootstrap ratio within 0.85-1.15 for all rows")


if __name__ == "__main__":
    main()
