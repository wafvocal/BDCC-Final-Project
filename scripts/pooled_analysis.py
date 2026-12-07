"""Pooled analysis of shared early-game playstyles across heroes.

Research question: is there a shared set of early-game playstyles across
heroes, and how distinct are they within each hero?

Pre-registered existence criteria (all three must hold, otherwise the
structure is described as a continuum and the PC1 variance share is reported
as the strength of the dominant axis):

1. Real silhouette is above the 95th percentile of every null distribution
   (Gaussian with the same mean and covariance, within-hero column
   permutation, Gaussian copula), computed with the same pipeline and k.
2. Half-sample adjusted Rand index (ARI) of the pooled K-means is at least
   0.6.
3. Cross-method agreement (K-means vs GMM, K-means vs HDBSCAN, ARI) is
   reasonably high; the lower of the two is reported and flagged if < 0.5.

Features are standardized within each hero (sd 0 -> 0) and then pooled.
The chosen k is the best silhouette among the k whose half-sample ARI is at
least 0.6 (all k if none is), as in ``deadlock_playstyle.archetypes``.

Usage: python scripts/pooled_analysis.py [--figures] [--repeats 100]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import norm
from sklearn import config_context
from sklearn.cluster import HDBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.mixture import GaussianMixture

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

STABILITY_MIN = 0.6
AGREEMENT_MIN = 0.5
FIT_ROWS = 40000  # rows used to fit pooled K-means in null repeats
SIL_ROWS = 20000  # rows used for pooled silhouette
HERO_SIL_ROWS = 1500  # rows used for per-hero silhouette
SHARES = ["lane_share", "jungle_share", "breakable_share",
          "player_damage_share", "weapon_spend_share", "spirit_spend_share"]
LOGS = ["souls_per_min", "kill_participation", "early_deaths", "first_buy_s",
        "heal_others_per_min", "self_heal_per_min"]
# match_id is the fallback: ids grow with time, so it orders matches in time
TIME_COLUMNS = ["match_day", "start_time", "match_id"]
T0 = time.time()


def say(message):
    """Print a progress line prefixed with the elapsed minutes."""
    print(f"[{(time.time() - T0) / 60:6.1f} min] {message}", flush=True)


def load_features():
    """Return the list of clustering features from the project config."""
    from deadlock_playstyle import config
    return list(config.FEATURES)


def transform_frame(frame, features, mode):
    """Optionally log / logit transform raw features (sensitivity run)."""
    out = frame.copy()
    if mode == "log":
        for col in LOGS:
            out[col] = np.log1p(out[col].clip(lower=0))
        for col in SHARES:
            p = out[col].clip(0.01, 0.99)
            out[col] = np.log(p / (1 - p))
    return out


def standardize_within_hero(frame, features):
    """Z-score each feature within hero; zero-variance features become 0."""
    grouped = frame.groupby("hero_id")[features]
    mean = grouped.transform("mean")
    std = grouped.transform("std").replace(0, np.nan)
    return ((frame[features] - mean) / std).fillna(0.0)


def kmeans(k, seed, n_init=3):
    """Return a K-means estimator with the project's settings."""
    return KMeans(n_clusters=k, n_init=n_init, random_state=seed)


def silhouette(X, labels, rows, seed):
    """Silhouette on a subsample; NaN if fewer than two clusters."""
    if len(np.unique(labels)) < 2:
        return np.nan
    size = rows if len(X) > rows else None
    try:
        with config_context(working_memory=64):  # many parallel workers
            return float(silhouette_score(X, labels, sample_size=size,
                                          random_state=seed))
    except ValueError:  # the subsample held a single cluster
        return np.nan


def stat(X, k, seed, max_fit, sil_rows):
    """Silhouette of K-means(k) fitted on a subsample (the null statistic)."""
    rng = np.random.default_rng(seed)
    if len(X) > max_fit:
        X = X[rng.choice(len(X), max_fit, replace=False)]
    labels = kmeans(k, seed).fit_predict(X)
    return silhouette(X, labels, sil_rows, seed)


def choose_k(X, k_values, seed):
    """Silhouette, half-sample ARI and GMM BIC for each k; pick the best k."""
    rng = np.random.default_rng(seed)
    sub = X[rng.choice(len(X), min(len(X), FIT_ROWS), replace=False)]
    perm = rng.permutation(len(X))
    half_a, half_b = X[perm[:len(X) // 2]], X[perm[len(X) // 2:]]
    rows = []
    for k in k_values:
        t = time.time()
        labels = kmeans(k, seed, 10).fit_predict(sub)
        sil = silhouette(sub, labels, SIL_ROWS, seed)
        pa = kmeans(k, seed + 1).fit(half_a).predict(sub)
        pb = kmeans(k, seed + 2).fit(half_b).predict(sub)
        ari = adjusted_rand_score(pa, pb)
        gmm = GaussianMixture(k, covariance_type="full", random_state=seed)
        bic = gmm.fit(sub).bic(sub)
        rows.append({"k": k, "silhouette": sil, "half_sample_ari": ari,
                     "gmm_bic": bic})
        say(f"k={k}: sil {sil:.4f} ARI {ari:.3f} BIC {bic:.0f} "
            f"({time.time() - t:.0f}s)")
    table = pd.DataFrame(rows)
    table["stable"] = table["half_sample_ari"] >= STABILITY_MIN
    pool = table[table["stable"]] if table["stable"].any() else table
    best = int(pool.loc[pool["silhouette"].idxmax(), "k"])
    table["chosen"] = table["k"] == best
    return table, best


def null_gaussian(X, rng):
    """Sample a Gaussian with the same mean and covariance as X."""
    return rng.multivariate_normal(X.mean(0), np.cov(X.T), size=len(X))


def null_permute(X, rng, groups=None):
    """Shuffle each column independently (within group if given)."""
    out = X.copy()
    blocks = [np.arange(len(X))] if groups is None else groups
    for idx in blocks:
        for j in range(X.shape[1]):
            out[idx, j] = X[rng.permutation(idx), j]
    return out


def null_copula(X, rng):
    """Gaussian copula: correlated normal scores mapped to the marginals."""
    n, d = X.shape
    ranks = X.argsort(0).argsort(0)
    corr = np.corrcoef(norm.ppf((ranks + 0.5) / n).T)
    u = norm.cdf(rng.multivariate_normal(np.zeros(d), corr, size=n))
    srt = np.sort(X, axis=0)
    idx = np.minimum((u * n).astype(int), n - 1)
    return np.take_along_axis(srt, idx, axis=0)


def make_null(name, X, seed, groups=None):
    """Generate one null dataset by method name."""
    rng = np.random.default_rng(seed)
    if name == "gaussian":
        return null_gaussian(X, rng)
    if name == "permutation":
        return null_permute(X, rng, groups)
    return null_copula(X, rng)


def null_distribution(name, X, k, repeats, seed, max_fit, sil_rows,
                      groups=None, n_jobs=12):
    """Silhouettes of K-means(k) on `repeats` null datasets."""
    def one(r):
        """Run the pipeline on one null replicate."""
        Y = make_null(name, X, seed + 1000 + r, groups)
        return stat(Y, k, seed + r, max_fit, sil_rows)
    return np.array(Parallel(n_jobs=n_jobs)(delayed(one)(r)
                                            for r in range(repeats)))


def null_summary(real, nulls):
    """Row of real silhouette vs null percentiles and an empirical p."""
    nulls = nulls[~np.isnan(nulls)]
    if len(nulls) == 0 or np.isnan(real):
        return {"real": real, "null_mean": np.nan, "null_p95": np.nan,
                "null_max": np.nan, "p_value": np.nan,
                "exceeds_p95": False}
    p95 = float(np.percentile(nulls, 95))
    return {"real": real, "null_mean": float(nulls.mean()),
            "null_p95": p95, "null_max": float(nulls.max()),
            "p_value": float((1 + (nulls >= real).sum()) / (1 + len(nulls))),
            "exceeds_p95": bool(real > p95)}


def pooled_nulls(Z, hero_groups, ks, repeats, seed):
    """Real vs null silhouettes for the pooled data at each k."""
    rows, store = [], {}
    for k in ks:
        real = stat(Z, k, seed, FIT_ROWS, SIL_ROWS)
        for name in ["gaussian", "permutation", "copula"]:
            t = time.time()
            groups = hero_groups if name == "permutation" else None
            nulls = null_distribution(name, Z, k, repeats, seed, FIT_ROWS,
                                      SIL_ROWS, groups)
            store[(k, name)] = (real, nulls)
            rows.append({"k": k, "null": name, **null_summary(real, nulls)})
            say(f"pooled null k={k} {name}: real {real:.4f} "
                f"p95 {rows[-1]['null_p95']:.4f} "
                f"({time.time() - t:.0f}s)")
    return pd.DataFrame(rows), store


def hero_null_row(args):
    """Real vs null silhouettes for one hero and one k (worker)."""
    hero, X, k, repeats, seed = args
    real = stat(X, k, seed, len(X), HERO_SIL_ROWS)
    out = []
    for name in ["gaussian", "permutation", "copula"]:
        vals = []
        for r in range(repeats):
            Y = make_null(name, X, seed + 1000 + r)
            vals.append(stat(Y, k, seed + r, len(Y), HERO_SIL_ROWS))
        out.append({"hero_id": hero, "k": k, "null": name,
                    **null_summary(real, np.array(vals))})
    return out


def per_hero_nulls(Z, heroes, hero_k, repeats, seed):
    """Per-hero real vs null silhouettes at k=2 and the hero's own k."""
    jobs = []
    for hero in np.unique(heroes):
        X = Z[heroes == hero]
        for k in sorted({2, max(2, int(hero_k.get(hero, 2)))}):
            jobs.append((int(hero), X, k, repeats, seed))
    rows = Parallel(n_jobs=-1)(delayed(hero_null_row)(j) for j in jobs)
    return pd.DataFrame([r for chunk in rows for r in chunk])


def pca_table(Z, heroes):
    """Variance share of PC1 and PC2 for each hero and pooled."""
    rows = []
    for hero in list(np.unique(heroes)) + ["pooled"]:
        X = Z if hero == "pooled" else Z[heroes == hero]
        ratio = PCA(n_components=2).fit(X).explained_variance_ratio_
        rows.append({"hero_id": hero, "pc1": ratio[0], "pc2": ratio[1]})
    return pd.DataFrame(rows)


def agreement(Z, sub, best_k, seed, frame):
    """Per-hero archetype, GMM and HDBSCAN agreement with pooled K-means."""
    pooled = kmeans(best_k, seed, 10).fit(Z[sub])
    labels = pooled.predict(Z)
    ari_hero = frame.assign(pooled=labels).groupby("hero_id").apply(
        lambda g: adjusted_rand_score(g["archetype"], g["pooled"]),
        include_groups=False)
    gmm = GaussianMixture(best_k, covariance_type="full", random_state=seed)
    gmm_labels = gmm.fit(Z[sub]).predict(Z)
    hdb_n = min(len(Z), SIL_ROWS)
    pick = np.random.default_rng(seed).choice(len(Z), hdb_n, replace=False)
    hdb = HDBSCAN(min_cluster_size=max(20, int(0.01 * hdb_n)),
                  copy=True).fit(Z[pick])
    keep = hdb.labels_ >= 0
    n_hdb = len(set(hdb.labels_[keep]))
    ari_hdb = (adjusted_rand_score(labels[pick][keep], hdb.labels_[keep])
               if n_hdb > 1 else 0.0)
    out = {"ari_pooled_vs_hero_archetype_median": float(ari_hero.median()),
           "ari_pooled_vs_hero_archetype_mean": float(ari_hero.mean()),
           "ari_kmeans_vs_gmm": float(adjusted_rand_score(labels,
                                                          gmm_labels)),
           "ari_kmeans_vs_hdbscan": float(ari_hdb),
           "hdbscan_clusters": int(n_hdb),
           "hdbscan_noise_fraction": float(1 - keep.mean())}
    return labels, out


def time_stability(Z, frame, best_k, seed):
    """ARI between first-half fit and second-half fit by day, if possible."""
    col = next((c for c in TIME_COLUMNS if c in frame.columns), None)
    if col is None:
        return {"note": "no match_day/start_time column; skipped"}
    stamp = pd.to_numeric(frame[col], errors="coerce")  # match_id is text
    cut = stamp.median()
    early, late = (stamp <= cut).values, (stamp > cut).values
    a = kmeans(best_k, seed, 10).fit(Z[early])
    b = kmeans(best_k, seed, 10).fit(Z[late])
    ari = adjusted_rand_score(a.predict(Z[late]), b.predict(Z[late]))
    return {"column": col, "ari_first_vs_second_half": float(ari)}


def profiles(Z, labels, frame, features):
    """Mean z per feature, size and win rate for each pooled cluster."""
    table = pd.DataFrame(Z, columns=features)
    table["cluster"] = labels
    out = table.groupby("cluster").mean()
    out.insert(0, "size", table.groupby("cluster").size())
    out.insert(1, "share", out["size"] / len(table))
    if "won" in frame.columns:
        out.insert(2, "win_rate",
                   frame["won"].astype(float).groupby(labels).mean())
    return out.reset_index()


def plot_nulls(store, ks, path):
    """Histogram of null silhouettes with the real value marked."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = ["gaussian", "permutation", "copula"]
    fig, axes = plt.subplots(len(ks), 3, figsize=(11, 3 * len(ks)),
                             squeeze=False)
    for i, k in enumerate(ks):
        for j, name in enumerate(names):
            real, nulls = store[(k, name)]
            ax = axes[i][j]
            ax.hist(nulls, bins=20, color="#9aa5b1")
            ax.axvline(np.percentile(nulls, 95), color="#555", ls="--",
                       label="null 95th pct")
            ax.axvline(real, color="#c0392b", lw=2, label="real")
            ax.set_title(f"k={k}, {name} null", fontsize=10)
            ax.set_xlabel("silhouette")
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
    axes[0][0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_pca(pca, path):
    """Bar chart of PC1 and PC2 variance share by hero."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    heroes = pca[pca["hero_id"] != "pooled"].sort_values("pc1")
    pooled = pca[pca["hero_id"] == "pooled"].iloc[0]
    x = np.arange(len(heroes))
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.bar(x, heroes["pc1"], color="#2c7fb8", label="PC1")
    ax.bar(x, heroes["pc2"], bottom=heroes["pc1"], color="#a6cee3",
           label="PC2")
    ax.axhline(pooled["pc1"], color="#c0392b", ls="--",
               label=f"pooled PC1 ({pooled['pc1']:.2f})")
    ax.set_xticks(x)
    ax.set_xticklabels(heroes["hero_id"].astype(str), rotation=90,
                       fontsize=7)
    ax.set_xlabel("hero_id")
    ax.set_ylabel("share of variance")
    ax.legend(frameon=False)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def parse_args():
    """Parse command-line arguments."""
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--input", default="data/results/full/cluster_sample")
    p.add_argument("--output", default="data/results/full/pooled_analysis")
    p.add_argument("--repeats", type=int, default=100)
    p.add_argument("--hero-repeats", type=int, default=30)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--k-max", type=int, default=8)
    p.add_argument("--transform", choices=["none", "log"], default="none")
    p.add_argument("--figures", action="store_true")
    p.add_argument("--fig-dir", default=None,
                   help="figure directory (default: <repo>/figures)")
    return p.parse_args()


def main():
    """Run the full pooled analysis and write tables, JSON and figures."""
    args = parse_args()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    features = load_features()
    frame = pd.read_parquet(args.input).dropna(subset=features)
    frame = frame.reset_index(drop=True)
    say(f"loaded {len(frame):,} rows, {frame['hero_id'].nunique()} heroes")
    Z = standardize_within_hero(transform_frame(frame, features,
                                                args.transform),
                                features).to_numpy()
    heroes = frame["hero_id"].to_numpy()
    hero_groups = [np.flatnonzero(heroes == h) for h in np.unique(heroes)]
    hero_k = frame.groupby("hero_id")["archetype"].nunique().to_dict()

    k_table, best_k = choose_k(Z, range(2, args.k_max + 1), args.seed)
    k_table.to_csv(out / "pooled_k_selection.csv", index=False)
    say(f"chosen pooled k = {best_k}")

    ks = sorted({2, best_k})
    null_table, store = pooled_nulls(Z, hero_groups, ks, args.repeats,
                                     args.seed)
    null_table.to_csv(out / "pooled_null_comparison.csv", index=False)

    hero_nulls = per_hero_nulls(Z, heroes, hero_k, args.hero_repeats,
                                args.seed)
    hero_nulls.to_csv(out / "per_hero_null_comparison.csv", index=False)
    say("per-hero nulls done")

    pca = pca_table(Z, heroes)
    pca.to_csv(out / "pca_variance.csv", index=False)

    sub = np.random.default_rng(args.seed).choice(
        len(Z), min(len(Z), FIT_ROWS), replace=False)
    labels, agree = agreement(Z, sub, best_k, args.seed, frame)
    stability = time_stability(Z, frame, best_k, args.seed)
    profiles(Z, labels, frame, features).to_csv(
        out / "pooled_profiles.csv", index=False)

    chosen = k_table[k_table["k"] == best_k].iloc[0]
    main_null = null_table[null_table["k"] == best_k]
    crit_sil = bool(main_null["exceeds_p95"].all())
    crit_ari = bool(chosen["half_sample_ari"] >= STABILITY_MIN)
    agree_min = min(agree["ari_kmeans_vs_gmm"],
                    agree["ari_kmeans_vs_hdbscan"])
    crit_agree = bool(agree_min >= AGREEMENT_MIN)
    exists = crit_sil and crit_ari and crit_agree
    pooled_pc1 = float(pca.loc[pca["hero_id"] == "pooled", "pc1"].iloc[0])
    own = hero_nulls[hero_nulls["null"] == "copula"]
    summary = {
        "transform": args.transform, "rows": len(frame),
        "heroes": int(frame["hero_id"].nunique()), "chosen_k": best_k,
        "criteria": {
            "silhouette_above_null_p95_all_nulls": crit_sil,
            "half_sample_ari_ge_0.6": crit_ari,
            "cross_method_agreement_ge_0.5": crit_agree},
        "shared_playstyles_exist": exists,
        "verdict": ("discrete shared playstyles" if exists else
                    "continuum (dominant axis PC1 share "
                    f"{pooled_pc1:.3f})"),
        "half_sample_ari": float(chosen["half_sample_ari"]),
        "real_silhouette": float(chosen["silhouette"]),
        "pooled_pc1": pooled_pc1,
        "pooled_pc2": float(pca.loc[pca["hero_id"] == "pooled",
                                    "pc2"].iloc[0]),
        "median_hero_pc1": float(pca[pca["hero_id"] != "pooled"]
                                 ["pc1"].median()),
        "agreement": agree, "agreement_min": agree_min,
        "time_stability": stability,
        "per_hero_fraction_above_copula_p95_by_k": {
            str(k): float(g["exceeds_p95"].mean())
            for k, g in own.groupby("k")},
        "per_hero_fraction_above_all_nulls_p95_own_k": float(
            hero_nulls.assign(own=lambda d: d["k"] == d["hero_id"].map(
                hero_k).clip(lower=2)).query("own")
            .groupby("hero_id")["exceeds_p95"].all().mean()),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    if args.figures:
        fig_dir = Path(args.fig_dir) if args.fig_dir else ROOT / "figures"
        fig_dir.mkdir(parents=True, exist_ok=True)
        plot_nulls(store, ks, fig_dir / "fig09_pooled_null.png")
        plot_pca(pca, fig_dir / "fig10_pooled_pca.png")
    say("done")
    print(json.dumps(summary, indent=2))
    print(null_table.to_string())


if __name__ == "__main__":
    main()
