"""Check economy-based archetypes against where players really moved.

Reads replay positions (match_id, hero_id, team, start_lane, game_time_s,
x, y, alive), learns one corridor per game-assigned start_lane from the
early game, and scores every player over the first minutes (dead time is
dropped):

    lane_frac   share of samples within d of their lane corridor
    path_len    distance travelled (map units)
    center_frac share of samples near the map centre
    opp_frac    share of samples on the opponents' half (needs team)

Archetypes are then compared with bootstrap-over-matches 95% CIs, for the
per-hero archetype and (optionally) the pooled shared archetype. Players
are joined to the assignments on (match_id, hero_id); a hero is unique
within a match.

The script is map-agnostic: no coordinates are hard-coded. Without
start_lane the corridors come from clustering early paths into 3 lanes.

Usage:
    python scripts/verify_location.py --positions positions.parquet \
        --assignments assign.parquet [--pooled pooled.parquet] \
        [--players players.parquet] --out-csv loc.csv --figure loc.png
    python scripts/verify_location.py --make-synthetic DIR   # self-test data
"""
import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import cdist, squareform

KEY = ["match_id", "hero_id"]
METRICS = ["lane_frac", "path_len", "center_frac", "opp_frac"]
N_BINS = 20  # points per lane polyline
MAX_ANCHORS = 200  # players used to learn corridors when clustering
BASE_SECONDS = 30  # early samples used to locate each team's base


def load_table(path):
    """Read a Parquet or CSV file into a DataFrame."""
    path = Path(path)
    table = (pd.read_csv(path) if path.suffix.lower() == ".csv"
             else pd.read_parquet(path))
    for col in KEY:  # ids may be read as strings
        if col in table.columns:
            table[col] = table[col].astype("int64")
    return table


def polyline_from_points(points, bins=N_BINS):
    """Binned polyline along the main axis of a lane's points.

    Points are projected on their first principal axis, cut into equal
    count bins and replaced by the median of each bin. Works for lanes
    that are monotone along that axis (not U-shaped ones).
    """
    centre = points.mean(axis=0)
    _, _, vt = np.linalg.svd(points - centre, full_matrices=False)
    along = (points - centre) @ vt[0]
    edges = np.quantile(along, np.linspace(0, 1, bins + 1))
    which = np.clip(np.searchsorted(edges, along, side="right") - 1,
                    0, bins - 1)
    poly = [np.median(points[which == b], axis=0)
            for b in range(bins) if np.any(which == b)]
    return np.array(poly)


def dist_to_polyline(points, poly):
    """Distance from each point to the nearest segment of a polyline."""
    a, b = poly[:-1], poly[1:]
    ab = b - a
    denom = np.maximum((ab ** 2).sum(axis=1), 1e-12)
    ap = points[:, None, :] - a[None, :, :]
    t = np.clip((ap * ab[None]).sum(axis=2) / denom, 0, 1)
    nearest = a[None] + t[..., None] * ab[None]
    return np.sqrt(((points[:, None, :] - nearest) ** 2).sum(axis=2)).min(1)


def chamfer(p, q):
    """Symmetric mean nearest-point distance between two paths."""
    d = cdist(p, q)
    return 0.5 * (d.min(axis=1).mean() + d.min(axis=0).mean())


def cluster_corridors(paths, n_lanes, rng):
    """Cluster anchor paths into n_lanes groups; return a label per path.

    Average-linkage on the Chamfer distance, so two laners of opposite
    teams in the same lane still end up together.
    """
    if len(paths) > MAX_ANCHORS:
        keep = rng.choice(len(paths), MAX_ANCHORS, replace=False)
    else:
        keep = np.arange(len(paths))
    small = [paths[i][::5] for i in keep]
    dist = np.zeros((len(small), len(small)))
    for i in range(len(small)):
        for j in range(i + 1, len(small)):
            dist[i, j] = dist[j, i] = chamfer(small[i], small[j])
    labels = fcluster(linkage(squareform(dist), "average"), n_lanes,
                      "maxclust")
    return keep, labels


def line_likeness(xy):
    """Second/first eigenvalue ratio of a path (small = line-like)."""
    eig = np.linalg.eigvalsh(np.cov(xy.T))
    return eig[0] / max(eig[1], 1e-12)


def pick_anchors(paths, info, args):
    """Choose the players whose early paths define the lane corridors.

    start_lane (game-assigned, from the replay) is not derived from
    economy data, so every player with one is an anchor; if a lane_share
    column is also given it filters out players who left their lane.
    """
    keys = list(paths)
    if "lane_share" in info.columns:
        share = info["lane_share"].reindex(keys)
        anchors = [k for k, s in zip(keys, share) if s >= args.min_lane_share]
        if len(anchors) < 30:  # too few: take the top quarter instead
            cut = share.quantile(0.75)
            anchors = [k for k, s in zip(keys, share) if s >= cut]
        return anchors
    if "start_lane" in info.columns:
        return [k for k in keys if pd.notna(info.at[k, "start_lane"])]
    print("WARNING: no start_lane or lane_share; anchors = most line-like "
          "paths (weaker, UNVERIFIED)")
    score = {k: line_likeness(xy_of(paths[k])) for k in keys}
    cut = np.quantile(list(score.values()), 0.25)
    return [k for k in keys if score[k] <= cut]


def xy_of(path):
    """Return the x, y columns of a (t, x, y) path array."""
    return path[:, 1:]


def learn_corridors(paths, info, args, rng):
    """Learn lane polylines and the distance threshold d.

    paths: {(match_id, hero_id): (n, 3) array of t, x, y, alive only}.
    info: per-player table indexed by (match_id, hero_id).
    Returns (polylines {lane: poly}, d).
    """
    anchors = pick_anchors(paths, info, args)
    lo, hi = args.corridor_window
    # Early game: everyone is in lane, so later roaming does not blur it
    early = {k: xy_of(paths[k][(paths[k][:, 0] >= lo)
                               & (paths[k][:, 0] <= hi)])
             for k in anchors}
    early = {k: v for k, v in early.items() if len(v) >= 10}
    anchors = list(early)
    groups = {}
    if "start_lane" in info.columns:
        for k in anchors:
            groups.setdefault(info.at[k, "start_lane"], []).append(k)
    else:
        keep, labels = cluster_corridors([early[k] for k in anchors],
                                         args.n_lanes, rng)
        for i, lab in zip(keep, labels):
            groups.setdefault(f"lane_{lab}", []).append(anchors[i])
    polys = {lane: polyline_from_points(
        np.vstack([early[k] for k in ks])) for lane, ks in groups.items()}
    if args.d is not None:
        return polys, args.d
    dists = np.concatenate([dist_to_polyline(early[k], polys[lane])
                            for lane, ks in groups.items() for k in ks])
    return polys, float(np.quantile(dists, args.d_quantile))


def player_lane(key, xy, polys, info):
    """Lane for a player: start_lane if known, else the nearest corridor."""
    if "start_lane" in info.columns:
        lane = info.at[key, "start_lane"]
        if lane in polys:
            return lane
    # Fallback is biased towards high lane_frac for everyone (documented)
    return min(polys, key=lambda n: dist_to_polyline(xy, polys[n]).mean())


def team_geometry(pos):
    """Team base centres from early samples; None if team is unknown."""
    if "team" not in pos.columns:
        return None
    early = pos[pos["game_time_s"] <= BASE_SECONDS].dropna(subset=["team"])
    teams = sorted(early["team"].unique())
    if len(teams) != 2:
        return None
    cen = {t: early.loc[early["team"] == t, ["x", "y"]].median().to_numpy()
           for t in teams}
    return teams, cen


def score_player(path, lane_poly, d, centre, radius, team_idx, geo, max_step):
    """Return the four location metrics for one player's path."""
    xy = xy_of(path)
    # Only count steps between consecutive seconds (skips dead gaps)
    step_ok = np.diff(path[:, 0]) <= 1.5
    steps = np.linalg.norm(np.diff(xy, axis=0), axis=1)[step_ok]
    if max_step is not None:
        steps = steps[steps <= max_step]  # drop teleports and respawns
    out = {
        "lane_frac": float((dist_to_polyline(xy, lane_poly) <= d).mean()),
        "path_len": float(steps.sum()),
        "center_frac": float((np.linalg.norm(xy - centre, axis=1)
                              <= radius).mean()),
        "opp_frac": np.nan,
    }
    if geo is not None and team_idx is not None:
        c0, c1 = geo
        side = (xy - (c0 + c1) / 2) @ (c1 - c0)  # >0: towards team 1 base
        out["opp_frac"] = float((side > 0).mean() if team_idx == 0
                                else (side < 0).mean())
    return out


def build_scores(positions, assign, pooled, players, args, rng):
    """One row per player: labels plus the location metrics."""
    window = args.window_min * 60
    pos = positions.sort_values(KEY + ["game_time_s"])
    if "alive" in pos.columns:  # dead time must not count as in lane
        pos = pos[pos["alive"].astype(bool)]
    inside = pos[pos["game_time_s"] < window]
    paths = {k: g[["game_time_s", "x", "y"]].to_numpy(float)
             for k, g in inside.groupby(KEY) if len(g) >= 30}
    cols = [c for c in ("team", "start_lane") if c in pos.columns]
    info = pos.groupby(KEY)[cols].first() if cols else pd.DataFrame(
        index=pd.MultiIndex.from_tuples(list(paths), names=KEY))
    if players is not None:
        info = info.join(players.set_index(KEY), rsuffix="_pl")
    polys, d = learn_corridors(paths, info, args, rng)
    print(f"{len(paths)} players, lanes={sorted(map(str, polys))}, "
          f"d={d:.1f}")
    allxy = pos[["x", "y"]].to_numpy(float)
    lo, hi = np.percentile(allxy, 1, axis=0), np.percentile(allxy, 99, axis=0)
    centre = (lo + hi) / 2
    radius = args.center_radius * float((hi - lo).max())
    tg = team_geometry(pos)
    geo = (tg[1][tg[0][0]], tg[1][tg[0][1]]) if tg else None
    rows = []
    for key, path in paths.items():
        team = info.at[key, "team"] if "team" in info.columns else None
        idx = tg[0].index(team) if tg and team in tg[0] else None
        lane = player_lane(key, xy_of(path), polys, info)
        row = dict(zip(KEY, key), lane=lane)
        row.update(score_player(path, polys[lane], d, centre, radius, idx,
                                geo, args.max_step))
        rows.append(row)
    scores = pd.DataFrame(rows).merge(assign, on=KEY, how="inner")
    if pooled is not None:
        scores = scores.merge(pooled[KEY + ["shared_archetype"]], on=KEY,
                              how="left")
    return scores, d


def bootstrap(df, group_col, n_boot, rng):
    """Archetype means and pairwise gaps with match-level resampling.

    The same resampled matches are used for every archetype, so the CI of
    a difference is valid. Returns a list of result dicts.
    """
    matches = df["match_id"].unique()
    pos = {m: i for i, m in enumerate(matches)}
    arch = sorted(df[group_col].dropna().unique())
    idx = rng.integers(0, len(matches), (n_boot, len(matches)))
    draws, point, rows = {}, {}, []
    for a in arch:
        sub = df[df[group_col] == a]
        smi = sub["match_id"].map(pos).to_numpy()
        for m in METRICS:
            v = sub[m].to_numpy(float)
            ok = ~np.isnan(v)
            s = np.bincount(smi[ok], v[ok], len(matches))
            n = np.bincount(smi[ok], minlength=len(matches)).astype(float)
            with np.errstate(invalid="ignore", divide="ignore"):
                draws[a, m] = s[idx].sum(1) / n[idx].sum(1)
                point[a, m] = s.sum() / n.sum()
        rows.append({"archetype": a, "n_players": len(sub),
                     "n_matches": sub["match_id"].nunique()})
    warnings.filterwarnings("ignore", "All-NaN slice")  # no team column
    out = []
    for r in rows:
        for m in METRICS:
            lo, hi = np.nanpercentile(draws[r["archetype"], m], [2.5, 97.5])
            out.append({**r, "metric": m, "mean": point[r["archetype"], m],
                        "ci_lo": lo, "ci_hi": hi})
    for i, a in enumerate(arch):
        for b in arch[i + 1:]:
            for m in METRICS:
                diff = draws[a, m] - draws[b, m]
                lo, hi = np.nanpercentile(diff, [2.5, 97.5])
                out.append({"archetype": f"{a} - {b}", "n_players": np.nan,
                            "n_matches": np.nan, "metric": m,
                            "mean": point[a, m] - point[b, m],
                            "ci_lo": lo, "ci_hi": hi})
    return out


def compare(scores, args, rng):
    """Bootstrap every scheme (and each hero for the per-hero scheme)."""
    results = []
    schemes = [("archetype", "archetype")]
    if "shared_archetype" in scores.columns:
        schemes.append(("shared_archetype", "shared_archetype"))
    for scheme, col in schemes:
        data = scores.dropna(subset=[col])
        for r in bootstrap(data, col, args.bootstrap, rng):
            results.append({"scheme": scheme, "hero_id": "all", **r})
        if scheme != "archetype":
            continue
        for hero, sub in data.groupby("hero_id"):
            counts = sub[col].value_counts()
            sub = sub[sub[col].isin(counts[counts >= args.min_n].index)]
            if sub[col].nunique() < 2:
                continue
            for r in bootstrap(sub, col, args.bootstrap, rng):
                results.append({"scheme": scheme, "hero_id": hero, **r})
    return pd.DataFrame(results)


def plot_results(table, path):
    """Bar chart with CIs of each metric per archetype, pooled over heroes."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # difference rows are labelled "a - b"; non-string labels never match
    is_diff = table["archetype"].astype(str).str.contains(" - ", regex=False)
    top = table[(table["hero_id"] == "all") & ~is_diff]
    schemes = list(top["scheme"].unique())
    fig, axes = plt.subplots(len(schemes), len(METRICS), squeeze=False,
                             figsize=(3.2 * len(METRICS), 3 * len(schemes)))
    for r, scheme in enumerate(schemes):
        for c, metric in enumerate(METRICS):
            sub = top[(top["scheme"] == scheme) & (top["metric"] == metric)]
            err = [sub["mean"] - sub["ci_lo"], sub["ci_hi"] - sub["mean"]]
            ax = axes[r, c]
            ax.bar(sub["archetype"], sub["mean"], yerr=err, capsize=3)
            ax.set_title(f"{metric} ({scheme})", fontsize=8)
            ax.tick_params(axis="x", labelrotation=45, labelsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def make_synthetic(out_dir, seed=0, n_matches=60, minutes=10):
    """Write synthetic data in the replay schema.

    Laners hug their lane all game; fighters start in lane (as everyone
    does) but roam freely after 2 minutes and die now and then. Team 0
    starts at (-3000, -3000), team 1 at (3000, 3000); the lanes run base
    to base via (-3000, 3000), the centre and (3000, -3000). start_lane
    uses the replay's values 1, 4 and 6.
    """
    rng = np.random.default_rng(seed)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    bases = np.array([[-3000., -3000.], [3000., 3000.]])
    via = np.array([[-3000., 3000.], [0., 0.], [3000., -3000.]])
    lane_ids = [1, 4, 6]

    def lane_point(lane, s):
        """Point at fraction s (0..1) along a lane."""
        v = via[lane]
        return (bases[0] + (v - bases[0]) * 2 * s if s < 0.5
                else v + (bases[1] - v) * (2 * s - 1))

    secs = np.arange(minutes * 60)
    pos, assign, pooled, players = [], [], [], []
    for match in range(1, n_matches + 1):
        heroes = rng.permutation(np.arange(1, 13))  # unique per match
        for slot in range(12):
            team, local = divmod(slot, 6)
            laner, lane = local < 3, local % 3
            if not laner:
                lane = int(rng.integers(0, 3))
            s0 = 0.3 if team == 0 else 0.7
            s = s0 + 0.12 * np.sin(secs / 40 + rng.uniform(0, 6))
            # Walk from the own base to the lane in 30 s
            walk = ((secs / 30) * s0 if team == 0
                    else 1 - (secs / 30) * (1 - s0))
            s = np.where(secs < 30, walk, s)
            xy = np.array([lane_point(lane, v) for v in s])
            xy = xy + rng.normal(0, 120, xy.shape)
            alive = np.ones(len(secs), bool)
            if not laner:
                for i in range(120, len(secs)):  # roam after the laning
                    pull = -xy[i - 1] * 0.01
                    xy[i] = np.clip(xy[i - 1] + pull
                                    + rng.normal(0, 140, 2), -3500, 3500)
                for t0 in rng.integers(150, len(secs) - 20, 3):
                    alive[t0:t0 + 20] = False  # dead: position frozen
                    xy[t0:t0 + 20] = xy[t0]
            hero = int(heroes[slot])
            pos.append(pd.DataFrame({
                "match_id": match, "hero_id": hero, "team": team,
                "start_lane": lane_ids[lane],
                "game_time_s": secs.astype(float),
                "x": xy[:, 0], "y": xy[:, 1], "alive": alive}))
            assign.append({"match_id": match, "hero_id": hero,
                           "archetype": "Laner" if laner else "Fighter"})
            pooled.append({"match_id": match, "hero_id": hero,
                           "shared_archetype": "A" if laner else "B"})
            players.append({"match_id": match, "hero_id": hero,
                            "lane_share": float(np.clip(rng.normal(
                                0.85 if laner else 0.2, 0.06), 0, 1))})
    pd.concat(pos).to_parquet(out_dir / "positions.parquet")
    pd.DataFrame(assign).to_parquet(out_dir / "assignments.parquet")
    pd.DataFrame(pooled).to_parquet(out_dir / "pooled.parquet")
    pd.DataFrame(players).to_parquet(out_dir / "players.parquet")
    print(f"wrote synthetic data to {out_dir}")


def parse_args(argv):
    """Parse the command line."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--positions", help="match_id, hero_id, team, start_lane, "
                   "game_time_s, x, y, alive (Parquet/CSV)")
    p.add_argument("--assignments", help="match_id, hero_id, archetype")
    p.add_argument("--pooled", help="match_id, hero_id, "
                   "shared_archetype (optional)")
    p.add_argument("--players", help="match_id, hero_id, lane_share "
                   "(optional extra anchor filter)")
    p.add_argument("--out-csv", default="location_check.csv")
    p.add_argument("--figure", help="PNG path for a summary figure")
    p.add_argument("--window-min", type=float, default=8,
                   help="minutes of game time to score (default 8)")
    p.add_argument("--min-lane-share", type=float, default=0.7,
                   help="lane_share needed to learn a corridor")
    p.add_argument("--n-lanes", type=int, default=3,
                   help="corridors when start_lane is unknown")
    p.add_argument("--corridor-window", type=float, nargs=2,
                   default=(60, 150), metavar=("T0", "T1"),
                   help="seconds used to learn corridors (default 60 150)")
    p.add_argument("--d", type=float, help="lane distance; default from data")
    p.add_argument("--d-quantile", type=float, default=0.9)
    p.add_argument("--center-radius", type=float, default=0.15,
                   help="centre zone radius as a share of the map extent")
    p.add_argument("--max-step", type=float,
                   help="ignore per-second jumps above this (teleports)")
    p.add_argument("--bootstrap", type=int, default=1000)
    p.add_argument("--min-n", type=int, default=10,
                   help="min players per hero x archetype cell")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--make-synthetic", metavar="DIR",
                   help="write synthetic test data to DIR and exit")
    return p.parse_args(argv)


def main(argv=None):
    """Run the location check."""
    args = parse_args(argv)
    if args.make_synthetic:
        make_synthetic(args.make_synthetic, args.seed)
        return 0
    if not (args.positions and args.assignments):
        print("--positions and --assignments are required")
        return 2
    rng = np.random.default_rng(args.seed)
    positions = load_table(args.positions)
    assign = load_table(args.assignments)
    pooled = load_table(args.pooled) if args.pooled else None
    players = load_table(args.players) if args.players else None
    scores, _ = build_scores(positions, assign, pooled, players, args, rng)
    table = compare(scores, args, rng)
    table.to_csv(args.out_csv, index=False)
    show = table[(table["hero_id"] == "all")]
    print(show.pivot_table(index=["scheme", "archetype"], columns="metric",
                           values="mean").round(3).to_string())
    if args.figure:
        plot_results(table, args.figure)
    print(f"wrote {args.out_csv}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
