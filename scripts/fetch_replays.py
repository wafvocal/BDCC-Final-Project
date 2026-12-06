"""Plan and fetch a stratified sample of Deadlock replays for positions.

Two steps, both OFF by default for the network and the parser:

  plan   pick N matches stratified over hero x archetype, look up their
         replay salts in the data lake `match_salts` table and write a
         plan CSV (match_id, url, est_size_mb). Needs the network.
  fetch  download each replay (.dem.bz2), decompress, parse it with the
         Boon parser into ~1 Hz positions (match_id, hero_id, team, start_lane,
         game_time_s, x, y, alive) and delete the .dem.
         Optional deaths.parquet with --deaths. Refuses to
         run without --yes-i-approved. Resumable: matches that already
         have a parsed file are skipped.

Usage:
    python scripts/fetch_replays.py plan --assignments assign.parquet \
        --n 300 --out data/replay_plan.csv
    python scripts/fetch_replays.py fetch --plan data/replay_plan.csv \
        --out-dir data/positions --yes-i-approved

UNVERIFIED assumptions are tagged "UNVERIFIED" below; check them on one
match before running a full fetch.
"""
import argparse
import bz2
import json
import shutil
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

BASE_URL = "https://data.deadlock-api.com"
MANIFEST_URL = f"{BASE_URL}/v1/manifest.json"
# The site rejects Python's default user agent (HTTP 403), so name ours
HEADERS = {"User-Agent": "bdcc-final-project/0.1 (AIM student project)"}
SALT_TABLE = "match_salts"
# UNVERIFIED: replay URL pattern (app id 1422450 is Deadlock on Steam)
REPLAY_URL = "http://replay{cluster_id}.valve.net/1422450/" \
    "{match_id}_{replay_salt}.dem.bz2"
EST_MB_PER_MATCH = 280.0  # compressed replays are 205-339 MB each
# Boon 0.19 column names (verified on a real replay); --column-map overrides
COLUMN_MAP = {
    "tick": ["tick"], "steam_id": ["steam_id"], "hero_id": ["hero_id"],
    "x": ["x"], "y": ["y"], "lifestate": ["lifestate"],
    "team_num": ["team_num"], "start_lane": ["start_lane"],
    "victim": ["victim_hero_id"], "attacker": ["attacker_hero_id"],
}
# ASSUMPTION: team_num 2 = Amber Hand = Team0, 3 = Sapphire Flame = Team1;
# check against match_player's team column for the same match
TEAM_MAP = {2: 0, 3: 1}
ALIVE_STATE = 0  # ASSUMPTION: Source 2 LIFE_ALIVE value of lifestate
CHUNK = 8 * 1024 * 1024
ATTEMPTS = 3


def open_url(url, timeout=300):
    """Open a URL with the project's User-Agent header."""
    request = urllib.request.Request(url, headers=HEADERS)
    return urllib.request.urlopen(request, timeout=timeout)


def load_manifest():
    """Download and parse the data lake manifest."""
    with open_url(MANIFEST_URL, timeout=60) as response:
        return json.load(response)


def load_table(path):
    """Read a Parquet or CSV file into a DataFrame."""
    path = Path(path)
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)
    return pd.read_parquet(path)


def stratified_sample(assign, n, seed=0):
    """Pick n matches spread over hero x archetype cells.

    Round-robin over the cells (rarest first), each time taking a random
    unused match that contains the cell, so rare cells are covered.
    """
    rng = np.random.default_rng(seed)
    cols = [c for c in ("archetype", "shared_archetype")
            if c in assign.columns]
    if not cols:
        raise ValueError("assignments need archetype or shared_archetype")
    cell = assign["hero_id"].astype(str)
    for col in cols:
        cell = cell + "|" + assign[col].astype(str)
    pool = {}
    for key, matches in assign.groupby(cell)["match_id"]:
        pool[key] = list(rng.permutation(matches.unique()))
    order = sorted(pool, key=lambda k: len(pool[k]))
    chosen, seen = [], set()
    while len(chosen) < n and any(pool.values()):
        for key in order:
            while pool[key] and pool[key][-1] in seen:
                pool[key].pop()
            if pool[key] and len(chosen) < n:
                match = pool[key].pop()
                seen.add(match)
                chosen.append(match)
    return chosen


def salts_from_file(pfile, wanted):
    """Read salt rows for the wanted ids from one open ParquetFile.

    Only row groups whose match_id min/max statistics overlap the wanted
    ids are read; groups without statistics are read to be safe.
    """
    cols = ["match_id", "cluster_id", "replay_salt"]
    idx = pfile.schema_arrow.get_field_index("match_id")
    parts = []
    for i in range(pfile.num_row_groups):
        stats = pfile.metadata.row_group(i).column(idx).statistics
        if stats is not None and stats.has_min_max:
            lo = np.searchsorted(wanted, stats.min, side="left")
            hi = np.searchsorted(wanted, stats.max, side="right")
            if lo == hi:  # no wanted id inside this row group's range
                continue
        table = pfile.read_row_group(i, columns=cols).to_pandas()
        parts.append(table[table["match_id"].isin(wanted)])
    if not parts:
        return pd.DataFrame(columns=cols)
    return pd.concat(parts)


def lookup_salts(match_ids, opener=None):
    """Fetch rows of the match_salts table for the wanted match ids.

    The manifest file entries carry no match id range, so every snapshot
    file is opened over HTTP (range requests via fsspec) and pruned by
    Parquet row-group statistics. opener(url) returns a file object; the
    default uses fsspec with the project's User-Agent. Rows without a
    replay_salt are dropped. Network access: only `plan` and run_replays.
    """
    import pyarrow.parquet as pq

    if opener is None:
        import fsspec

        fs = fsspec.filesystem("http", headers=HEADERS)
        opener = fs.open
    wanted = np.array(sorted(int(m) for m in match_ids), dtype="uint64")
    manifest = load_manifest()
    parts = []
    for meta in manifest["tables"][SALT_TABLE]["files"]:
        with opener(f"{BASE_URL}/{meta['key']}") as handle:
            parts.append(salts_from_file(pq.ParquetFile(handle), wanted))
    out = pd.concat(parts) if parts else pd.DataFrame(
        columns=["match_id", "cluster_id", "replay_salt"])
    out = out.dropna(subset=["replay_salt", "cluster_id"])
    out = out.drop_duplicates("match_id")
    return out.astype({"match_id": "int64", "cluster_id": "int64",
                       "replay_salt": "int64"})


def make_plan(salts):
    """Plan rows: match_id, url, est_size_mb."""
    urls = [REPLAY_URL.format(cluster_id=r.cluster_id, match_id=r.match_id,
                              replay_salt=r.replay_salt)
            for r in salts.itertuples()]
    return pd.DataFrame({"match_id": salts["match_id"].to_numpy(),
                         "url": urls, "est_size_mb": EST_MB_PER_MATCH})


def run_plan(args):
    """Sample matches, look up salts, write and summarise the plan."""
    assign = load_table(args.assignments)
    chosen = stratified_sample(assign, args.n, args.seed)
    plan = make_plan(lookup_salts(chosen))
    plan.to_csv(args.out, index=False)
    print(f"{len(chosen)} matches sampled, {len(plan)} with salts; "
          f"~{plan['est_size_mb'].sum() / 1000:.1f} GB to download "
          f"(estimate); wrote {args.out}")
    return 0


def download(url, dest):
    """Stream a URL to a file, retrying a few times."""
    for attempt in range(1, ATTEMPTS + 1):
        try:
            with open_url(url) as response, open(dest, "wb") as handle:
                shutil.copyfileobj(response, handle, CHUNK)
            return
        except OSError as error:  # network failure; wait and retry
            print(f"retry {attempt}/{ATTEMPTS} {url}: {error}")
            time.sleep(10 * attempt)
    raise RuntimeError(f"gave up on {url}")


def unpack_replay(src, dest):
    """Decompress a downloaded replay to a .dem file, by its magic bytes.

    Valve serves ``.dem.bz2`` URLs, but the files seen so far are
    Zstandard-compressed (magic 28 B5 2F FD), so detect the format instead
    of trusting the extension: zstd, bz2 ("BZh") or an uncompressed demo.
    """
    with open(src, "rb") as handle:
        magic = handle.read(4)
    with open(src, "rb") as inp, open(dest, "wb") as out:
        if magic == bytes.fromhex("28b52ffd"):  # zstd frame magic
            import zstandard  # installed by the EMR step
            zstandard.ZstdDecompressor().copy_stream(inp, out)
        elif magic[:3] == b"BZh":
            with bz2.open(inp, "rb") as unpacked:
                shutil.copyfileobj(unpacked, out, CHUNK)
        else:
            shutil.copyfileobj(inp, out, CHUNK)


def pick_column(frame, name, overrides):
    """Resolve a logical column name to a real one in the frame."""
    for cand in overrides.get(name) or COLUMN_MAP[name]:
        if cand in frame.columns:
            return cand
    raise KeyError(f"no column for {name!r} among {list(frame.columns)}; "
                   "pass --column-map")


def to_pandas(table, wanted):
    """Convert a Polars table (or pandas stand-in) to pandas, wanted cols."""
    if hasattr(table, "to_pandas"):  # Polars: select first to save memory
        table = table.select(wanted).to_pandas()
    return table[wanted].copy()


def parse_replay(dem_path, match_id, args, overrides):
    """Parse one replay into (positions, deaths) DataFrames.

    positions: match_id, hero_id, team, start_lane, game_time_s (1 Hz, whole
    seconds), x, y, alive. deaths: match_id, hero_id, team, game_time_s, x,
    y, attacker_hero_id. steam_id and player names are never kept.
    Game time = (tick - game_start_tick) / tick_rate; rows before 0 and after
    --minutes (0 = whole match) are dropped.
    """
    from boon import Demo  # imported late: only installed on EMR

    demo = Demo(str(dem_path))
    for name in ("player_ticks", "kills"):
        demo.load(name)  # fills demo.<name>; returns None
    start = (demo.game_start_tick if args.start_tick is None
             else args.start_tick)
    rate = int(round(demo.tick_rate))
    ov = overrides
    ticks = to_pandas(demo.player_ticks, [
        pick_column(demo.player_ticks, k, ov) for k in
        ("tick", "steam_id", "hero_id", "x", "y", "lifestate")])
    ticks.columns = ["tick", "steam_id", "hero_id", "x", "y", "lifestate"]
    players = to_pandas(demo.players, [
        pick_column(demo.players, k, ov)
        for k in ("steam_id", "team_num", "start_lane")])
    players.columns = ["steam_id", "team_num", "start_lane"]
    ticks["tick"] = ticks["tick"].astype("int64")
    ticks = ticks.merge(players, on="steam_id", how="left")
    ticks = ticks.drop(columns="steam_id")  # privacy: no ids in outputs
    ticks["team"] = ticks["team_num"].map(TEAM_MAP)
    ticks = ticks.drop(columns="team_num")
    ticks["rel"] = ticks["tick"] - start
    limit = args.minutes * 60 * rate if args.minutes > 0 else None
    keep = ticks["rel"] >= 0
    if limit is not None:
        keep &= ticks["rel"] < limit
    window = ticks[keep]
    pos = window[window["rel"] % rate == 0].copy()  # 1 Hz sampling
    pos["game_time_s"] = pos["rel"] // rate
    pos["alive"] = pos["lifestate"] == ALIVE_STATE
    pos.insert(0, "match_id", match_id)
    pos = pos[["match_id", "hero_id", "team", "start_lane", "game_time_s",
               "x", "y", "alive"]].reset_index(drop=True)
    deaths = parse_deaths(demo, ticks, match_id, start, rate, limit, ov)
    return pos, deaths


def parse_deaths(demo, ticks, match_id, start, rate, limit, overrides):
    """Build deaths; victim x, y come from the latest tick <= the kill."""
    kills = to_pandas(demo.kills, [
        pick_column(demo.kills, k, overrides)
        for k in ("tick", "victim", "attacker")])
    kills.columns = ["tick", "hero_id", "attacker_hero_id"]
    kills["tick"] = kills["tick"].astype("int64")
    kills = kills.sort_values("tick")
    where = ticks[["tick", "hero_id", "x", "y", "team"]].sort_values("tick")
    out = pd.merge_asof(kills, where, on="tick", by="hero_id",
                        direction="backward")
    rel = out["tick"] - start
    out = out[(rel >= 0) & (rel < limit if limit is not None else True)]
    out = out.assign(game_time_s=(rel / rate), match_id=match_id)
    return out[["match_id", "hero_id", "team", "game_time_s", "x", "y",
                "attacker_hero_id"]].reset_index(drop=True)


def fetch_one(row, args, overrides):
    """Download, unpack and parse one match; delete the big files."""
    work = Path(args.out_dir)
    final = work / f"{row.match_id}.parquet"
    if final.exists():
        return "skipped"
    packed = work / f"{row.match_id}.dem.bz2"
    dem = work / f"{row.match_id}.dem"
    try:
        download(row.url, packed)
        unpack_replay(packed, dem)
        pos, deaths = parse_replay(dem, row.match_id, args, overrides)
        if args.deaths:
            deaths.to_parquet(work / f"{row.match_id}.deaths.part")
        pos.to_parquet(final)
    finally:
        packed.unlink(missing_ok=True)
        dem.unlink(missing_ok=True)
    return "done"


def run_fetch(args):
    """Fetch every planned match, then merge the per-match files."""
    if not args.yes_i_approved:
        print("Refusing to download replays without --yes-i-approved.")
        return 2
    overrides = json.loads(args.column_map) if args.column_map else {}
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    plan = pd.read_csv(args.plan)
    failed = []
    for i, row in enumerate(plan.itertuples(), start=1):
        try:
            status = fetch_one(row, args, overrides)
        except Exception as error:  # keep going; rerun retries failures
            failed.append(row.match_id)
            status = f"FAILED ({error})"
        print(f"[{i}/{len(plan)}] {row.match_id} {status}", flush=True)
    out_dir = Path(args.out_dir)
    parts = [p for p in sorted(out_dir.glob("*.parquet"))
             if p.name not in ("positions.parquet", "deaths.parquet")]
    if parts:
        pd.concat(pd.read_parquet(p) for p in parts).to_parquet(
            out_dir / "positions.parquet")
    deaths = sorted(out_dir.glob("*.deaths.part"))
    if deaths:
        pd.concat(pd.read_parquet(p) for p in deaths).to_parquet(
            out_dir / "deaths.parquet")
    print(f"{len(failed)} failed; rerun to retry them")
    return 1 if failed else 0


def main(argv=None):
    """Parse the command line and run plan or fetch."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    plan = sub.add_parser("plan", help="sample matches and write the plan")
    plan.add_argument("--assignments", required=True,
                      help="match_id, hero_id, archetype "
                           "and/or shared_archetype (Parquet/CSV)")
    plan.add_argument("--n", type=int, default=300)
    plan.add_argument("--seed", type=int, default=0)
    plan.add_argument("--out", default="data/replay_plan.csv")
    plan.set_defaults(func=run_plan)
    fetch = sub.add_parser("fetch", help="download and parse replays")
    fetch.add_argument("--plan", default="data/replay_plan.csv")
    fetch.add_argument("--out-dir", default="data/positions")
    fetch.add_argument("--minutes", type=float, default=10,
                       help="minutes of game time to keep (default 10; "
                            "0 = the full match)")
    fetch.add_argument("--deaths", action="store_true",
                       help="also write deaths.parquet")
    fetch.add_argument("--start-tick", type=int,
                       help="override the replay's game_start_tick")
    fetch.add_argument("--column-map",
                       help='JSON overrides, e.g. {"x": ["pos_x"]}')
    fetch.add_argument("--yes-i-approved", action="store_true",
                       help="confirm the owner approved the downloads")
    fetch.set_defaults(func=run_fetch)
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
