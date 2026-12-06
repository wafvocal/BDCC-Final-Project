"""Download and parse a stratified replay sample on the EMR primary node.

Pipeline: sample N matches (hero x archetype) from the assignments, look up
their replay salts (row-group pruned Parquet reads), then a process pool
downloads, decompresses, parses and deletes each replay. Per-match Parquet
files go to <out-dir>/positions and <out-dir>/deaths; the run is resumable.
At the end they are merged into positions.parquet and deaths.parquet, a
run_summary.json is written and the directory is copied to --s3-out.

Usage:
    python3 scripts/run_replays.py \
        --assignments s3://<bucket>/results/X/assignments \
        --n 300 --work-dir /mnt/replays --out-dir /mnt/replay_out \
        --s3-out s3://<bucket>/results/X/replays \
        --column-map '{"x": ["pos_x"]}' --yes-i-approved
"""
import argparse
import json
import subprocess
import sys
import tempfile
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fetch_replays as fr  # noqa: E402

MB = 1024 * 1024


def local_copy(path, tmp):
    """Return a local path for path, copying from S3 when needed."""
    if not str(path).startswith("s3://"):
        return str(path)
    dest = Path(tmp) / Path(str(path).rstrip("/")).name
    subprocess.run(["aws", "s3", "cp", "--recursive", "--only-show-errors",
                    str(path), str(dest)], check=True)
    return str(dest)


def load_assignments(path):
    """Read assignments (local or S3, hive partitioned) with a hero_id."""
    with tempfile.TemporaryDirectory() as tmp:
        frame = pd.read_parquet(local_copy(path, tmp))
    if "hero_id" not in frame.columns:  # pooled table without heroes
        frame["hero_id"] = 0
    frame["hero_id"] = frame["hero_id"].astype(str)
    return frame


def build_plan(chosen, lookup=None):
    """Plan DataFrame (match_id, cluster_id, replay_salt, url) for matches."""
    lookup = lookup or fr.lookup_salts
    salts = lookup(chosen)
    plan = fr.make_plan(salts)
    plan["cluster_id"] = salts["cluster_id"].to_numpy()
    plan["replay_salt"] = salts["replay_salt"].to_numpy()
    return plan


def process_match(job, cfg):
    """Download, decompress, parse and write one match; clean up files.

    Returns a dict with status, sizes in MB and timings; never raises.
    """
    match_id, url = int(job["match_id"]), job["url"]
    work, out = Path(cfg["work_dir"]), Path(cfg["out_dir"])
    pos_file = out / "positions" / f"{match_id}.parquet"
    death_file = out / "deaths" / f"{match_id}.parquet"
    res = {"match_id": match_id, "status": "ok"}
    if pos_file.exists():
        res["status"] = "skipped"
        return res
    packed, dem = work / f"{match_id}.dem.bz2", work / f"{match_id}.dem"
    args = SimpleNamespace(start_tick=cfg["start_tick"],
                           minutes=cfg["minutes"])
    try:
        t0 = time.time()
        fr.download(url, packed)
        res["download_mb"] = round(packed.stat().st_size / MB, 1)
        t1 = time.time()
        fr.unpack_replay(packed, dem)
        packed.unlink()  # free the compressed copy before parsing
        res["dem_mb"] = round(dem.stat().st_size / MB, 1)
        t2 = time.time()
        pos, deaths = fr.parse_replay(dem, match_id, args, cfg["overrides"])
        if cfg["deaths"]:
            deaths.to_parquet(death_file)
        pos.to_parquet(pos_file)  # written last: marks the match as done
        res["rows"] = len(pos)
        res["secs"] = {"download": round(t1 - t0, 1),
                       "decompress": round(t2 - t1, 1),
                       "parse": round(time.time() - t2, 1)}
    except Exception as error:  # keep the pool going; a rerun retries
        res["status"] = "failed"
        res["error"] = f"{type(error).__name__}: {error}"
        res["trace"] = traceback.format_exc(limit=3)
        death_file.unlink(missing_ok=True)
    finally:
        packed.unlink(missing_ok=True)
        dem.unlink(missing_ok=True)
    return res


def run_pool(plan, cfg, workers, executor_cls=ProcessPoolExecutor):
    """Run process_match over the plan with a pool; return result dicts."""
    results = []
    jobs = plan.to_dict("records")
    with executor_cls(max_workers=workers) as pool:
        futures = [pool.submit(process_match, job, cfg) for job in jobs]
        for i, future in enumerate(as_completed(futures), start=1):
            res = future.result()
            results.append(res)
            print(f"[{i}/{len(jobs)}] {res['match_id']} {res['status']} "
                  f"{res.get('error', '')}", flush=True)
    return results


def merge_outputs(out_dir):
    """Merge per-match Parquet files into positions/deaths.parquet."""
    out_dir = Path(out_dir)
    sizes = {}
    for name in ("positions", "deaths"):
        files = sorted((out_dir / name).glob("*.parquet"))
        if files:
            merged = pd.concat(pd.read_parquet(f) for f in files)
            merged.to_parquet(out_dir / f"{name}.parquet")
            sizes[name] = len(merged)
    return sizes


def summarise(results, plan_size, sampled, started):
    """Build the run summary dict from the per-match results."""
    def count(status):
        """Count results with the given status."""
        return sum(r["status"] == status for r in results)

    return {
        "matches_sampled": sampled, "matches_with_salts": plan_size,
        "attempted": len(results), "ok": count("ok"),
        "skipped_existing": count("skipped"), "failed": count("failed"),
        "failed_ids": [r["match_id"] for r in results
                       if r["status"] == "failed"],
        "errors": sorted({r["error"] for r in results if "error" in r})[:10],
        "download_mb": round(sum(r.get("download_mb", 0)
                                 for r in results), 1),
        "decompressed_mb": round(sum(r.get("dem_mb", 0)
                                     for r in results), 1),
        "elapsed_s": round(time.time() - started, 1)}


def upload(out_dir, s3_out):
    """Copy the output directory to S3 with the AWS CLI."""
    subprocess.run(["aws", "s3", "cp", "--recursive", "--only-show-errors",
                    str(out_dir), s3_out], check=True)


def run(args, lookup=None, executor_cls=ProcessPoolExecutor):
    """Run the whole pipeline; return a process exit code."""
    if not args.yes_i_approved:
        print("Refusing to download replays without --yes-i-approved.")
        return 2
    started = time.time()
    out_dir, work = Path(args.out_dir), Path(args.work_dir)
    for sub in ("positions", "deaths"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    assign = load_assignments(args.assignments)
    # oversample: only ~65% of matches have a salt; trim back to n below
    want = int(args.n * max(args.oversample, 1.0))
    chosen = fr.stratified_sample(assign, want, args.seed)
    plan = build_plan(chosen, lookup)
    rank = {int(m): i for i, m in enumerate(chosen)}
    plan = plan.assign(order=plan["match_id"].map(rank))
    plan = plan.sort_values("order").drop(columns="order").head(args.n)
    plan = plan.reset_index(drop=True)  # keeps the stratified round-robin
    print(f"{len(chosen)} sampled, {len(plan)} with salts", flush=True)
    plan.to_csv(out_dir / "plan.csv", index=False)
    cfg = {"work_dir": str(work), "out_dir": str(out_dir),
           "start_tick": args.start_tick, "minutes": args.minutes,
           "deaths": not args.no_deaths,
           "overrides": json.loads(args.column_map) if args.column_map
           else {}}
    results = run_pool(plan, cfg, args.workers, executor_cls)
    summary = summarise(results, len(plan), len(chosen), started)
    summary["merged_rows"] = merge_outputs(out_dir)
    (out_dir / "run_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    if args.s3_out:
        upload(out_dir, args.s3_out)
    done = summary["ok"] + summary["skipped_existing"]
    return 1 if summary["failed"] and not done else 0  # partial is fine


def main(argv=None):
    """Parse the command line and run the pipeline."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--assignments", required=True,
                        help="assignments Parquet dir/file (S3 or local)")
    parser.add_argument("--n", type=int, default=300)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--oversample", type=float, default=1.6,
                        help="sample n*this, keep the first n with salts")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--work-dir", default="/mnt/replays",
                        help="scratch dir for .bz2/.dem (deleted per match)")
    parser.add_argument("--out-dir", default="/mnt/replay_out")
    parser.add_argument("--s3-out", help="S3 prefix to upload out-dir to")
    parser.add_argument("--minutes", type=float, default=10,
                        help="minutes of game time to keep (0 = all)")
    parser.add_argument("--start-tick", type=int,
                        help="override the replay's game_start_tick")
    parser.add_argument("--no-deaths", action="store_true")
    parser.add_argument("--column-map",
                        help='JSON overrides, e.g. {"x": ["pos_x"]}')
    parser.add_argument("--yes-i-approved", action="store_true",
                        help="confirm the owner approved the downloads")
    return run(parser.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
