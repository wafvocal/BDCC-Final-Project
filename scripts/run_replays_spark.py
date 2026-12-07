"""Download and parse a replay sample on every core node with Spark.

Same sample, per-match work and outputs as ``run_replays.py``, but the
matches are spread over the cluster: each Spark task handles one match on
an executor, so 15 core nodes parse in parallel instead of one primary.
The replay parser and its packages are installed once on the primary into
a folder that ``emr_step.sh`` ships to every executor as an archive
(``--archives``); the executor's own Python runs the per-match code with
that folder on its path, so nothing is installed on the core nodes.

Each task uploads its match's Parquet files to ``<s3-out>/positions/`` and
``<s3-out>/deaths/``; matches already there are skipped, so a rerun
resumes. At the end the driver merges them into positions.parquet and
deaths.parquet and writes run_summary.json next to them.

Run through ``emr_step.sh s3://<bucket> replays-spark`` with the same
options as run_replays.py (no ``--workers``: ``REPLAY_TASK_CPUS`` in
emr_step.sh sets how many matches each 4-core node parses at once).
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_replays as rr  # noqa: E402

# Archive name given to spark-submit --archives (unpacked as ./replay_pkgs)
PKG_DIR = "replay_pkgs"


def copy(src, dest, recursive=False):
    """Copy a file or folder to S3 with the AWS CLI, or locally (tests)."""
    import shutil

    if str(dest).startswith("s3://") or str(src).startswith("s3://"):
        subprocess.run(["aws", "s3", "cp", "--only-show-errors", str(src),
                        str(dest)] + (["--recursive"] if recursive else []),
                       check=True)
    elif recursive:
        shutil.copytree(src, dest, dirs_exist_ok=True)
    else:
        Path(dest).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(src, dest)


def existing_matches(s3_out):
    """Match ids that already have a positions file under ``s3_out``."""
    if not s3_out.startswith("s3://"):  # local output folder (tests)
        return {int(p.stem) for p in Path(s3_out, "positions").glob(
            "*.parquet")}
    listing = subprocess.run(
        ["aws", "s3", "ls", f"{s3_out.rstrip('/')}/positions/"],
        capture_output=True, text=True)
    return {int(line.split()[-1].split(".")[0])
            for line in listing.stdout.splitlines()
            if line.strip().endswith(".parquet")}


def process_on_executor(rows, cfg, s3_out):
    """Spark task: parse each match in ``rows`` and upload its files.

    Runs on an executor. The per-match code (run_replays.process_match)
    runs in a child process of the executor's Python with the shipped
    package folder and the project scripts on its path, so a parser crash
    cannot take the Python worker down. Yields one result dict per match.
    """
    import json as js
    import subprocess as sp
    import sys as system
    import tempfile as tf
    from pathlib import Path as P

    from pyspark import SparkFiles

    scripts = SparkFiles.getRootDirectory()  # run_replays.py, fetch_replays
    pkgs = str(P(PKG_DIR).resolve())  # unpacked archive, container cwd
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([pkgs, scripts])}
    for row in rows:
        # the container's working dir sits on the node's large local disks
        with tf.TemporaryDirectory(dir=".") as tmp:
            local = dict(cfg, work_dir=f"{tmp}/work", out_dir=f"{tmp}/out")
            for sub in ("work", "out/positions", "out/deaths"):
                P(tmp, sub).mkdir(parents=True)
            code = ("import json, sys, run_replays as rr; "
                    "print(json.dumps(rr.process_match("
                    "json.loads(sys.argv[1]), json.loads(sys.argv[2]))))")
            done = sp.run([system.executable, "-c", code, js.dumps(row),
                           js.dumps(local)], capture_output=True, text=True,
                          env=env)
            try:
                res = js.loads(done.stdout.strip().splitlines()[-1])
            except (IndexError, ValueError):  # child died before printing
                res = {"match_id": int(row["match_id"]), "status": "failed",
                       "error": f"exit {done.returncode}: "
                                f"{done.stderr.strip()[-300:]}"}
            if res["status"] == "ok":
                # deaths first: a positions file marks the match as done
                for sub in ("deaths", "positions"):
                    path = P(tmp, "out", sub, f"{row['match_id']}.parquet")
                    if path.exists():
                        copy(path, f"{s3_out}/{sub}/{path.name}")
            res["host"] = os.uname().nodename
            yield res


def candidate_matches(spark, path, want, seed):
    """A small random subset of the assignments, enough to sample from.

    The full assignments have one row per player (tens of millions), too
    many for pandas on the primary. Spark keeps up to a few times the
    per-cell quota of random matches for each hero x archetype cell, so
    the stratified round-robin on the driver sees the same cells.
    """
    from pyspark.sql import Window
    from pyspark.sql import functions as F

    frame = spark.read.parquet(path)
    cols = [c for c in ("archetype", "shared_archetype") if c in
            frame.columns]
    frame = frame.select("match_id", "hero_id", *cols).withColumn(
        "cell", F.concat_ws("|", "hero_id", *cols))
    cells = frame.select("cell").distinct().count()
    quota = 5 * (want // max(cells, 1) + 1)  # spare matches per cell
    ranked = frame.withColumn("r", F.row_number().over(
        Window.partitionBy("cell").orderBy(F.rand(seed))))
    small = (ranked.filter(F.col("r") <= quota).drop("r", "cell")
             .toPandas())
    small["hero_id"] = small["hero_id"].astype(str)
    print(f"assignments: {cells} hero x archetype cells, "
          f"{len(small):,} candidate rows", flush=True)
    return small


def merge_from_s3(s3_out, out_dir):
    """Copy the per-match files from ``s3_out`` and merge them locally."""
    for sub in ("positions", "deaths"):
        if s3_out.startswith("s3://") or Path(s3_out, sub).is_dir():
            copy(f"{s3_out}/{sub}/", Path(out_dir, sub), recursive=True)
    return rr.merge_outputs(out_dir)


def run(args):
    """Plan on the driver, parse on the executors, merge; exit code."""
    from pyspark.sql import SparkSession

    if not args.yes_i_approved:
        print("Refusing to download replays without --yes-i-approved.")
        return 2
    started = time.time()
    s3_out = args.s3_out.rstrip("/")
    spark = SparkSession.builder.appName("replays").getOrCreate()
    want = int(args.n * max(args.oversample, 1.0))
    assign = candidate_matches(spark, args.assignments, want, args.seed)
    # oversample: only ~65% of matches have a salt; trim back to n below
    chosen = rr.fr.stratified_sample(assign, want, args.seed)
    plan = rr.build_plan(chosen)
    rank = {int(m): i for i, m in enumerate(chosen)}
    plan = (plan.assign(order=plan["match_id"].map(rank))
            .sort_values("order").drop(columns="order").head(args.n)
            .reset_index(drop=True))
    done = existing_matches(s3_out)
    todo = plan[~plan["match_id"].astype(int).isin(done)]
    print(f"{len(chosen)} sampled, {len(plan)} with salts, "
          f"{len(plan) - len(todo)} already in S3, {len(todo)} to parse",
          flush=True)
    cfg = {"start_tick": args.start_tick, "minutes": args.minutes,
           "deaths": not args.no_deaths,
           "overrides": json.loads(args.column_map) if args.column_map
           else {}}
    here = Path(__file__).resolve().parent
    for name in ("run_replays.py", "fetch_replays.py"):
        spark.sparkContext.addFile(str(here / name))
    jobs = [{"match_id": int(r.match_id), "url": r.url}
            for r in todo.itertuples()]
    results = []
    if jobs:
        # One partition per match, so Spark balances them over the nodes
        rdd = spark.sparkContext.parallelize(jobs, len(jobs))
        results = rdd.mapPartitions(
            lambda rows: process_on_executor(rows, cfg, s3_out)).collect()
    spark.stop()
    for res in results:
        print(f"{res['match_id']} {res['status']} {res.get('host', '')} "
              f"{res.get('error', '')}", flush=True)
    summary = rr.summarise(results, len(plan), len(chosen), started)
    summary["skipped_existing"] += len(plan) - len(todo)
    summary["hosts"] = len({r.get("host") for r in results})
    with tempfile.TemporaryDirectory() as tmp:
        summary["merged_rows"] = merge_from_s3(s3_out, tmp)
        Path(tmp, "run_summary.json").write_text(json.dumps(summary,
                                                            indent=2))
        plan.to_csv(Path(tmp, "plan.csv"), index=False)
        for name in ("positions.parquet", "deaths.parquet",
                     "run_summary.json", "plan.csv"):
            if Path(tmp, name).exists():
                copy(Path(tmp, name), f"{s3_out}/{name}")
    print(json.dumps(summary, indent=2))
    ok = summary["ok"] + summary["skipped_existing"]
    return 1 if summary["failed"] and not ok else 0  # partial is fine


def main(argv=None):
    """Parse the command line and run."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--assignments", required=True,
                        help="assignments Parquet dir (S3 or local)")
    parser.add_argument("--s3-out", required=True,
                        help="S3 prefix for per-match and merged outputs")
    parser.add_argument("--n", type=int, default=300)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--oversample", type=float, default=2.0,
                        help="sample n*this, keep the first n with salts")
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
