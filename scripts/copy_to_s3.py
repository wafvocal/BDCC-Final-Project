"""Copy the newest match_player files from the Deadlock data lake to S3.

Picks the newest *base* files in the data lake manifest until their total
size reaches the target (60 GB by default) and streams each one from
data.deadlock-api.com straight into S3, so nothing is stored on Jojie.

The chosen files are saved to docs/raw_file_list.json on the first run and
reused afterwards, so a rerun copies the same files. Files already in S3
with the right size are skipped, which makes it safe to rerun after an
interruption. If a run is killed outright, unfinished multipart uploads can
linger; list them with `aws s3api list-multipart-uploads --bucket <bucket>`.

To grow the data backwards in time (keeps the files already copied):
    python scripts/copy_to_s3.py --target-gb 100 --extend --dry-run

Usage (on Jojie, from the repo root):
    python scripts/copy_to_s3.py --dry-run
    nohup python scripts/copy_to_s3.py > data/copy_to_s3.log 2>&1 &
"""
import argparse
import os
import json
import signal
import subprocess
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

BASE_URL = "https://data.deadlock-api.com"
MANIFEST_URL = f"{BASE_URL}/v1/manifest.json"
# The site rejects Python's default user agent (HTTP 403), so name ours
HEADERS = {"User-Agent": "bdcc-final-project/0.1 (AIM student project)"}
# Destination bucket name, without s3:// (set by --bucket or PROJECT_BUCKET)
BUCKET = os.environ.get("PROJECT_BUCKET", "")
REGION = "us-east-1"
PREFIX = "raw/match_player"
FILE_LIST = Path(__file__).resolve().parent.parent / "docs/raw_file_list.json"
CHUNK = 8 * 1024 * 1024  # bytes read from the data lake at a time
ATTEMPTS = 3  # tries per file before giving up on it

print_lock = threading.Lock()


def log(message):
    """Print a timestamped line, one thread at a time."""
    with print_lock:
        print(f"{time.strftime('%H:%M:%S')} {message}", flush=True)


def open_url(url, timeout=300):
    """Open a URL with the project's User-Agent header."""
    request = urllib.request.Request(url, headers=HEADERS)
    return urllib.request.urlopen(request, timeout=timeout)


def load_manifest():
    """Download and parse the data lake manifest."""
    with open_url(MANIFEST_URL, timeout=60) as response:
        return json.load(response)


def s3_key(lake_key):
    """S3 key for a data lake file: the prefix, its partition, its name."""
    partition, name = lake_key.split("/")[-2:]
    return f"{PREFIX}/{partition}/{name}"


def pick_newest(files, target_bytes):
    """Return the newest base files whose sizes add up to target_bytes."""
    base = [f for f in files if f["kind"] == "base"]
    base.sort(key=lambda f: f["max_start_time"], reverse=True)
    picked, total = [], 0
    for meta in base:
        if total >= target_bytes:
            break
        picked.append(meta)
        total += meta["bytes"]
    return picked


def describe_files(picked, manifest):
    """Describe the chosen files and their totals, with their S3 keys."""
    keep = ["key", "partition", "bytes", "rows", "min_match_id",
            "max_match_id", "min_start_time", "max_start_time"]
    files = [{**{k: meta[k] for k in keep}, "s3_key": s3_key(meta["key"])}
             for meta in picked]
    return {
        "manifest_version": manifest["version"],
        "manifest_generated_at": manifest["generated_at"],
        "source": BASE_URL,
        "destination": f"s3://{BUCKET}/{PREFIX}/",
        "files": len(files),
        "total_bytes": sum(f["bytes"] for f in files),
        "total_rows": sum(f["rows"] for f in files),
        "matches_from": min(f["min_start_time"] for f in files),
        "matches_to": max(f["max_start_time"] for f in files),
        "file_list": files,
    }


def build_file_list(target_gb):
    """Choose the files to copy and describe them, with their S3 keys."""
    manifest = load_manifest()
    picked = pick_newest(manifest["tables"]["match_player"]["files"],
                         target_gb * 1e9)
    return describe_files(picked, manifest)


def extend_file_list(selection, target_gb):
    """Grow a saved file list backwards in time until it reaches target_gb.

    Every file already in the list is kept. New files are the newest base
    files that are older than the oldest file in the list, so the data
    grows into the past and the matches already copied do not change.
    """
    manifest = load_manifest()
    have = {f["key"] for f in selection["file_list"]}
    oldest = min(f["max_start_time"] for f in selection["file_list"])
    older = [f for f in manifest["tables"]["match_player"]["files"]
             if f["kind"] == "base" and f["key"] not in have
             and f["max_start_time"] <= oldest]
    older.sort(key=lambda f: f["max_start_time"], reverse=True)
    total = sum(f["bytes"] for f in selection["file_list"])
    added = []
    for meta in older:
        if total >= target_gb * 1e9:
            break
        added.append(meta)
        total += meta["bytes"]
    by_key = {f["key"]: f for f in manifest["tables"]["match_player"]["files"]}
    # Re-describe from the manifest; fall back to the saved entry if a file
    # is no longer listed there
    kept = [by_key.get(f["key"], f) for f in selection["file_list"]]
    extended = describe_files(kept + added, manifest)
    extended["extended_from_files"] = len(selection["file_list"])
    return extended


def load_or_build_file_list(target_gb, refresh, extend=False):
    """Reuse the saved file list, extend it backwards, or build a new one."""
    if FILE_LIST.exists() and not refresh:
        saved = json.loads(FILE_LIST.read_text())
        if not extend or saved["total_bytes"] >= target_gb * 1e9:
            return saved
        selection = extend_file_list(saved, target_gb)
    else:
        selection = build_file_list(target_gb)
    FILE_LIST.parent.mkdir(parents=True, exist_ok=True)
    FILE_LIST.write_text(json.dumps(selection, indent=1) + "\n")
    return selection


def existing_sizes():
    """Map each S3 key already under PREFIX to its size in bytes."""
    result = subprocess.run(
        ["aws", "s3api", "list-objects-v2", "--bucket", BUCKET,
         "--prefix", PREFIX, "--region", REGION,
         "--query", "Contents[].[Key,Size]", "--output", "json"],
        capture_output=True, text=True, check=True)
    return {key: size for key, size in json.loads(result.stdout) or []}


def stream_to_s3(meta):
    """Stream one data lake file into S3, aborting if it arrives short."""
    dest = f"s3://{BUCKET}/{meta['s3_key']}"
    upload = subprocess.Popen(
        ["aws", "s3", "cp", "-", dest, "--region", REGION,
         "--expected-size", str(meta["bytes"]), "--only-show-errors"],
        stdin=subprocess.PIPE)
    copied = 0
    try:
        with open_url(f"{BASE_URL}/{meta['key']}") as response:
            while chunk := response.read(CHUNK):
                upload.stdin.write(chunk)
                copied += len(chunk)
        if copied != meta["bytes"]:
            raise IOError(f"got {copied:,} of {meta['bytes']:,} bytes")
    except BaseException:
        # Interrupt instead of closing stdin: on EOF the CLI would finish
        # uploading a partial file, but on Ctrl+C it cancels and cleans up
        upload.send_signal(signal.SIGINT)
        try:
            upload.wait(timeout=60)
        except subprocess.TimeoutExpired:
            upload.kill()
            upload.wait()
        raise
    upload.stdin.close()
    if upload.wait() != 0:
        raise RuntimeError(f"aws s3 cp exited with {upload.returncode}")


def copy_with_retries(meta):
    """Copy one file, trying up to ATTEMPTS times; return seconds taken."""
    for attempt in range(1, ATTEMPTS + 1):
        start = time.time()
        try:
            stream_to_s3(meta)
            return time.time() - start
        except Exception as error:  # network or upload failure
            log(f"retry {attempt}/{ATTEMPTS} {meta['s3_key']}: {error}")
            time.sleep(10 * attempt)
    raise RuntimeError(f"gave up on {meta['s3_key']}")


def copy_all(files, workers):
    """Copy the files in parallel and log progress; return failed keys."""
    total_gb = sum(f["bytes"] for f in files) / 1e9
    done_gb, failed, start = 0.0, [], time.time()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(copy_with_retries, f): f for f in files}
        for count, future in enumerate(as_completed(futures), start=1):
            meta = futures[future]
            try:
                seconds = future.result()
            except Exception as error:
                failed.append(meta["s3_key"])
                log(f"FAILED {meta['s3_key']}: {error}")
                continue
            done_gb += meta["bytes"] / 1e9
            rate = done_gb * 1e3 / (time.time() - start)
            log(f"[{count}/{len(files)}] {meta['s3_key']} "
                f"({meta['bytes'] / 1e6:.0f} MB, {seconds:.0f} s) | "
                f"{done_gb:.1f}/{total_gb:.1f} GB at {rate:.1f} MB/s")
    return failed


def main():
    """Pick the files, skip the ones already in S3, copy the rest."""
    global BUCKET
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--target-gb", type=float, default=60,
                        help="total size to copy, in GB (default 60)")
    parser.add_argument("--workers", type=int, default=4,
                        help="files copied at the same time (default 4)")
    parser.add_argument("--refresh", action="store_true",
                        help="pick the files again from the latest manifest")
    parser.add_argument("--extend", action="store_true",
                        help="keep the saved files and add older ones until "
                             "--target-gb is reached")
    parser.add_argument("--dry-run", action="store_true",
                        help="show what would be copied, then stop")
    parser.add_argument("--bucket", default=BUCKET,
                        help="destination S3 bucket name, without s3:// "
                        "(default: the PROJECT_BUCKET environment variable)")
    args = parser.parse_args()
    if not args.bucket:
        parser.error("set --bucket or the PROJECT_BUCKET environment variable")
    BUCKET = args.bucket.removeprefix("s3://").rstrip("/")

    selection = load_or_build_file_list(args.target_gb, args.refresh,
                                        args.extend)
    files = selection["file_list"]
    log(f"{len(files)} files, {selection['total_bytes'] / 1e9:.1f} GB, "
        f"{selection['total_rows']:,} rows, matches from "
        f"{time.strftime('%Y-%m-%d', time.gmtime(selection['matches_from']))}"
        f" to "
        f"{time.strftime('%Y-%m-%d', time.gmtime(selection['matches_to']))}"
        f" (manifest v{selection['manifest_version']})")

    in_s3 = existing_sizes()
    todo = [f for f in files if in_s3.get(f["s3_key"]) != f["bytes"]]
    log(f"{len(files) - len(todo)} already in S3, {len(todo)} to copy")
    if args.dry_run or not todo:
        return 0

    failed = copy_all(todo, args.workers)
    if failed:
        log(f"{len(failed)} files failed; rerun the script to retry them")
        return 1
    log("All files copied. Check with: aws s3 ls --human-readable "
        f"--summarize --recursive s3://{BUCKET}/{PREFIX}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
