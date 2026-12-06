"""Download one Deadlock replay and show what the Boon parser returns.

Run on the EMR primary node (see emr_step.sh, stage ``probe``) before the
full replay run, to check the parser's real API and column names, which
``fetch_replays.py`` otherwise has to guess. Prints sizes, timings, the
tables Boon offers, and the columns and first rows of ``player_ticks``.

Usage:
    python3 scripts/probe_replay.py URL [--keep]
"""
import argparse
import shutil
import sys
import time
import urllib.request
from pathlib import Path

HEADERS = {"User-Agent": "bdcc-final-project/0.1 (AIM student project)"}


def download(url, dest):
    """Stream a URL to a file and return its size in bytes."""
    request = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(request, timeout=600) as resp, \
            open(dest, "wb") as out:
        shutil.copyfileobj(resp, out, length=8 * 2**20)
    return dest.stat().st_size


def decompress(src, dest):
    """Decompress a replay (zstd, bz2 or raw) and return the output size."""
    with open(src, "rb") as handle:
        print("magic bytes:", handle.read(8).hex())
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from fetch_replays import unpack_replay
    unpack_replay(src, dest)
    return dest.stat().st_size


def describe(frame, name):
    """Print the shape, columns and first rows of a parser table."""
    print(f"== {name}: shape {getattr(frame, 'shape', '?')}")
    print("columns:", list(getattr(frame, "columns", [])))
    try:
        print(frame.head(5))
    except Exception as error:  # some tables may not support head()
        print("head failed:", error)


def main():
    """Download, decompress and parse one replay, printing what is found."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("url")
    parser.add_argument("--work", default="/mnt/replay_probe")
    parser.add_argument("--keep", action="store_true")
    args = parser.parse_args()

    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    packed, demo_path = work / "replay.dem.bz2", work / "replay.dem"
    start = time.time()
    print(f"download {download(args.url, packed) / 1e6:.1f} MB "
          f"in {time.time() - start:.0f} s", flush=True)
    start = time.time()
    print(f"decompressed {decompress(packed, demo_path) / 1e6:.1f} MB "
          f"in {time.time() - start:.0f} s", flush=True)

    import boon  # installed by the step; imported late so errors are clear
    print("boon version:", getattr(boon, "__version__", "?"))
    print("boon names:", [n for n in dir(boon) if not n.startswith("_")])
    demo = boon.Demo(str(demo_path))
    for name in [n for n in dir(demo) if not n.startswith("_")]:
        print("Demo attribute:", name)
    print("available_datasets:", getattr(demo, "available_datasets", "?"))
    # load() fills the Demo in place (it returns None); the table is then
    # read from the attribute of the same name
    for name in ("player_ticks", "kills", "world_ticks", "damage"):
        start = time.time()
        try:
            demo.load(name)
            frame = getattr(demo, name)
        except Exception as error:  # report and try the next table
            print(f"{name} failed: {str(error)[:300]}")
            continue
        print(f"{name} took {time.time() - start:.0f} s")
        describe(frame, name)
    for name in ("players", "match_id", "build", "banned_heroes"):
        try:
            print(f"{name}:", str(getattr(demo, name))[:1500])
        except Exception as error:  # attribute may not exist
            print(f"{name} failed: {str(error)[:200]}")
    if not args.keep:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
