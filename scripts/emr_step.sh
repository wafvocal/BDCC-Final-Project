#!/bin/bash
# Run one stage of the final project on the EMR primary node.
#
# Add it to the cluster as a step of type "Custom JAR":
#   JAR location: s3://us-east-1.elasticmapreduce/libs/script-runner/script-runner.jar
#   Arguments:    s3://BUCKET/code/scripts/emr_step.sh s3://BUCKET STAGE
# where BUCKET is the project's S3 bucket and STAGE is one of
#   copy      copy the raw match_player files from the Deadlock data lake to S3
#   pipeline  run the Spark pipeline over the raw files in S3
#   probe     parse one replay and print the parser's API
#   replays   download and parse a replay sample (run_replays.py)
#   replays-spark  the same on every core node (run_replays_spark.py)
# Anything after the stage is passed on to the script (copy_to_s3.py or
# run_pipeline.py). Environment variables read here (set them inline, e.g.
# bash -c "RESULTS_NAME=w540 EARLY_TICK_S=540 EARLY_EVENT_S=540 bash ..."):
#   RESULTS_NAME   folder under s3://.../results/ (default: full)
#   INPUT_PREFIX   raw data prefix under the bucket (default: raw/match_player/)
#   EARLY_TICK_S   stats snapshot in seconds (default 360, i.e. 6:00)
#   EARLY_EVENT_S  items and deaths cutoff in seconds (default 480, i.e. 8:00)
#   MIN_EXECUTORS  executors kept for the whole run (default 15, one per core node)
#   DRIVER_MEMORY  Spark driver heap for the pipeline (default 6g)
#
# The project code is read from s3://BUCKET/code/,
# so upload the repo's deadlock_playstyle/, scripts/ and docs/ folders there
# first (see the README).
set -euo pipefail

BUCKET="${1:-}"
if [[ "$BUCKET" != s3://* ]]; then
  echo "usage: emr_step.sh s3://BUCKET copy|pipeline|probe|replays|replays-spark [options]" >&2
  exit 2
fi
BUCKET="${BUCKET%/}"
shift
RESULTS_NAME="${RESULTS_NAME:-full}"
INPUT_PREFIX="${INPUT_PREFIX:-raw/match_player/}"
# One executor per core node (15 core m5.xlarge)
MIN_EXECUTORS="${MIN_EXECUTORS:-15}"
# Spark driver heap on the 16 GB primary (shared with the node's services)
DRIVER_MEMORY="${DRIVER_MEMORY:-6g}"
# Exported so config.py reads them in the Spark driver
export EARLY_TICK_S="${EARLY_TICK_S:-360}"
export EARLY_EVENT_S="${EARLY_EVENT_S:-480}"

# Fresh copy of the project code for this step
CODE="$(mktemp -d /home/hadoop/code.XXXXXX)"
aws s3 cp "$BUCKET/code/" "$CODE/" --recursive --only-show-errors
cd "$CODE"
# A code.tgz uploaded in one piece (deadlock_playstyle/, scripts/, docs/)
# overrides the loose files
if [ -f code.tgz ]; then
  tar xzf code.tgz
fi

STAGE="${1:-}"
shift || true
case "$STAGE" in
  copy)
    # Downloads run inside AWS, so this is much faster than from Jojie
    python3 scripts/copy_to_s3.py --workers 8 --bucket "${BUCKET#s3://}" "$@"
    # Keep the (possibly extended) file list next to the code
    aws s3 cp docs/raw_file_list.json \
      "$BUCKET/code/docs/raw_file_list.json" --only-show-errors
    ;;
  pipeline)
    echo "input $INPUT_PREFIX -> results/$RESULTS_NAME;" \
      "stats at ${EARLY_TICK_S}s, events at ${EARLY_EVENT_S}s"
    # pandas, pyarrow and scikit-learn are only needed on the driver, for
    # the small result tables and the paired AUC comparison. Install them
    # into the interpreter Spark runs the driver with, and log which one.
    # EMR sets it in spark-env.sh (it is newer than the system python3)
    PY="$( (set +eu; . /etc/spark/conf/spark-env.sh >/dev/null 2>&1
            echo "${PYSPARK_DRIVER_PYTHON:-${PYSPARK_PYTHON:-}}") )"
    if [ -z "$PY" ]; then
      PY="$(command -v python3.11 || command -v python3)"
    fi
    PY="$(command -v "$PY")"
    echo "driver python: $PY ($("$PY" --version 2>&1))"
    if ! "$PY" -c "import pandas, pyarrow, sklearn, xgboost" 2>/dev/null; then
      "$PY" -m pip install --user pandas pyarrow scikit-learn xgboost || {
        sudo dnf install -y -q python3-pip python3.11-pip
        "$PY" -m pip install --user pandas pyarrow scikit-learn xgboost
      }
    fi
    "$PY" -c "import sklearn, xgboost; print('sklearn', sklearn.__version__, 'xgboost', xgboost.__version__)"
    # Log the primary node's memory every minute (to diagnose kills)
    (while sleep 60; do
       echo "[mem $(date +%H:%M)] $(free -m | awk 'NR==2 {print "used " $3 " MB, free " $4 " MB, available " $7 " MB"}')"
     done) &
    MEMLOG=$!
    trap 'kill $MEMLOG 2>/dev/null' EXIT
    # Keep an executor on every core node even when the input is small
    # (dynamic allocation otherwise releases idle executors)
    spark-submit --deploy-mode client --driver-memory "$DRIVER_MEMORY" \
      --conf spark.dynamicAllocation.minExecutors="$MIN_EXECUTORS" \
      --conf spark.dynamicAllocation.initialExecutors="$MIN_EXECUTORS" \
      scripts/run_pipeline.py \
      --input "$BUCKET/$INPUT_PREFIX" \
      --assets "$BUCKET/assets" \
      --output "$BUCKET/results/$RESULTS_NAME" \
      --hero-threads 8 "$@"
    ;;
  probe|replays)
    # The Boon replay parser needs Python 3.11+, but EMR ships 3.9, so
    # install Python 3.11 from the Amazon Linux packages for these stages
    if ! command -v python3.11 >/dev/null; then
      sudo dnf install -y -q python3.11 python3.11-pip
    fi
    python3.11 --version
    python3.11 -m pip install --user --quiet boon-deadlock pandas pyarrow \
      fsspec aiohttp zstandard
    if [ "$STAGE" = probe ]; then
      python3.11 scripts/probe_replay.py "$@"
    else
      # Download and parse a stratified replay sample (see run_replays.py)
      python3.11 scripts/run_replays.py "$@"
    fi
    ;;
  replays-spark)
    # Same as "replays", but every core node parses matches (see
    # run_replays_spark.py). The parser and its packages are installed once
    # here into a folder that is shipped to the executors as an archive,
    # for the Python 3.11 that Spark runs on every node
    PY="$( (set +eu; . /etc/spark/conf/spark-env.sh >/dev/null 2>&1
            echo "${PYSPARK_DRIVER_PYTHON:-${PYSPARK_PYTHON:-}}") )"
    PY="$(command -v "${PY:-python3.11}")"
    echo "spark python: $PY ($("$PY" --version 2>&1))"
    PKGS=/home/hadoop/replay_pkgs
    rm -rf "$PKGS" "$PKGS.tgz"
    "$PY" -m pip install --quiet --target "$PKGS" boon-deadlock pandas \
      pyarrow numpy fsspec aiohttp zstandard
    tar czf "$PKGS.tgz" -C "$PKGS" .
    # Each match runs in its own child process (~2 GB) outside the JVM, so
    # keep the JVM small and leave room in the container for the children
    TASK_CPUS="${REPLAY_TASK_CPUS:-2}"
    PYTHONPATH="$PKGS" spark-submit --deploy-mode client --driver-memory 2g \
      --archives "$PKGS.tgz#replay_pkgs" \
      --conf spark.dynamicAllocation.minExecutors="$MIN_EXECUTORS" \
      --conf spark.dynamicAllocation.initialExecutors="$MIN_EXECUTORS" \
      --conf spark.executor.cores=4 --conf spark.task.cpus="$TASK_CPUS" \
      --conf spark.executor.memory=2g \
      --conf spark.executor.memoryOverhead=8g \
      scripts/run_replays_spark.py "$@"
    ;;
  *)
    echo "usage: emr_step.sh s3://BUCKET copy|pipeline|probe|replays|replays-spark [options]" >&2
    exit 2
    ;;
esac
