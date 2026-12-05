#!/bin/bash
# Run one stage of the final project on the EMR primary node.
#
# Add it to the cluster as a step of type "Custom JAR":
#   JAR location: s3://us-east-1.elasticmapreduce/libs/script-runner/script-runner.jar
#   Arguments:    s3://BUCKET/code/scripts/emr_step.sh s3://BUCKET STAGE
# where BUCKET is the project's S3 bucket and STAGE is one of
#   copy      copy the raw match_player files from the Deadlock data lake to S3
#   pipeline  run the Spark pipeline over the raw files in S3
# Anything after "pipeline" is passed on to scripts/run_pipeline.py.
#
# The project code is read from s3://BUCKET/code/,
# so upload the repo's deadlock_playstyle/, scripts/ and docs/ folders there
# first (see the README).
set -euo pipefail

BUCKET="${1:-}"
if [[ "$BUCKET" != s3://* ]]; then
  echo "usage: emr_step.sh s3://BUCKET copy|pipeline [pipeline options]" >&2
  exit 2
fi
BUCKET="${BUCKET%/}"
shift

# Fresh copy of the project code for this step
CODE="$(mktemp -d /home/hadoop/code.XXXXXX)"
aws s3 cp "$BUCKET/code/" "$CODE/" --recursive --only-show-errors
cd "$CODE"

STAGE="${1:-}"
shift || true
case "$STAGE" in
  copy)
    # Downloads run inside AWS, so this is much faster than from Jojie
    python3 scripts/copy_to_s3.py --workers 8 --bucket "${BUCKET#s3://}"
    ;;
  pipeline)
    # pandas (and pyarrow, for speed) are only needed on the driver, for
    # the small result tables
    if ! python3 -c "import pandas, pyarrow" 2>/dev/null; then
      python3 -m pip install --user --quiet pandas pyarrow || {
        sudo dnf install -y -q python3-pip
        python3 -m pip install --user --quiet pandas pyarrow
      }
    fi
    spark-submit --deploy-mode client --driver-memory 8g \
      scripts/run_pipeline.py \
      --input "$BUCKET/raw/match_player/" \
      --assets "$BUCKET/assets" \
      --output "$BUCKET/results/full" \
      --hero-threads 6 "$@"
    ;;
  *)
    echo "usage: emr_step.sh s3://BUCKET copy|pipeline [pipeline options]" >&2
    exit 2
    ;;
esac
