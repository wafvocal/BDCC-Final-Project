"""Set up the report notebook: where the results live, and how to show them.

The repository holds code only. The results that the Spark job wrote to S3
are copied to a local folder outside version control, which three
environment variables control:

``REPORT_RESULTS``  local folder of the results (default ``data/results/full``)
``REPORT_ASSETS``   local folder of the hero, item and rank lists
                    (default ``data/assets``)
``REPORT_BUCKET``   S3 bucket to copy them from when the folders are missing,
                    for example ``s3://my-bucket``; without it nothing is
                    downloaded and the folders must already exist
"""
import os
import subprocess
import warnings
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

FIGURES = Path("figures")
REGION = "us-east-1"


@dataclass(frozen=True)
class ReportPaths:
    """Local folders the notebook reads, and the bucket they come from."""

    results: Path
    assets: Path
    bucket: str | None


def report_paths() -> ReportPaths:
    """Read the result and asset folders from the environment."""
    return ReportPaths(
        results=Path(os.environ.get("REPORT_RESULTS", "data/results/full")),
        assets=Path(os.environ.get("REPORT_ASSETS", "data/assets")),
        bucket=os.environ.get("REPORT_BUCKET") or None)


def _sync(source: str, target: Path, *extra: str) -> None:
    """Copy one S3 prefix to a local folder with the AWS CLI."""
    subprocess.run(["aws", "s3", "sync", source, str(target), *extra,
                    "--region", REGION, "--only-show-errors"], check=True)


def fetch_results(paths: ReportPaths) -> None:
    """Copy the results and asset lists from S3 if they are not local yet.

    The per-player archetype assignments are large and stay in S3.
    """
    missing = [p for p in (paths.results / "run_log", paths.assets)
               if not p.exists()]
    if not missing:
        return
    if paths.bucket is None:
        raise FileNotFoundError(
            f"Missing {', '.join(map(str, missing))}. Set REPORT_RESULTS "
            "and REPORT_ASSETS to local copies of the results, or set "
            "REPORT_BUCKET to the S3 bucket to copy them from.")
    if not (paths.results / "run_log").exists():
        _sync(f"{paths.bucket}/results/full", paths.results,
              "--exclude", "assignments/*")
    if not paths.assets.exists():
        _sync(f"{paths.bucket}/assets", paths.assets)


def show(fig: plt.Figure, name: str) -> None:
    """Save a figure under figures/ and display it in the notebook."""
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / f"{name}.png", bbox_inches="tight")
    plt.show()


def number_format(fmt: str):
    """Wrap a format string so it applies to numbers only.

    Missing values show as blanks, and other values (for example dates in
    a column that is otherwise numeric) as plain text.
    """
    def apply(value) -> str:
        """Format one cell value."""
        try:
            missing = bool(pd.isna(value))
        except (TypeError, ValueError):  # array-like cell
            missing = False
        if missing:
            return ""
        number = isinstance(value, (int, float, np.number))
        if number and not isinstance(value, (bool, np.bool_)):
            return fmt.format(value)
        return str(value)
    return apply


def table(frame: pd.DataFrame, formats: dict | None = None) -> None:
    """Display a DataFrame without its index, with optional formats."""
    from IPython.display import display
    formats = {column: number_format(fmt)
               for column, fmt in (formats or {}).items()}
    # escape="html" keeps text such as array<struct<...>> visible
    # A dash marks cells that do not apply (for example a feature group
    # that a model does not contain)
    display(frame.style.hide(axis="index").format(formats, escape="html",
                                                  na_rep="–"))


def quiet() -> None:
    """Hide library notices and widen text columns in displayed tables."""
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", category=UserWarning)
    warnings.filterwarnings("ignore", message="IProgress not found")  # tqdm
    pd.set_option("display.max_colwidth", 80)


def say(lines) -> None:
    """Print summary lines (see ``summaries``), one per line."""
    for line in lines:
        print(line)
