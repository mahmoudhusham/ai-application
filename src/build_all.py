"""One command rebuilds all data, from the raw files in the repo to features v2.

    python src/build_all.py              rebuild from the committed raw files
    python src/build_all.py --download   download fresh raw data first

Each step is a separate script; the build stops at the first one that fails.
"""
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DOWNLOAD = [
    ("download daily prices", "src/download.py"),
    ("download hourly prices", "src/download_hourly.py"),
    ("fetch economic calendar", "src/fetch_calendar.py"),
]
BUILD = [
    ("clean daily prices      -> prices.parquet", "src/clean.py"),
    ("clean hourly prices     -> prices_hourly.parquet", "src/clean_hourly.py"),
    ("features v1             -> features_v1.parquet", "src/features.py"),
    ("event calendar          -> events.csv", "src/events.py"),
    ("features v2 + hourly    -> features_v2.parquet", "src/features_v2.py"),
    ("validation tables       -> reports/validation_v2/", "src/validate.py"),
]


def run(name, script):
    start = time.time()
    result = subprocess.run([sys.executable, script], cwd=ROOT, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"FAILED  {name}\n{result.stdout}\n{result.stderr}")
        sys.exit(1)
    print(f"ok      {name}  ({time.time() - start:.1f}s)")


if __name__ == "__main__":
    steps = (DOWNLOAD if "--download" in sys.argv else []) + BUILD
    for name, script in steps:
        run(name, script)
    print("\nAll data rebuilt. Run 'python -m pytest' to check for look-ahead.")
