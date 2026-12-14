#!/usr/bin/env python3
"""Download and unpack MovieLens 100K into data/.

    python scripts/download_data.py                  # download from GroupLens
    python scripts/download_data.py --zip ml-100k.zip  # use a zip you already have

The archive is ~5 MB and expands to ~5 MB of text files. It is not committed
to this repo; only the numbers it produces are.

If the download fails with a certificate error, your network is intercepting
TLS (some campus and office proxies do). Download
https://files.grouplens.org/datasets/movielens/ml-100k.zip by hand and pass it
with --zip.
"""
from __future__ import annotations

import argparse
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

URL = "https://files.grouplens.org/datasets/movielens/ml-100k.zip"
DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--zip", type=Path, help="local ml-100k.zip to use instead of downloading")
    parser.add_argument("--force", action="store_true", help="re-extract even if data/ml-100k exists")
    args = parser.parse_args()

    target = DATA_DIR / "ml-100k"
    if target.exists() and not args.force:
        print(f"{target} already exists; nothing to do (use --force to re-extract)")
        return

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    archive = args.zip or DATA_DIR / "ml-100k.zip"

    if args.zip is None:
        print(f"downloading {URL}")
        try:
            urllib.request.urlretrieve(URL, archive)
        except Exception as exc:  # noqa: BLE001 - report and explain, don't traceback
            print(f"download failed: {exc}", file=sys.stderr)
            print(
                "If this is a certificate error, download the zip by hand and re-run with --zip.",
                file=sys.stderr,
            )
            raise SystemExit(1) from exc

    with zipfile.ZipFile(archive) as zf:
        zf.extractall(DATA_DIR)
    print(f"extracted to {target}")
    for name in ("u.data", "u.item", "u.user"):
        size = (target / name).stat().st_size
        print(f"  {name:<8} {size / 1024:>8.1f} KB")

    if args.zip is None:
        shutil.rmtree(archive, ignore_errors=True)


if __name__ == "__main__":
    main()
