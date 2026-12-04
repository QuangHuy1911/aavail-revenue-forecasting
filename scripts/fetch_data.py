"""Download official AAVAIL capstone JSON data from a pinned GitHub commit.

Usage:
    python scripts/fetch_data.py
    python scripts/fetch_data.py --force
"""

from __future__ import annotations

import argparse
import io
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

REPO_OWNER = "aavail"
REPO_NAME = "ai-workflow-capstone"
PINNED_COMMIT = "fd6182c4458bccb56024047a1a85f506a90caf98"
ARCHIVE_URL = (
    f"https://github.com/{REPO_OWNER}/{REPO_NAME}/archive/{PINNED_COMMIT}.zip"
)

EXPECTED_COUNTS = {
    "cs-train": 21,
    "cs-production": 5,
}


def count_json_files(directory: Path) -> int:
    if not directory.is_dir():
        return 0
    return sum(1 for p in directory.iterdir() if p.is_file() and p.suffix == ".json")


def verify_data(data_dir: Path) -> bool:
    for subdir, expected in EXPECTED_COUNTS.items():
        actual = count_json_files(data_dir / subdir)
        if actual != expected:
            return False
    return True


def fetch_data(data_dir: Path, force: bool = False) -> None:
    if not force and verify_data(data_dir):
        print(
            f"[OK] Data already verified in {data_dir}: "
            + ", ".join(
                f"{k}={count_json_files(data_dir / k)} files"
                for k in EXPECTED_COUNTS
            )
        )
        return

    print(f"Downloading {ARCHIVE_URL} ...")
    req = urllib.request.Request(
        ARCHIVE_URL, headers={"User-Agent": "aavail-capstone-fetch/1.0"}
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        archive_bytes = resp.read()

    prefix = f"{REPO_NAME}-{PINNED_COMMIT}/"
    data_dir.mkdir(parents=True, exist_ok=True)

    for subdir in EXPECTED_COUNTS:
        target_dir = data_dir / subdir
        if force and target_dir.exists():
            shutil.rmtree(target_dir)
        target_dir.mkdir(parents=True, exist_ok=True)

    extracted = {k: 0 for k in EXPECTED_COUNTS}
    with zipfile.ZipFile(io.BytesIO(archive_bytes)) as zf:
        for member in zf.infolist():
            if member.is_dir():
                continue
            name = member.filename
            if not name.startswith(prefix):
                continue
            rel = name[len(prefix) :]
            parts = Path(rel).parts
            if len(parts) != 2:
                continue
            subdir, fname = parts
            if subdir in EXPECTED_COUNTS and fname.endswith(".json"):
                dest = data_dir / subdir / fname
                with zf.open(member) as src, open(dest, "wb") as dst:
                    shutil.copyfileobj(src, dst)
                extracted[subdir] += 1

    errors = []
    for subdir, expected in EXPECTED_COUNTS.items():
        actual = count_json_files(data_dir / subdir)
        print(f"  {subdir}: {actual} JSON files (expected {expected})")
        if actual != expected:
            errors.append(f"{subdir}: expected {expected}, found {actual}")

    if errors:
        raise RuntimeError("Data verification failed: " + "; ".join(errors))

    print(f"[OK] Successfully fetched and verified data at commit {PINNED_COMMIT}.")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Fetch official AAVAIL capstone datasets from pinned commit."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "data",
        help="Target data directory (default: <repo>/data).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download and overwrite existing data files.",
    )
    args = parser.parse_args()

    try:
        fetch_data(args.data_dir, force=args.force)
    except Exception as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
