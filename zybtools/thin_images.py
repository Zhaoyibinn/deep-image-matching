#!/usr/bin/env python3
"""Delete images so only every Nth remains after numeric sorting."""
from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Iterable, List


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Keep every Nth image file and delete the rest.")
    parser.add_argument(
        "directory",
        type=Path,
        nargs="?",
        default=Path("data_test/tum/tum_pioneer_360_less/images"),
        help="Directory containing the images (default: data_test/tum_room_less/images)",
    )
    parser.add_argument(
        "--step",
        type=int,
        default=10,
        help="Keep every STEP-th image after sorting (default: 7)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show which files would be removed without deleting them.",
    )
    return parser.parse_args()


def sort_key(path: Path):
    match = re.search(r"(\d+)", path.stem)
    if match:
        return int(match.group(1))
    return path.name


def select_files(files: Iterable[Path], step: int) -> List[Path]:
    keep = []
    for idx, path in enumerate(sorted(files, key=sort_key)):
        if idx % step == 0:
            keep.append(path)
    return keep


def main() -> None:
    args = parse_args()
    directory: Path = args.directory
    step: int = args.step

    if step <= 0:
        raise ValueError("step must be a positive integer")

    if not directory.is_dir():
        raise FileNotFoundError(f"Directory not found: {directory}")

    files = [p for p in directory.iterdir() if p.is_file()]
    if not files:
        print(f"No files found in {directory}")
        return

    keep = set(select_files(files, step))
    remove = [p for p in files if p not in keep]

    print(f"Total files: {len(files)}")
    print(f"Keeping {len(keep)} files, deleting {len(remove)} files (step={step}).")

    if args.dry_run:
        for path in sorted(remove, key=sort_key):
            print(f"DRY-RUN delete: {path}")
        return

    for path in remove:
        path.unlink()
    print("Deletion complete.")


if __name__ == "__main__":
    main()
