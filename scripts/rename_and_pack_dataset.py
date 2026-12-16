"""
Two-Phase Atomic Sequential Renamer & ZIP Builder for d:\PC Parts.
Renames every image inside the 14 category folders to <category>_001.jpg .. <category>_NNN.jpg
using natural numeric ordering, keeping d:\PC Parts 100% pure (only the 14 image folders),
and writes an upload-ready archive to d:\PC Parts AI\PC_Parts.zip.
"""

import os
import re
import zipfile

DATASET_DIR = r"d:\PC Parts"
ZIP_OUTPUT_PATH = r"d:\PC Parts AI\PC_Parts.zip"

EXPECTED_CATEGORIES = [
    "cables",
    "case",
    "cpu",
    "gpu",
    "hdd",
    "headset",
    "keyboard",
    "microphone",
    "monitor",
    "motherboard",
    "mouse",
    "ram",
    "speakers",
    "webcam",
]


def natural_sort_key(filename: str):
    parts = re.split(r"(\d+)", filename.lower())
    return [int(p) if p.isdigit() else p for p in parts]


def rename_all_categories():
    if not os.path.isdir(DATASET_DIR):
        raise FileNotFoundError(f"Dataset directory not found: {DATASET_DIR}")

    summary = {}
    for cat in EXPECTED_CATEGORIES:
        cat_dir = os.path.join(DATASET_DIR, cat)
        if not os.path.isdir(cat_dir):
            raise FileNotFoundError(f"Category folder missing: {cat_dir}")

        files = [
            f for f in os.listdir(cat_dir)
            if os.path.isfile(os.path.join(cat_dir, f))
        ]
        files_sorted = sorted(files, key=natural_sort_key)

        # Check if already sequentially named
        expected_names = [f"{cat}_{i:03d}.jpg" for i in range(1, len(files_sorted) + 1)]
        if files_sorted == expected_names:
            summary[cat] = len(files_sorted)
            print(f"[SKIP - ALREADY SEQUENTIAL] {cat}: {len(files_sorted)} files")
            continue

        # Phase 1: Rename to unique temporary names to guarantee zero collisions
        tmp_names = []
        for idx, old_name in enumerate(files_sorted, start=1):
            old_path = os.path.join(cat_dir, old_name)
            tmp_name = f"__tmp_rename_{cat}_{idx:04d}.jpg"
            tmp_path = os.path.join(cat_dir, tmp_name)
            os.rename(old_path, tmp_path)
            tmp_names.append(tmp_name)

        # Phase 2: Rename from temporary names to clean sequential names
        for idx, tmp_name in enumerate(tmp_names, start=1):
            tmp_path = os.path.join(cat_dir, tmp_name)
            final_name = f"{cat}_{idx:03d}.jpg"
            final_path = os.path.join(cat_dir, final_name)
            os.rename(tmp_path, final_path)

        summary[cat] = len(tmp_names)
        print(f"[RENAMED] {cat:14s}: {cat}_001.jpg .. {cat}_{len(tmp_names):03d}.jpg ({len(tmp_names)} files)")

    total = sum(summary.values())
    print(f"Total renamed/verified images: {total}")
    return summary


def build_zip_archive():
    os.makedirs(os.path.dirname(ZIP_OUTPUT_PATH), exist_ok=True)
    tmp_zip = ZIP_OUTPUT_PATH + ".tmp"
    if os.path.exists(tmp_zip):
        os.remove(tmp_zip)

    count = 0
    with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for cat in EXPECTED_CATEGORIES:
            cat_dir = os.path.join(DATASET_DIR, cat)
            for fn in sorted(os.listdir(cat_dir)):
                fp = os.path.join(cat_dir, fn)
                if os.path.isfile(fp):
                    arcname = f"PC Parts/{cat}/{fn}"
                    zf.write(fp, arcname)
                    count += 1

    if os.path.exists(ZIP_OUTPUT_PATH):
        os.remove(ZIP_OUTPUT_PATH)
    os.rename(tmp_zip, ZIP_OUTPUT_PATH)
    size_mb = os.path.getsize(ZIP_OUTPUT_PATH) / (1024 * 1024)
    print(f"[ZIP READY] {ZIP_OUTPUT_PATH} ({count} files, {size_mb:.2f} MB)")


if __name__ == "__main__":
    rename_all_categories()
    build_zip_archive()
