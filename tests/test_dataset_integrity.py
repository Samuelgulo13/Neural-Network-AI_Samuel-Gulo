import os
import re
import zipfile
import unittest

DATASET_DIR = r"d:\PC Parts"
ZIP_PATH = r"d:\PC Parts AI\PC_Parts.zip"

EXPECTED_COUNTS = {
    "cables": 298,
    "case": 282,
    "cpu": 142,
    "gpu": 156,
    "hdd": 262,
    "headset": 264,
    "keyboard": 268,
    "microphone": 214,
    "monitor": 256,
    "motherboard": 241,
    "mouse": 210,
    "ram": 226,
    "speakers": 296,
    "webcam": 164,
}


class TestDatasetIntegrity(unittest.TestCase):
    def test_root_contains_only_14_category_folders(self):
        self.assertTrue(os.path.isdir(DATASET_DIR), f"Missing dataset dir: {DATASET_DIR}")
        entries = os.listdir(DATASET_DIR)
        dirs = sorted([e for e in entries if os.path.isdir(os.path.join(DATASET_DIR, e))])
        files = [e for e in entries if not os.path.isdir(os.path.join(DATASET_DIR, e))]
        self.assertEqual(files, [], f"Unexpected extra files in dataset root: {files}")
        self.assertEqual(dirs, sorted(EXPECTED_COUNTS.keys()))

    def test_sequential_filenames_and_valid_jpeg_headers(self):
        total = 0
        for cat, expected_count in sorted(EXPECTED_COUNTS.items()):
            cat_dir = os.path.join(DATASET_DIR, cat)
            items = sorted(os.listdir(cat_dir))
            self.assertEqual(
                len(items),
                expected_count,
                f"Count mismatch for {cat}: got {len(items)}, expected {expected_count}",
            )
            expected_names = [f"{cat}_{i:03d}.jpg" for i in range(1, expected_count + 1)]
            self.assertEqual(
                items,
                expected_names,
                f"Sequential naming mismatch in {cat}. Sample actual: {items[:5]}",
            )
            for fn in items:
                fp = os.path.join(cat_dir, fn)
                self.assertGreater(os.path.getsize(fp), 100, f"File too small: {fp}")
                with open(fp, "rb") as f:
                    sig = f.read(3)
                self.assertEqual(sig, b"\xff\xd8\xff", f"Invalid JPEG header in {fp}")
                total += 1
        self.assertEqual(total, 3279)

    def test_zip_archive_matches_exact_structure(self):
        self.assertTrue(os.path.isfile(ZIP_PATH), f"Missing ZIP archive: {ZIP_PATH}")
        with zipfile.ZipFile(ZIP_PATH, "r") as zf:
            names = [i.filename for i in zf.infolist() if not i.is_dir()]
        self.assertEqual(len(names), 3279)
        for cat, expected_count in EXPECTED_COUNTS.items():
            expected_first = f"PC Parts/{cat}/{cat}_001.jpg"
            expected_last = f"PC Parts/{cat}/{cat}_{expected_count:03d}.jpg"
            self.assertIn(expected_first, names)
            self.assertIn(expected_last, names)


if __name__ == "__main__":
    unittest.main(verbosity=2)
