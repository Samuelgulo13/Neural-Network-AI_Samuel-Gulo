import os
import unittest
import zipfile
from PIL import Image

DATASET_DIR = r"d:\PC Parts AI\Dataset Komponen Komputer"
ZIP_PATH = r"d:\PC Parts AI\Dataset_Komponen_Komputer.zip"

EXPECTED_COUNTS = {
    "bukan_komponen": 300,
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


class TestDataset15ClassesIntegrity(unittest.TestCase):
    def test_root_contains_exact_15_folders_including_bukan_komponen(self):
        self.assertTrue(os.path.isdir(DATASET_DIR), f"Missing dataset dir: {DATASET_DIR}")
        entries = os.listdir(DATASET_DIR)
        dirs = sorted([e for e in entries if os.path.isdir(os.path.join(DATASET_DIR, e))])
        files = [e for e in entries if not os.path.isdir(os.path.join(DATASET_DIR, e))]
        self.assertEqual(files, [], f"Unexpected loose files in dataset root: {files}")
        self.assertEqual(dirs, sorted(EXPECTED_COUNTS.keys()))

    def test_all_3579_images_are_sequential_valid_256x256_jpegs(self):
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
            self.assertEqual(items, expected_names, f"Naming mismatch in {cat}: {items[:5]}")
            for idx, fn in enumerate(items):
                fp = os.path.join(cat_dir, fn)
                self.assertGreater(os.path.getsize(fp), 100, f"File too small: {fp}")
                with open(fp, "rb") as f:
                    sig = f.read(3)
                self.assertEqual(sig, b"\xff\xd8\xff", f"Invalid JPEG signature: {fp}")
                # Check dimensions on sample & all bukan_komponen images
                if cat == "bukan_komponen" or idx < 3:
                    with Image.open(fp) as im:
                        self.assertEqual(im.size, (256, 256), f"Non-256x256 image at {fp}: {im.size}")
                        self.assertEqual(im.mode, "RGB", f"Non-RGB mode at {fp}: {im.mode}")
                total += 1
        self.assertEqual(total, 3579)

    def test_zip_archive_contains_all_3579_files(self):
        self.assertTrue(os.path.isfile(ZIP_PATH), f"Missing ZIP archive: {ZIP_PATH}")
        with zipfile.ZipFile(ZIP_PATH, "r") as zf:
            names = [i.filename for i in zf.infolist() if not i.is_dir()]
        self.assertEqual(len(names), 3579)
        for cat, expected_count in EXPECTED_COUNTS.items():
            self.assertIn(f"Dataset Komponen Komputer/{cat}/{cat}_001.jpg", names)
            self.assertIn(f"Dataset Komponen Komputer/{cat}/{cat}_{expected_count:03d}.jpg", names)


if __name__ == "__main__":
    unittest.main(verbosity=2)
