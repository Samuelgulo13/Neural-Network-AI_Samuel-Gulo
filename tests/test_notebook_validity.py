import ast
import os
import re
import unittest
import nbformat

NB_PATH = r"d:\PC Parts AI\Training_Klasifikasi_PC_Parts_Colab.ipynb"

EMOJI_RE = re.compile(
    r"[\U00010000-\U0010ffff]|[\u2600-\u27bf]|[\u2300-\u23ff]|[\u2b50-\u2b55]|[\u203c-\u2049]"
)


class TestColabNotebookValidity(unittest.TestCase):
    def test_notebook_exists_and_validates_schema(self):
        self.assertTrue(os.path.isfile(NB_PATH), f"Notebook missing: {NB_PATH}")
        with open(NB_PATH, "r", encoding="utf-8") as f:
            nb = nbformat.read(f, as_version=4)
        nbformat.validate(nb)
        self.assertGreaterEqual(len(nb.cells), 20)

    def test_zero_emojis_in_all_cells(self):
        with open(NB_PATH, "r", encoding="utf-8") as f:
            nb = nbformat.read(f, as_version=4)
        for idx, cell in enumerate(nb.cells):
            found = EMOJI_RE.findall(cell.source)
            self.assertEqual(found, [], f"Emoji found in cell {idx + 1}: {found}")

    def test_all_code_cells_compile_cleanly_as_python(self):
        with open(NB_PATH, "r", encoding="utf-8") as f:
            nb = nbformat.read(f, as_version=4)
        code_cells = [c for c in nb.cells if c.cell_type == "code"]
        self.assertGreaterEqual(len(code_cells), 10)
        for idx, cell in enumerate(code_cells):
            lines = [
                line for line in cell.source.splitlines()
                if not line.lstrip().startswith(("!", "%"))
            ]
            clean_src = "\n".join(lines)
            try:
                ast.parse(clean_src)
            except SyntaxError as exc:
                self.fail(f"SyntaxError in code cell #{idx + 1}: {exc}\nSource:\n{clean_src}")

    def test_required_contracts_and_artifacts_present(self):
        with open(NB_PATH, "r", encoding="utf-8") as f:
            raw = f.read()
        required_tokens = [
            "drive.mount('/content/drive')",
            "EfficientNetV2B0",
            "bukan_komponen",
            "feature_embedding",
            "class_probs",
            "pc_parts_model.keras",
            "pc_parts_model.tflite",
            "class_labels.json",
            "ood_calibration.json",
            "Output_AI_PC_Parts",
            "zero_division=0",
        ]
        for token in required_tokens:
            self.assertIn(token, raw, f"Missing required contract token in notebook: {token}")
        self.assertNotIn("best_model.save(h5_model_path)", raw)


if __name__ == "__main__":
    unittest.main(verbosity=2)
