import runpy
import subprocess
import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "annotation" / "video_coding1.py"


class VideoCodingCliTest(unittest.TestCase):
    def test_default_codebook_points_to_published_v12_file(self):
        values = runpy.run_path(str(SCRIPT))
        self.assertEqual(values["CODEBOOK"], ROOT / "data" / "annotations" / "video_codebook_v1_2.md")
        self.assertTrue(values["CODEBOOK"].is_file())

    def test_config_must_be_supplied_explicitly(self):
        result = subprocess.run([sys.executable, str(SCRIPT)], capture_output=True, text=True)
        self.assertEqual(result.returncode, 2)
        self.assertIn("--config", result.stderr)


if __name__ == "__main__":
    unittest.main()
