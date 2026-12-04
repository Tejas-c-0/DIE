import hashlib
import unittest
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


class BroadArtifactTests(unittest.TestCase):
    def test_forecast_count_and_complete_methods(self):
        frame = pd.read_csv(ROOT / "broad_results" / "forecasts.csv")
        self.assertEqual(len(frame), 336)
        self.assertEqual(set(frame["method"]), {"pool", "offset", "probe_match"})
        self.assertEqual(frame["id"].nunique(), 7)
        self.assertEqual(frame["model"].nunique(), 2)

    def test_forecast_sha256_is_stable(self):
        path = ROOT / "broad_results" / "forecasts.csv"
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        saved = (ROOT / "broad_results" / "forecast_sha256.txt").read_text().strip()
        after = (
            ROOT / "broad_results" / "forecasts_after_score_sha256.txt"
        ).read_text().strip()
        self.assertEqual(digest, saved)
        self.assertEqual(digest, after)

    def test_row_overlap_flag_is_true_everywhere(self):
        for name in ("forecast_timing.csv", "scoring_timing.csv"):
            frame = pd.read_csv(ROOT / "broad_results" / name)
            self.assertTrue(frame["row_overlap_checked"].all())

    def test_panel_has_only_seven_families(self):
        audit = pd.read_csv(ROOT / "broad_preflight" / "eligibility_audit.csv")
        included = audit[audit["status"] == "included"]
        self.assertEqual(included["family"].nunique(), 7)


if __name__ == "__main__":
    unittest.main()
