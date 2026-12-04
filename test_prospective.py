import json
import unittest

import numpy as np

from prospective import (
    PROBE,
    ROOT,
    condition_seed,
    corrupt,
    source_profiles,
    split_dataset,
)
from one_probe import forecast


class ProspectiveTests(unittest.TestCase):
    def test_partition_row_ids_are_disjoint(self):
        labels = np.repeat([0, 1], 50)
        dataset = {
            "id": 123,
            "x": np.arange(200, dtype=float).reshape(100, 2),
            "y": labels,
            "original_rows": np.arange(100),
        }
        split = split_dataset(dataset)
        self.assertTrue(split["row_overlap_checked"])
        self.assertEqual(len(split["train_rows"]), 60)
        self.assertEqual(len(split["probe_rows"]), 20)
        self.assertEqual(len(split["score_rows"]), 20)
        self.assertEqual(
            np.intersect1d(split["train_rows"], split["score_rows"]).size, 0
        )

    def test_probe_and_scoring_masks_are_independently_seeded(self):
        train = np.arange(60, dtype=float).reshape(20, 3)
        evaluation = np.full((20, 3), 1000.0)
        probe_mask = corrupt(
            train, evaluation, "median", 0.1,
            condition_seed(41001, 78, "logistic", 0),
        )
        scoring_mask = corrupt(
            train, evaluation, "median", 0.1,
            condition_seed(42001, 78, "logistic", 0),
        )
        self.assertFalse(np.array_equal(probe_mask, scoring_mask))

    def test_published_rules_return_eight_nonprobe_forecasts(self):
        bank = json.loads(
            (ROOT / "replication" / "source_bank.json").read_text(encoding="utf-8")
        )
        source = source_profiles(bank, "logistic")
        predictions = forecast(source, 2.5)
        conditions = [(row["family"], row["rate"]) for row in bank["conditions"]]
        self.assertEqual(conditions.count(PROBE), 1)
        for method in ("pool", "offset", "probe_match"):
            self.assertEqual(len(predictions[method]), 8)


if __name__ == "__main__":
    unittest.main()
