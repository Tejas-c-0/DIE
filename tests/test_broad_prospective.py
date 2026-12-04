import numpy as np
import unittest

from broad_prospective import (
    BANK,
    CONDITIONS,
    PROBE,
    corrupt,
    forecast,
    source_profiles,
)


class BroadProspectiveTests(unittest.TestCase):
    def test_frozen_probe_and_condition_count(self):
        self.assertEqual(PROBE, ("median", 0.1))
        self.assertEqual(len(CONDITIONS), 9)
        self.assertEqual(CONDITIONS.count(PROBE), 1)

    def test_offset_preserves_pool_ranking_and_is_constant_shift(self):
        source = source_profiles("logistic")
        probe_drop = 7.25
        result = forecast(source, probe_drop)
        pooled = result["pool"]
        offset = result["offset"]
        np.testing.assert_allclose(
            offset - pooled,
            probe_drop - source[PROBE].to_numpy().mean(),
        )
        self.assertEqual(np.argmax(offset), np.argmax(pooled))

    def test_probe_and_score_masks_are_seeded_independently(self):
        train_x = np.arange(20, dtype=float).reshape(10, 2)
        eval_x = np.arange(12, dtype=float).reshape(6, 2)
        probe = corrupt(
            train_x, eval_x, "median", 0.1,
            np.random.SeedSequence([41001, 46930, 0, 0]),
        )
        score = corrupt(
            train_x, eval_x, "median", 0.1,
            np.random.SeedSequence([42001, 46930, 0, 0]),
        )
        self.assertEqual(probe.shape, eval_x.shape)
        self.assertEqual(score.shape, eval_x.shape)
        self.assertFalse(np.array_equal(probe, score))

    def test_forecast_emits_complete_profiles(self):
        source = source_profiles("logistic")
        result = forecast(source, 3.5)
        self.assertEqual(set(result), {"pool", "offset", "probe_match"})
        for values in result.values():
            self.assertEqual(np.asarray(values).shape, (8,))


if __name__ == "__main__":
    unittest.main()
