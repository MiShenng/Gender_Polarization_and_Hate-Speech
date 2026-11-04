import unittest

import numpy as np
import pandas as pd

from hostility.ica2027_weighted_only import grouped_rates, odds_contrast


class WeightedAnalysisTest(unittest.TestCase):
    def test_grouped_rates_use_comment_counts_and_partition_targets(self):
        sample = pd.DataFrame({
            "content_context": [1, 1], "n_det": [10, 90], "n_incivil": [5, 9],
            "n_women_any": [2, 3], "n_men_any": [1, 2],
            "n_nongender": [2, 4], "n_women_only": [2, 3],
            "n_men_only": [1, 2], "n_both_gender": [0, 0], "n_target_u": [0, 0],
        })
        row = grouped_rates(sample, "content_context").iloc[0]
        self.assertEqual(row.n_determinate, 100)
        self.assertEqual(row.n_incivil, 14)
        self.assertAlmostEqual(row.incivil_rate, 14)
        self.assertAlmostEqual(row.women_rate, 5)
        self.assertAlmostEqual(row.non_gender_share, 100 * 6 / 14)

    def test_odds_contrast_combines_reference_and_interaction(self):
        result = odds_contrast(np.array([0., .2, .3]), np.diag([.1, .04, .09]),
                               ["Intercept", "anger", "anger_x_context_2"],
                               ["anger", "anger_x_context_2"])
        self.assertAlmostEqual(result["log_or"], .5)
        self.assertAlmostEqual(result["OR"], np.exp(.5))
        self.assertLess(result["OR_ci95_low"], result["OR"])


if __name__ == "__main__":
    unittest.main()
