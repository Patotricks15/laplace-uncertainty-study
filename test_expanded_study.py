import unittest

import numpy as np

from expanded_study import (binary_subset, risk_coverage, split_subjects,
                            subject_bootstrap_interval)


class ExpandedStudyTests(unittest.TestCase):
    def test_binary_subset_and_subject_splits(self):
        x = np.arange(60).reshape(30, 2)
        y = np.tile([3, 4, 1], 10)
        groups = np.repeat(np.arange(10), 3)
        x, y, groups = binary_subset(x, y, groups)
        self.assertEqual(len(x), 20)
        np.testing.assert_array_equal(y, np.tile([0, 1], 10))
        train, val = split_subjects(y, groups, 7)
        self.assertFalse(set(groups[train]) & set(groups[val]))
        self.assertEqual(len(set(groups[val])), 2)
        train2, val2 = split_subjects(y, groups, 7)
        np.testing.assert_array_equal(train, train2)
        np.testing.assert_array_equal(val, val2)

    def test_paired_bootstrap_resamples_subjects(self):
        y = np.array([0, 1, 0, 1, 1])
        groups = np.array([1, 1, 1, 2, 2])
        p = np.array([.1, .6, .3, .7, .8])
        same = subject_bootstrap_interval(y, p, p, groups, 3, 100)
        self.assertEqual((same["estimate"], same["lower"], same["upper"]), (0., 0., 0.))
        result = subject_bootstrap_interval(y, p, 1 - p, groups, 3, 100)
        reverse = subject_bootstrap_interval(y, 1 - p, p, groups, 3, 100)
        loss_difference = -(y * np.log(p) + (1 - y) * np.log1p(-p))
        loss_difference += y * np.log1p(-p) + (1 - y) * np.log(p)
        rng = np.random.default_rng(3)
        sample = rng.integers(2, size=(100, 2))
        subject_sums = np.array([loss_difference[:3].sum(), loss_difference[3:].sum()])
        subject_counts = np.array([3, 2])
        replicates = subject_sums[sample].sum(axis=1) / subject_counts[sample].sum(axis=1)
        np.testing.assert_allclose([result["lower"], result["upper"]],
                                   np.quantile(replicates, [.025, .975]))
        self.assertAlmostEqual(result["estimate"], -reverse["estimate"])
        self.assertAlmostEqual(result["lower"], -reverse["upper"])
        self.assertAlmostEqual(result["upper"], -reverse["lower"])
        with self.assertRaises(ValueError):
            subject_bootstrap_interval(y, p, p, np.ones(5), 3)

    def test_risk_coverage_retains_least_uncertain(self):
        y = np.array([0, 0, 1, 1, 0, 1, 0, 1, 0, 1])
        p = np.array([.1, .2, .8, .9, .8, .1, .9, .2, .8, .3])
        result = risk_coverage(y, p, np.arange(10))
        self.assertEqual(result[0]["risk"], 0.)
        self.assertEqual(result[3]["risk"], 0.)
        self.assertAlmostEqual(result[-1]["risk"], .6)
        self.assertEqual(result[-1]["coverage"], 1.)


if __name__ == "__main__":
    unittest.main()
