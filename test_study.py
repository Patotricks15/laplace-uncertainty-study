import unittest

import numpy as np
import torch
from scipy.special import expit
from sklearn.linear_model import LogisticRegression

from common import binary_metrics, ece_binary
from study import laplace_draws


class ResearchPrimitiveTests(unittest.TestCase):
    def test_laplace_objective_and_draws(self):
            x = np.array([[1., -2.], [1., -1.], [1., 1.], [1., 2.]])
            y = np.array([0, 0, 1, 1])
            theta, samples = laplace_draws(x, y, 20, 1)
            np.testing.assert_allclose(x.T @ (expit(x @ theta) - y) + theta, 0, atol=1e-3)
            self.assertEqual(samples.shape, (20, 2))
            expected = LogisticRegression(C=1., fit_intercept=False, max_iter=2000).fit(x, y).coef_[0]
            np.testing.assert_allclose(theta, expected)


if __name__ == "__main__":
    unittest.main()
