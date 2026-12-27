"""Offline synthetic regression checks for B. No snapshot or newspaper text required."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

import b_text_factors as b


class TestTextFactors(unittest.TestCase):
    def test_vocabulary(self):
        texts = ["not $3.50 10% <ABC> don't"] * 3 + ["rare"]
        vec = b.vectorizer().fit(texts)
        self.assertTrue({"not", "$3.50", "10%", "<abc>", "don't", "not $3.50"} <= set(vec.vocabulary_))
        self.assertEqual(vec.transform(["rare unseen"]).nnz, 0)

    def test_train_only(self):
        x = np.random.default_rng(7).normal(size=(100, 80))
        fit = np.arange(100) < 80
        coords, state = b.project(x, fit)
        x[~fit] *= -100
        other, changed = b.project(x, fit)
        for key in state:
            np.testing.assert_equal(state[key], changed[key])
        np.testing.assert_equal(coords[fit], other[fit])
        self.assertAlmostEqual(b.rms(coords[fit]), 1)

    def test_alignment(self):
        ids = pd.Index(["a", "b", "c"])
        for bad in [ids[::-1], ids[:-1], ids.take([1, 1, 2])]:
            with self.assertRaises(ValueError):
                b._check_alignment(ids, bad)

    def test_selection(self):
        grid = pd.DataFrame(dict(k=[24, 12, 12, 12], penalty=[.02, .05, .1, .02],
                                 median=[2, 3, 6, 7], coverage=[1, .8, 1, 1],
                                 error=[.5, .502, .504, .39]))
        self.assertEqual(b.choose(grid), (2, False))
        self.assertEqual(b.choose(grid.assign(coverage=.79)), (3, True))

    def test_matching(self):
        d = np.eye(3)
        other = d[[2, 0, 1]] * [[-1], [1], [-1]]
        idx, signs, sim = b.match(d, other)
        np.testing.assert_allclose(other[idx] * signs[:, None], d)
        np.testing.assert_allclose(sim, 1)

    def test_guard(self):
        with TemporaryDirectory() as tmp, self.assertRaises(ValueError):
            b.fit_dev(pd.DataFrame({"split": ["fit", "test"]}), ["a", "b"], Path(tmp))

    def test_signed_support(self):
        scores = np.array([-1., 0., -.5, -.8, 1e-7])
        mask = np.ones(5, bool)
        self.assertEqual(b.representative(scores, mask, -1).tolist(), [0, 3, 2])
        self.assertEqual(b.representative(scores, mask, 1).size, 0)


if __name__ == "__main__":
    unittest.main()
