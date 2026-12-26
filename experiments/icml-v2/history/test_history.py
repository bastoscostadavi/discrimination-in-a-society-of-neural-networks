"""Check matches, the permutation expectation and support counts."""

import itertools
import unittest

import numpy as np
from scipy.special import ndtr

import history as h


class HistoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        inputs = h.scalar.load_inputs()
        cls.rule = h.shared_rule(inputs)
        initial, d = h.scalar.populations(inputs)
        cls.obs, _, _ = h.replay(initial, d, d["after"][:, :h.STEPS])

    def test_permutation_marginals(self):
        u = np.array([33, 35, 38, 39])
        y = np.array([52, 45, 58, 66])
        k = self.rule.trust(np.array([15, 25, 35, 65]), self.rule.h0)
        full, swapped = h.permute_loss(self.rule, u, y, k)
        all_losses, swapped_losses = [], []
        for perm in itertools.permutations(range(len(k))):
            loss = (self.rule.predict(u, k[list(perm)])-y)**2
            all_losses.append(loss)
            if all(i != j for i, j in enumerate(perm)):
                swapped_losses.append(loss)
        np.testing.assert_allclose(full, np.mean(all_losses, axis=0))
        np.testing.assert_allclose(swapped, np.mean(swapped_losses, axis=0))

    def test_singletons_do_not_borrow(self):
        d = self.obs
        unique = [np.arange(len(d["u1"]))]
        losses, swapped, sizes, varies, crosses, _ = h.shuffle(d, self.rule, unique)
        actual = self.rule.predict(d["u2"], self.rule.trust(d["u1"], self.rule.h0))
        np.testing.assert_allclose(losses, (actual-d["y2"])**2)
        np.testing.assert_array_equal(losses, swapped)
        self.assertTrue(np.all(sizes==1))
        self.assertFalse(np.any(varies | crosses))

    def test_same_samples_as_archived_replay(self):
        d = self.obs
        self.assertTrue(np.all(d["issue1"] != d["issue2"]))
        self.assertEqual(len(d["u2"]), 6269)
        threshold = 100 * ndtr(-self.rule.a_mu)
        opposed = d["u2"] < 50
        cells = np.digitize(d["u1"][opposed], [threshold, 50])
        np.testing.assert_array_equal(np.bincount(cells), [3, 12, 48])
        self.assertEqual(np.count_nonzero(d["u2"] == 35), 2)
        self.assertFalse(np.any((d["u2"] == 35) & np.isin(d["u1"], [15,35,65])))
        for row in itertools.islice(h.score(d, self.rule), 4):
            if row["pool"] == "full":
                if row["sample"] == "all":
                    self.assertAlmostEqual(row["actual"], 4.50900467)
                    self.assertAlmostEqual(row["frozen"], 3.78150838)
                else:
                    self.assertEqual(row["both_signs"], 8)
                    self.assertEqual(row["singletons"], 11)


if __name__ == "__main__":
    unittest.main()
