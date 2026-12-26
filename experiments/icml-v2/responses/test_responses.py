"""Small regression and independence checks on the shipped archive."""

import json
import unittest
from dataclasses import replace

import numpy as np
from scipy.special import ndtr

import run


class ReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        inputs = run.load_inputs()
        params = json.loads(inputs["reference.json"])["a_only"]["params"]
        a = params.pop("a_nolabels")
        cls.shared = run.Rule(a, a, **params)
        cls.frozen = replace(cls.shared, alpha_mu=0.)
        cls.initial, cls.d = run.populations(inputs)
        cls.schedule = {key: cls.d[key] for key in ("receiver", "speaker", "issue")}

    def test_direction_and_boundary(self):
        u0 = 100 * ndtr(-self.shared.a_mu)
        self.assertAlmostEqual(u0, 21.41907344)
        k = self.shared.h0
        self.assertAlmostEqual(self.shared.trust(u0, k), k)
        self.assertLess(self.shared.trust(35., k), k)
        self.assertGreater(self.shared.trust(15., k), k)
        self.assertAlmostEqual(self.frozen.trust(35., k), k)
        self.assertGreater(self.shared.predict(35., self.shared.trust(35., k)),
                           self.shared.predict(35., k))

    def test_contact_history(self):
        masks = run.sample_masks(self.d)
        self.assertEqual(masks["first"].sum(), 7800)
        self.assertEqual(masks["repeat"].sum(), 31200)
        self.assertEqual(masks["first_opposed"].sum(), 1877)
        np.testing.assert_array_equal(masks["repeat_opposed"].sum((1, 2)), [0, 11, 80, 6, 10])
        self.assertEqual(masks["second_other_issue"].sum(), 6269)
        self.assertEqual(masks["second_other_issue_opposed"].sum(), 63)

    def test_replay(self):
        y, actual = run.simulate(self.initial, self.schedule, self.shared, observed=self.d)
        z, _ = run.simulate(self.initial, self.schedule, self.frozen, observed=self.d)
        np.testing.assert_array_equal(y[:, :39], z[:, :39])
        self.assertAlmostEqual(run.rmse(y - self.d["after"]), 4.55047471)
        self.assertAlmostEqual(run.rmse(z - self.d["after"]), 4.26243678)
        for i in range(5):
            self.assertLess(run.rmse(z[i, 39:] - self.d["after"][i, 39:]),
                            run.rmse(y[i, 39:] - self.d["after"][i, 39:]))
        self.assertEqual((actual[:, -1, :, 0] > actual[:, -1, :, 1]).sum(), 23)

    def test_forecast_uses_schedule_only(self):
        y, votes = run.simulate(self.initial, self.schedule, self.shared)
        z, frozen = run.simulate(self.initial, self.schedule, self.frozen)
        np.testing.assert_array_equal(y[:, :39], z[:, :39])
        np.testing.assert_array_equal(votes[:, :39], frozen[:, :39])
        self.assertFalse(np.array_equal(y[:, 39:], z[:, 39:]))
        self.assertEqual((votes[:, -1].max(-1).min(-1) >= 36).sum(), 4)
        self.assertEqual((frozen[:, -1].max(-1).min(-1) >= 36).sum(), 5)

    def test_simultaneous_exchange_and_ties(self):
        # Receivers 0 and 1 swap sides. Receiver 2 hears the undecided receiver 3.
        schedule = {"receiver": np.arange(40)[None, None, :],
                    "speaker": (np.arange(40) ^ 1)[None, None, :],
                    "issue": np.zeros((1, 1, 40), int)}
        initial = np.full((1, 40, 5), 50.)
        initial[0, 0, 0], initial[0, 1, 0] = 10., 90.
        y, votes = run.simulate(initial, schedule, run.Rule(rate=1.))
        np.testing.assert_array_equal(y[0, 0, :3], [100, 0, 100])
        np.testing.assert_array_equal(votes[0, 0, 1], [0, 0])


if __name__ == "__main__":
    unittest.main()
