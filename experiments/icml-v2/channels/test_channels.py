"""Numerical checks using independent formulas and common random draws."""
from tempfile import TemporaryDirectory
import unittest

from scipy.special import ndtr
from simulate import (HERE, HAT, OPINION, TRUST, TIMES, SEEDS, N, K, P,
                      compile_kernel, initial, schedule, np, read_votes)
from flow import check, mills


def reference(w, C, mu, V, X, triplets, aw, am):
    """Direct updates in 30 dimensions, avoiding the C++ kernel and span reduction."""
    def score(z, k):
        norm = ndtr(z)*ndtr(-k) + ndtr(-z)*ndtr(k)
        return (ndtr(-k) - ndtr(k)) * np.exp(-z*z/2) / (np.sqrt(2*np.pi)*norm)

    for r, e, p in triplets:
        x = X[p]
        d = C[r] @ x
        g = np.sqrt(1 + d @ x)
        v = V[r,e]
        b = np.sqrt(1 + v)
        s = 1 if w[e] @ x >= 0 else -1
        u = s * (w[r] @ x) / g
        k = mu[r,e] / b
        fw, fm = score(u+aw, k), score(k, u+am)
        w[r] += s * fw * d/g
        C[r] -= fw*(fw+u+aw)*np.outer(d,d)/(g*g)
        mu[r,e] += fm*v/b
        V[r,e] -= fm*(fm+k)*v*v/(b*b)


class Channels(unittest.TestCase):
    def test_reduced(self):
        # Different opinion shifts, a tied start and a minimal odd majority.
        for aw in (-.6, 0., HAT, 1.2):
            for y in ([-.4, -.12, .21, .3], [.2, .1, .5, -.45, -.3]):
                check(np.array(y), aw, .35)
        x = np.linspace(-4., 4., 101)
        self.assertTrue(np.all(np.diff(mills(x)) < 0))

    def test_direct(self):
        rng = np.random.default_rng(SEEDS[0])
        w0 = rng.normal(size=(N, K))
        mu0 = rng.uniform(-1., 1., size=(N, N))
        X = rng.normal(size=(P, K))
        X /= np.linalg.norm(X, axis=1, keepdims=True)
        Q = np.linalg.svd(X, full_matrices=False)[2].T
        w, mu, x, rng = initial(SEEDS[0])
        np.testing.assert_allclose(w, w0 @ Q)
        np.testing.assert_allclose(mu, mu0)
        np.testing.assert_allclose(x, X @ Q)
        r, e, p = [a[:2000] for a in schedule(rng)]
        with TemporaryDirectory(dir=HERE) as directory:
            evolve = compile_kernel(directory)
            for aw, am in ((0., .3), (HAT, 0.), (1.2, HAT), (HAT, HAT)):
                full = w0.copy(), np.tile(np.eye(K), (N, 1, 1)), mu0.copy(), np.ones_like(mu0)
                reference(*full, X, zip(r, e, p), aw, am)
                compact = w.copy(), np.tile(np.eye(P), (N, 1, 1)), mu.copy(), np.ones_like(mu)
                counts = np.zeros(3, dtype=np.int64)
                evolve(N, P, P, len(r), *compact, x, np.full_like(mu, am),
                       r, e, p, 1e-12, 1e-12, counts, aw)
                np.testing.assert_array_equal(counts, 0)
                expect = full[0] @ Q, Q.T @ full[1] @ Q, full[2], full[3]
                for a, b in zip(compact, expect):
                    np.testing.assert_allclose(a, b, atol=1e-11, rtol=0.)

    def test_matched_contrasts(self):
        v = read_votes()
        np.testing.assert_array_equal(v[:, [0, -2]][:, :, [4, -1], -1], read_votes(True)[:, :, :, 0])
        self.assertEqual((OPINION[-2], TRUST[4], TRUST[-1]), (HAT, .3, HAT))
        self.assertEqual((TIMES[1], TIMES[-1]), (10, 500))
        for data in (v[:, [0,-2]][:, :, [4,-1], -1], read_votes(True)[:, :, :, -1]):
            positive = data.sum(axis=-2, dtype=int)
            count = (np.maximum(positive, N-positive).min(axis=-1) >= .9*N).sum(axis=0)
            np.testing.assert_array_equal(count, [[26, 40], [8, 40]])
            self.assertTrue(np.all((positive[:, :, 1] == 0) | (positive[:, :, 1] == N)))
            opposite = positive[:, 0, 1] != positive[:, 1, 1]
            self.assertEqual(opposite.sum(), 32)
            self.assertEqual(opposite.any(axis=-1).sum(), 20)


if __name__ == "__main__":
    unittest.main()
