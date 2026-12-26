"""All-biased mixed-field sweep: paper notation D = a + b kappa_r kappa_e.

Uses the project's existing C++ dynamics in the exact agenda span. The
orthogonal component of w is retained when computing all opinion observables.
No mean-field approximation, early stopping, or interpolation of grid points.
"""
import ctypes
from functools import lru_cache
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
from ednna.society import SocietyBatch
from ednna.order_params import measure, overlaps, trust


@lru_cache(maxsize=1)
def kernel():
    fn = ctypes.CDLL(str(ROOT / 'kernel.so')).evolve
    arr = np.ctypeslib.ndpointer(dtype=np.float64, flags='C_CONTIGUOUS')
    ints = np.ctypeslib.ndpointer(dtype=np.int64, flags='C_CONTIGUOUS')
    fn.argtypes = [ctypes.c_int]*3 + [ctypes.c_long] + [arr]*6 + [ints]*3 + [ctypes.c_double]*2 + [ints]
    fn.restype = None
    return fn


class Run:
    def __init__(self, a, b, seed):
        s = self.s = SocietyBatch(40, 30, 5, d=b, f_d=1., seed=seed)
        s.D += a
        self.Q = np.linalg.svd(s.X[:, 0], full_matrices=False)[2].T
        self.w = np.ascontiguousarray(s.w[:, 0] @ self.Q)
        self.null = s.w[:, 0] - self.w @ self.Q.T
        self.C = np.ascontiguousarray(np.tile(np.eye(5), (s.N, 1, 1)))
        self.mu = np.ascontiguousarray(s.mu[:, :, 0]).copy()
        self.V = np.ascontiguousarray(s.V[:, :, 0]).copy()
        self.X = np.ascontiguousarray(s.X[:, 0] @ self.Q)
        self.D = np.ascontiguousarray(s.D[:, :, 0])
        self.counts = np.zeros(3, dtype=np.int64)

    def schedule(self, n):
        s = self.s
        r = s.rng.integers(s.N, size=n)
        e = s.rng.integers(s.N-1, size=n)
        e += e >= r
        return r, e, s.rng.integers(s.P, size=n)

    def evolve(self, n, schedule=None):
        s = self.s
        r, e, p = self.schedule(n) if schedule is None else schedule
        kernel()(s.N, 5, s.P, n, self.w, self.C, self.mu, self.V,
                 self.X, self.D, r, e, p, s.z_floor, s.v_floor, self.counts)

    def sync(self):
        s = self.s
        s.w[:, 0] = self.w @ self.Q.T + self.null
        s.mu[:, :, 0] = self.mu
        s.V[:, :, 0] = self.V

    def metrics(self):
        self.sync()
        s = self.s
        out = {k: float(v[0]) for k, v in measure(s).items()}
        rho, eta = overlaps(s)[0], trust(s)[0]
        off = ~np.eye(s.N, dtype=bool)
        same = (s.kappa[:, None] == s.kappa[None, :]) & off
        other = ~same & off
        out.update(T_mu=float(eta[off].mean()), rho_mean=float(rho[off].mean()),
                   T_in=float(eta[same].mean()), T_out=float(eta[other].mean()),
                   rho_in=float(rho[same].mean()), rho_out=float(rho[other].mean()))
        sig = np.where(self.w @ self.X.T >= 0, 1., -1.)
        out['agenda_consensus'] = float(np.abs(sig.mean(axis=0)).mean())
        out.update(dict(zip(('psd_clips', 'z_floor_hits', 'v_floor_hits'), map(int, self.counts))))
        assert all(np.isfinite(v) for v in out.values())
        return out


