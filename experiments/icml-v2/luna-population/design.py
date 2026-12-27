"""Live, prompt-by-prompt replay of the matched raw Luna prior."""
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
POP = HERE.parent / "populations"
CALIBRATION = HERE.parent / "initial-trust"
sys.path.insert(0, str(POP))
sys.path.insert(0, str(CALIBRATION))
import compare
import calibration

N = 40
ROUNDS = 585
WEIGHT = .614831
MU25, MU35 = .065252, -.055223


def _inputs(seed):
    if type(seed) is not int or not 0 <= seed < 5:
        raise ValueError("seed must be one of the five zero-based layouts")
    with np.load(POP / "observations.npz") as archive:
        initial, speakers, topics = compare.design(dict(archive), seed, 5)
    uniform = compare.prior(speakers, N, seed)[:, :, 0]
    # Keep the same raw prior threshold and its two fitted values from phase.py.
    prior = np.where(uniform > 1 - 2 * WEIGHT, MU25, MU35)
    return initial.copy(), speakers, topics, prior


class Society:
    """One layout, one draw, and a supplied model response per listener/round."""

    def __init__(self, seed):
        self.seed = seed
        self.views, speakers, topics, prior = _inputs(seed)
        self._speakers = np.tile(speakers, (3, 1))
        self._topics = np.tile(topics, (3, 1))
        self._cue_by_pair = np.where(prior > 0, 25, 35).astype(int)
        self.cues = self._cue_by_pair.copy()
        np.fill_diagonal(self.cues, 0)
        self._seen = np.zeros((N, N), dtype=bool)
        self._history = [[[] for _ in range(N)] for _ in range(N)]
        self._trust = np.full((N, N), -1, dtype=int)
        self._pending = None
        self.t = 0

    def calls(self):
        if self.t >= ROUNDS:
            return []
        out = []
        row = self._speakers[self.t]
        pending = []
        for listener, speaker_ in enumerate(row):
            topic = int(self._topics[self.t, listener])
            speaker = int(speaker_)
            side = 1 if int(self.views[speaker, topic]) >= 50 else -1
            first = not self._seen[listener, speaker]
            cue = int(self._cue_by_pair[listener, speaker]) if first else None
            previous = None if first else int(self._trust[listener, speaker])
            hist = tuple(self._history[listener][speaker])
            prompt = calibration.prompt(self.views[listener].tolist(), listener, speaker,
                                        topic, side, cue if first else "none",
                                        history=hist, trust=previous)
            out.append(dict(seed=int(self.seed), round=int(self.t + 1), listener=int(listener),
                            speaker=speaker, topic=topic, side=int(side),
                            before=int(self.views[listener, topic]), cue=cue,
                            previous_trust=previous, prompt=prompt))
            pending.append((speaker, topic, side, first, cue))
        self._pending = pending
        return out

    def advance(self, answers):
        if self._pending is None:
            raise RuntimeError("calls() must be obtained before advance()")
        if not isinstance(answers, (list, tuple)) or len(answers) != N:
            raise ValueError("answers must contain 40 (view, trust) pairs")
        checked = []
        for answer in answers:
            if not isinstance(answer, (list, tuple)) or len(answer) != 2:
                raise ValueError("each answer must be a (view, trust) pair")
            v, trust = answer
            if type(v) is not int or type(trust) is not int or not (0 <= v <= 100 and 0 <= trust <= 100):
                raise ValueError("view and trust must be integer ratings from 0 through 100")
            checked.append((v, trust))
        # Commit only after the entire response batch passes validation.
        for listener, ((speaker, topic, side, first, cue), (view, trust)) in enumerate(zip(self._pending, checked)):
            self.views[listener, topic] = view
            self._history[listener][speaker].append((topic, side))
            self._trust[listener, speaker] = trust
            if first:
                self._seen[listener, speaker] = True
        self.t += 1
        self._pending = None

    def metrics(self):
        centered = self.views - 50
        pro = (self.views > 50).sum(axis=0).astype(int).tolist()
        con = (self.views < 50).sum(axis=0).astype(int).tolist()
        ties = (self.views == 50).sum(axis=0).astype(int).tolist()
        majority = np.maximum(pro, con)
        products = centered @ centered.T
        nonzero_vectors = (centered != 0).any(axis=1)
        ii, jj = np.triu_indices(N, 1)
        eligible = nonzero_vectors[ii] & nonzero_vectors[jj]
        opposition = float((products[ii[eligible], jj[eligible]] < 0).sum() / max(1, eligible.sum()))
        return dict(seed=int(self.seed), round=int(self.t),
                    mean_majority=float(majority.mean() / N),
                    consensus=int(bool((majority >= 36).all())),
                    unanimous=int(bool((majority == N).all())),
                    mean_sd=float(np.std(self.views, axis=0, ddof=0).mean()),
                    pro=pro, con=con, ties=ties, opposition=opposition)
