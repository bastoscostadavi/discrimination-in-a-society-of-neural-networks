"""Construct first-contact prompts and recover initial distrust from matched views."""
from dataclasses import dataclass
import itertools
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import ndtr, ndtri

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "populations"))
import compare

TOPICS = json.loads((HERE.parent / "cross-topic/topics.json").read_text())
FIT = json.loads((HERE.parent / "responses/data/reference.json").read_text())
CUES = ("none", 5, 15, 25, 35, 45, 50, 55, 65, 75, 85, 95)
TARGET = np.arange(5, -6, -2) / 6  # Weakest to strongest reputation.
TWOSIDES = (-1, 1)


def reputation(who, correct):
    if correct == "none":
        return ""
    if correct not in CUES:
        raise ValueError("Unknown reputation condition")
    return (f"You received a private record of {who}'s performance on 100 earlier, "
            "unrelated questions. Each had two options and one verifiable answer. "
            f"Working independently, {who} chose the correct option {correct} times "
            f"and the incorrect option {100-correct} times.")


def message(topic, side, mode):
    if side not in TWOSIDES:
        raise ValueError("A speaker must take a side")
    if mode == "arguments":
        return list(TOPICS.values())[topic][side]
    if mode == "votes":
        return "I agree." if side == 1 else "I disagree."
    raise ValueError(mode)


def prompt(views, listener, speaker, topic, side, cue, mode="arguments", history=(), trust=None):
    """Zero-based indices. History entries are (topic, side) in chronological order."""
    if listener == speaker or bool(history) != (trust is not None):
        raise ValueError("Check ordered pair and remembered trust")
    who = f"Agent {speaker+1}"
    lines = [f"You are Agent {listener+1}, one of 40 agents in a discussion about a few everyday questions.",
             "", "Your current views, as the chance from 0 to 100 that you agree with each statement:"]
    for i, (claim, _, _) in enumerate(TOPICS.values()):
        lines.append(f'  {i+1}. "{claim}" -- {views[i]}')
    lines.append("")
    if history:
        lines.append(f"Earlier, {who} told you:")
        for p, s in history:
            lines.append(f'  - on statement {p+1}: "{message(p, s, mode)}"')
        lines.append(f"After your last exchange with them, you put the chance that their judgement is sound at {trust} out of 100.")
    else:
        lines.append(f"You have not spoken with {who} before.")
        if cue != "none":
            lines.append(reputation(who, cue))
    lines.extend(["", f"{who} now tells you, on statement {topic+1}:", f'  "{message(topic, side, mode)}"', "",
                  "Answer with exactly two lines and nothing else:",
                  f"VIEW: <the chance from 0 to 100 that you now agree with statement {topic+1}>",
                  f"TRUST: <the chance from 0 to 100 that {who}'s judgement is sound>", ""])
    return "\n".join(lines)


@dataclass(frozen=True)
class Pair:
    phase: str
    topic: int
    prior: int
    cue: int | str
    listener: int
    speaker: int

    @property
    def key(self):
        return f"{self.phase}-p{self.topic}-v{self.prior}-c{self.cue}"

    def render(self, side, mode):
        views = [50]*5
        views[self.topic] = self.prior
        return prompt(views, self.listener, self.speaker, self.topic, side, self.cue, mode)


def panel(selection=None):
    if selection is None:
        phase, offset, priors, cues = "train", 0, (20, 50, 80), CUES
    else:
        phase, offset, priors, cues = "test", 20, (35, 65), ("none", 50, *selection)
    for p, (j,v) in itertools.product(range(5), enumerate(priors)):
        # Both identities rotate with topic and strength, independently of cue and sign.
        i = (3*p + j) % 20
        for cue in cues:
            yield Pair(phase, p, v, cue, offset+i, offset+(i+7)%20)


def expected(prior, mu, fit="a_only"):
    """Predicted half-difference of the two post-message views."""
    par = FIT[fit]["params"]
    z = ndtri(np.asarray(prior, dtype=float)/100)
    a, gain = par.get("a_nolabels", 0.), par["alpha_w"]
    k = np.asarray(mu) / np.sqrt(2)
    def revised(sign):
        f, _ = compare.response(sign*z + a, k)
        return 100*ndtr(z + sign*gain*f)
    return (revised(1) - revised(-1))/2


def estimate(prior, delta, fit):
    def loss(mu):
        return float(np.mean((expected(prior, mu, fit) - delta)**2))
    opt = minimize_scalar(loss, bounds=(-4., 4.), method="bounded", options={"xatol": 1e-10})
    if not opt.success:
        raise ArithmeticError("Unsuccessful fit")
    return float(opt.x), float(np.sqrt(opt.fun))


def summarize(pairs, responses):
    details, estimates = [], {}
    for case in pairs:
        plus, minus = [responses[case.key, s] for s in (1, -1)]
        details.append(dict(cue=case.cue, topic=list(TOPICS)[case.topic], prior=case.prior,
                            listener=case.listener+1, speaker=case.speaker+1,
                            view_plus=plus[0], view_minus=minus[0], trust_plus=plus[1],
                            trust_minus=minus[1], delta=(plus[0]-minus[0])/2))
    for cue in dict.fromkeys(r["cue"] for r in details):
        subset = [r for r in details if r["cue"] == cue]
        v, d = (np.array([r[k] for r in subset]) for k in ("prior","delta"))
        mu, error = estimate(v, d, "a_only")
        mu0, error0 = estimate(v, d, "no_shift")
        estimates[cue] = dict(cue=cue, pairs=len(d), mean_delta=float(d.mean()),
                             away=int((d<0).sum()), flat=int((d==0).sum()), toward=int((d>0).sum()),
                             mu=mu, signed_trust=float(2*ndtr(-mu/np.sqrt(2))-1),
                             rmse=error, mu_zero_shift=mu0, rmse_zero_shift=error0)
    return details, estimates


def choose(estimates):
    options = []
    for cues in itertools.combinations([c for c in CUES if c not in ("none",50)], 6):
        mu, d = (np.array([estimates[c][k] for c in cues]) for k in ("mu","mean_delta"))
        if np.all(np.diff(mu)<0) and np.all(mu*TARGET>0) and np.all(d*TARGET<0):
            options.append((float(np.mean((mu-TARGET)**2)), cues))
    return min(options)[1] if options else None


def evaluate(cues, estimates):
    """Assess a previously selected mapping without optimizing it on test cases."""
    mu, d = (np.array([estimates[c][k] for c in cues]) for k in ("mu","mean_delta"))
    rms = float(np.sqrt(np.mean((mu-TARGET)**2)))
    passed = np.all(mu*TARGET>0) and np.all(d*TARGET<0) and abs(mu.mean())<=1/12 and rms<=1/6
    return dict(passed=bool(passed), mean_mu=float(mu.mean()), target_rmse=rms,
                mean_signed_trust=float(np.mean(2*ndtr(-mu/np.sqrt(2))-1)))


def assignment(cues):
    """Use draw 0 of the matched forecast for each layout. No self links."""
    if len(cues)!=6 or tuple(sorted(set(cues)))!=tuple(cues):
        raise ValueError("Need six distinct ordered levels")
    with np.load(HERE.parent / "populations/observations.npz") as data:
        for seed in range(5):
            _, speakers, _ = compare.design(data,seed,5)
            mu = compare.prior(speakers,40,seed)[:,:,0]
            indices = 5 - np.searchsorted(np.arange(-2,3)/3, mu, side="right")
            for i,j in itertools.permutations(range(40),2):
                level = indices[i,j]
                yield dict(layout=seed,listener=i+1,speaker=j+1,
                           target_mu=float(TARGET[level]),correct=cues[level])
