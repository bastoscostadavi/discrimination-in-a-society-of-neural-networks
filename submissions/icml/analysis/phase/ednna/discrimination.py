"""Class-dependent contributions to the perceived agreement field.

Case 6 is used throughout the sweeps. Its amplitude d is the paper's b.
The uniform shift a is added separately in dynamics.Run.
"""

from __future__ import annotations

import numpy as np

__all__ = ["CASES", "field_matrix", "N_CASES"]

#: Index of each class in the discrimination matrix.
CLASS_A, CLASS_B = 0, 1

N_CASES = 6

# Unit templates for the six cases, in the corrected convention where +1 is the
# tolerant entry and -1 the intolerant one.  Rows index the receiver's class,
# columns the emitter's class; entry [R, E] shifts the field of a discriminating
# receiver of class R when it hears from an emitter of class E.
#
#   case 1: A favours its own; B is indifferent.
#   case 2: A is hostile to B; no in-group favouritism; B indifferent.
#   case 3: A both favours its own and is hostile to B; B indifferent.
#   case 4: both classes favour their own, neither is hostile.
#   case 5: both classes are hostile to the other, neither favours its own.
#   case 6: both classes favour their own and are hostile to the other.
_TEMPLATES = {
    1: [[+1.0, 0.0], [0.0, 0.0]],
    2: [[0.0, -1.0], [0.0, 0.0]],
    3: [[+1.0, -1.0], [0.0, 0.0]],
    4: [[+1.0, 0.0], [0.0, +1.0]],
    5: [[0.0, -1.0], [-1.0, 0.0]],
    6: [[+1.0, -1.0], [-1.0, +1.0]],
}

# Optional templates indexed by receiver class, emitter class or their product.
# These historical keys are internal to the simulator. The paper uses case 6.
_KAPPA = (+1.0, -1.0)  # index 0 -> class A, index 1 -> class B
_COMPONENTS = {
    "a": [[1.0, 1.0], [1.0, 1.0]],
    "b": [[kr, kr] for kr in _KAPPA],
    "c": [[ke for ke in _KAPPA] for _ in _KAPPA],
    "p": [[kr * ke for ke in _KAPPA] for kr in _KAPPA],
}
_TEMPLATES.update(_COMPONENTS)

CASES = tuple(sorted(_TEMPLATES, key=str))


def field_matrix(d, case=6, literal_draft=False):
    """Return a matrix indexed by receiver and emitter class.

    Positive d raises in-group agreement and lowers out-group agreement
    in case 6. The unused literal_draft switch reverses this convention.
    """
    if case not in _TEMPLATES:
        raise ValueError(f"case must be one of {CASES}, got {case!r}")
    D = np.asarray(_TEMPLATES[case], dtype=float) * float(d)
    return -D if literal_draft else D
