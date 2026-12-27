import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "populations"))
import compare
from design import N, ROUNDS, Society


@pytest.mark.parametrize("seed", range(5))
def test_first_contact_cues_match_phase_prior(seed):
    society = Society(seed)
    calls = society.calls()
    assert len(calls) == N
    with np.load(HERE.parent / "populations" / "observations.npz") as z:
        _, speakers, _ = compare.design(dict(z), seed, 5)
    uniform = compare.prior(speakers, N, seed)[:, :, 0]
    expected = np.where(uniform > 1 - 2 * .614831, 25, 35)
    for call in calls:
        i, j = call["listener"], call["speaker"]
        assert call["cue"] == int(expected[i, j])
        assert call["previous_trust"] is None
        assert call["side"] == (1 if society.views[j, call["topic"]] >= 50 else -1)


def test_layout_is_repeated_three_verbatim_cycles_and_tie_is_positive():
    society = Society(0)
    first = []
    for _ in range(195):
        calls = society.calls()
        first.append([(c["speaker"], c["topic"]) for c in calls])
        society.advance([(50, 61)] * N)
    for _ in range(390):
        calls = society.calls()
        assert [(c["speaker"], c["topic"]) for c in calls] == first[society.t % 195]
        assert all(c["side"] == 1 for c in calls)
        society.advance([(50, 61)] * N)
    assert society.t == ROUNDS
    assert society.calls() == []


def test_later_encounter_has_full_history_and_latest_trust():
    society = Society(0)
    first = society.calls()
    pair = (first[0]["listener"], first[0]["speaker"])
    for _ in range(195):
        society.advance([(50, 61)] * N)
        calls = society.calls()
        match = calls[pair[0]]
        if match["speaker"] == pair[1]:
            assert match["cue"] is None
            assert match["previous_trust"] == 61
            assert "After your last exchange" in match["prompt"]
            break
    else:
        pytest.fail("pair was not encountered again")


def test_advance_rejects_batch_atomically():
    society = Society(0)
    society.calls()
    before = society.views.copy()
    with pytest.raises(ValueError):
        society.advance([(20, 30)] * 39 + [(101, 40)])
    assert society.t == 0
    np.testing.assert_array_equal(society.views, before)


def test_full_585_rounds_with_synthetic_responses():
    society = Society(4)
    for _ in range(ROUNDS):
        calls = society.calls()
        assert len(calls) == N
        society.advance([(c["before"], 50) for c in calls])
    metrics = society.metrics()
    assert metrics["round"] == ROUNDS
    assert 0 <= metrics["mean_majority"] <= 1
    assert metrics["consensus"] in (0, 1)
    assert metrics["unanimous"] in (0, 1)
    assert all(x >= 0 for x in metrics["pro"] + metrics["con"] + metrics["ties"])
    assert isinstance(metrics["opposition"], float)
