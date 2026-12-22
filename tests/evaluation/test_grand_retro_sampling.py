import numpy as np
import pytest

from matchminer_ai.evaluation.grand_retro.cohort import sample_patients


def test_sample_parts_are_disjoint_blocks_of_one_order():
    patients = np.arange(1000, 2000)
    parts = [sample_patients(patients, 300, seed=7, part=k) for k in range(4)]
    assert [len(p) for p in parts] == [300, 300, 300, 100]
    assert len(np.unique(np.concatenate(parts))) == 1000           # disjoint, and together every patient
    assert np.array_equal(parts[0], sample_patients(patients[::-1], 300, seed=7, part=0))   # input order is irrelevant
    with pytest.raises(ValueError):
        sample_patients(patients, 300, seed=7, part=4)


def test_without_a_part_the_sample_is_unchanged():
    patients = np.arange(50)
    expected = np.sort(np.random.default_rng(3).choice(patients, size=10, replace=False))
    assert np.array_equal(sample_patients(patients, 10, seed=3), expected)
    assert np.array_equal(sample_patients(patients, None, seed=3), patients)
