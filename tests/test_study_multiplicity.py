import numpy as np
import pytest

from deid_battery.study_multiplicity import bh, joint_limits


def test_bh_order_ties_and_bounds():
    np.testing.assert_allclose(bh([1, 0.01, 0.03, 0.01]), [1, 0.02, 0.04, 0.02])
    for values in ([], [np.nan], [1.2], [-1]):
        with pytest.raises(ValueError):
            bh(values)


def test_paired_limits_keep_perfect_dependence():
    samples = np.linspace(-1, 1, 1000)
    draws = np.column_stack([samples, 2 * samples])
    ci, p, q = joint_limits(np.array([0.0, 0.0]), draws, 3)
    np.testing.assert_allclose(ci[1], ci[0] * 2)
    assert ci[0, 1] == np.quantile(abs(samples), 1 - 0.05 / 3, method="higher")
    assert np.all(p == 1) and np.all(q == 1)
    for invalid in (np.zeros_like(draws), draws * np.nan):
        with pytest.raises(ValueError):
            joint_limits(np.zeros(2), invalid, 3)
