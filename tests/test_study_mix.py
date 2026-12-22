import pytest

from deid_battery.study_mix import decompose


def test_mix_and_performance_are_separate_and_reversible():
    a = {"Date": (100, 10), "Profession": (200, 40)}
    b = {"Date": (200, 20), "Profession": (100, 20)}
    c = {"Date": (100, 20), "Profession": (200, 30)}
    assert decompose(a, b)["within_label_pp"] == 0
    assert decompose(a, b)["loss_pp"] == pytest.approx(-10 / 3)
    assert decompose(a, c)["mix_pp"] == 0
    for field in ("loss_pp", "within_label_pp", "mix_pp"):
        assert decompose(b, c)[field] == pytest.approx(-decompose(c, b)[field])
    with pytest.raises(ValueError):
        decompose(a, {"Date": (20, 1)})
