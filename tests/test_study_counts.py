import numpy as np
import pytest

from deid_battery.study_counts import counts, distinct_counts


def test_metadata_pairs_share_documents_and_direction():
    from deid_battery.study_counts import metadata_effect

    matrices = {
        f"{model}@{stage}": np.array([[hit, 4, hit, 4], [hit, 4, hit, 4]])
        for model in ("synthetic", "uza")
        for stage, hit in (("meta", 3), ("nometa", 2))
    }
    contrasts = metadata_effect(matrices)["bootstrap"]["contrasts"]
    assert len(contrasts) == 4
    for row in contrasts:
        assert row["a"].replace("@meta", "@nometa") == row["b"]
        assert row["difference"] == 0.25
        assert row["ci"] == [0.25, 0.25]
    del matrices["uza@nometa"]
    with pytest.raises(ValueError, match="both metadata"):
        metadata_effect(matrices)


def test_nested_and_overflow_union():
    assert distinct_counts(
        [(1, 5, 3), (1, 3, 1), (3, 4, 1)], [(0, 7, 3), (5, 8, 3)]
    ) == (3, 4, 4)
    assert distinct_counts([], [(2, 5, 3), (3, 6, 3)]) == (0, 4, 0)
    assert counts([])[-1] == [0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1]


def test_crossing_or_inconsistent_rows_are_unsafe():
    with pytest.raises(ValueError):
        distinct_counts([(0, 3, 2), (2, 5, 2)], [])
    with pytest.raises(ValueError):
        distinct_counts([(0, 4, 1), (1, 3, 2)], [])
    with pytest.raises(ValueError):
        distinct_counts([(0, 3, 1)], [(1, 4, 2)])


def test_two_partial_same_category_count_one_affected_note():
    from deid_battery.study_counts import grouped_entities

    m = {"total_chars": 2, "covered_chars": 1}
    row = {
        "row_kind": "gold_span",
        "gold_label": "Name:Patient",
        "core_pii_recall": m,
        "overall_recall": m,
    }
    out = grouped_entities({"id": [row, row], "other": []})
    assert len(out) == 2
    assert all(r["partial"] == 2 and r["affected_notes"] == 1 for r in out)
