import json

import pytest

from deid_battery.study import Benchmark


def fixture(tmp_path):
    docs = [
        {"doc_id": "private", "text": "αbc d!"},
        {"doc_id": "negative", "text": "yz"},
    ]
    gold = [
        {
            "item_kind": "gold",
            "document_id": "private",
            "item_id": i,
            "gold": {"begin": b, "end": e, "label": label},
            "segments": [{"begin": x, "end": y, "category": c} for x, y, c in segments],
        }
        for i, (b, e, label, segments) in enumerate(
            [
                (0, 4, "Name:Patient", [(0, 3, "given"), (3, 4, "formatting")]),
                (1, 3, "Name:Caregiver", [(1, 3, "family")]),
                (4, 5, "Date", [(4, 5, "day")]),
                (3, 4, "Profession", [(3, 4, "title")]),
            ]
        )
    ]
    for name, rows in [("input", docs), ("reference_items.jsonl", gold)]:
        (tmp_path / name).write_text("".join(json.dumps(row) + "\n" for row in rows))
    return Benchmark.load(tmp_path / "input", tmp_path, 2)


def test_partial_union_empty_and_negatives(tmp_path):
    bench = fixture(tmp_path)
    pred = {
        "private": [{"begin": 0, "end": 1}, {"begin": 2, "end": 3}],
        "negative": [{"begin": 0, "end": 1}] * 2,
    }
    result, matrix = bench.score(pred)
    assert "private" not in json.dumps(result)
    assert matrix.sum(axis=0).tolist() == [3, 6, 2, 3, 2, 3, 1, 3]
    rows = {(r["measure"], r["label"]): r for r in result["entities"]}
    core = rows["core", "all"]
    assert (core["partial"], core["missed"], core["empty_targets"]) == (2, 1, 1)
    assert core["affected_notes"] == 1 and core["fraction_all_notes"] == 0.5
    assert rows["core", "Name"]["eligible_notes"] == 1
    assert rows["core", "Profession"]["full_recall"] is None
    pred["private"].append({"begin": 1, "end": 2, "label": "Date"})
    result, _ = bench.score(pred)
    assert (
        next(
            r
            for r in result["entities"]
            if r["label"] == "Name" and r["measure"] == "core"
        )["full"]
        == 2
    )
    assert result["rates"]["annotation_precision"]["estimate"] == 0.75


def test_reject_incomplete_or_stale_predictions(tmp_path):
    bench = fixture(tmp_path)
    p = tmp_path / "p"
    row = '{"doc_id":"private","entities":[]}\n'
    for text in (
        row,
        row * 2,
        row + '{"doc_id":"negative","entities":[{"begin":0,"end":1,"text":"a"}]}',
    ):
        p.write_text(text)
        with pytest.raises(ValueError):
            bench.predictions(p)
    with pytest.raises(ValueError):
        Benchmark.load(tmp_path / "input", tmp_path, 3)


def test_paired_and_simultaneous(tmp_path):
    from deid_battery.study_intervals import intervals

    bench = fixture(tmp_path)
    pred = {"private": [{"begin": 0, "end": 2}], "negative": []}
    systems, matrices = {}, {}
    for s in "ab":
        systems[s], matrices[s] = bench.score(pred)
    opts = {"pairs": [("a", "b")], "family_size": 9}
    result = intervals(systems, matrices, **opts)
    for contrast in result["contrasts"]:
        assert contrast["ci"] == [0, 0]
        if contrast["metric"] == "non_pii_redaction_rate":
            assert contrast["bonferroni_ci"] == [0, 0]
        else:
            assert contrast["valid_draws"] < 10000
            assert contrast["bonferroni_ci"] is None
    with pytest.raises(ValueError):
        intervals(systems, matrices, replicates=100, **opts)
    with pytest.raises(ValueError):
        intervals(systems, matrices, pairs=[("a", "unknown")])


def test_stages_check_replay(tmp_path, monkeypatch):
    from deid_battery.schema import write_by_doc
    from deid_battery.study import stages

    bench = fixture(tmp_path)
    raw = {k: [] for k in bench.docs}
    write_by_doc(tmp_path / "raw.jsonl", raw)
    monkeypatch.setattr(
        "deid_battery.postprocess.post_process",
        lambda spans, text, meta, doc_id: (
            [{"begin": 0, "end": 1, "label": "Date"}] if meta else []
        ),
    )
    with pytest.raises(ValueError, match="metadata"):
        list(stages(bench, tmp_path))
    bench.docs["private"]["metadata"] = {"patient": {}}
    replay = list(stages(bench, tmp_path))
    assert [len(row[1]["private"]) for row in replay] == [0, 0, 1]
    write_by_doc(tmp_path / "by_doc.meta.jsonl", raw)
    with pytest.raises(ValueError, match="differs"):
        list(stages(bench, tmp_path))


def test_external_nested_gold_counts_each_recall_target_but_unique_precision(tmp_path):
    bench = fixture(tmp_path)
    bench.annotation_only = True
    rates = bench.score({"private": [{"begin": 1, "end": 3}], "negative": []})[0][
        "rates"
    ]
    assert rates["overall_recall"] == {
        "numerator": 4,
        "denominator": 8,
        "estimate": 0.5,
    }
    assert rates["annotation_precision"] == {
        "numerator": 2,
        "denominator": 2,
        "estimate": 1.0,
    }


def test_paired_note_intervals_without_identifiers(tmp_path):
    from deid_battery.study_terminal import coverage_report

    bench = fixture(tmp_path)
    a = {"private": [{"begin": 0, "end": 3}, {"begin": 4, "end": 5}], "negative": []}
    b = {"private": [], "negative": []}
    data = coverage_report(bench, [("synthetic", a), ("uza", b), ("matched", a)])
    assert "private" not in json.dumps(data)
    assert "negative" not in json.dumps(data)
    core = data["core"]["systems"]["synthetic@meta"]["rates"]
    assert core["complete_entities"]["numerator"] == 3
    assert core["complete_entities"]["estimate"] == 1
    assert core["notes_with_misses"]["estimate"] == 0
    assert core["notes_with_misses"]["denominator"] == 2
    assert (
        data["annotation"]["systems"]["synthetic@meta"]["rates"]["notes_with_misses"][
            "estimate"
        ]
        == 0.5
    )
    pairs = data["core"]["bootstrap"]["contrasts"]
    assert len(pairs) == 6 and pairs[1]["difference"] == -0.5
    assert pairs[1]["valid_draws"] == 10000
