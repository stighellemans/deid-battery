import json
from types import SimpleNamespace

import pytest
from deid_schema.taxonomy import BERT_ENTITY_LABELS

from deid_battery.schema import write_by_doc
from deid_battery.study_curve import run, select
from deid_battery.study_scores import digest


def data(folder, key, text):
    folder.mkdir()
    path = folder / "input"
    path.write_text(json.dumps({"doc_id": key, "text": text}))
    gold = {"begin": 0, "end": 1, "label": "Date"}
    (folder / "reference_items.jsonl").write_text(
        json.dumps(
            {"item_id": 0, "item_kind": "gold", "document_id": key, "gold": gold}
        )
    )
    scores = folder / "scores.jsonl"
    scores.write_text(
        json.dumps(
            {
                "doc_id": key,
                "offsets": [[0, 1], [1, 2]],
                "bio": [[0, 1, 0], [1, 0, 0]],
                "types": [5, 5],
            }
        )
    )
    write_by_doc(
        folder / "raw.jsonl",
        {key: [dict(gold, text=text[0], category="Date", subtype=None)]},
    )
    (folder / "run.json").write_text(
        json.dumps(
            {
                "format": 1,
                "input_sha256": digest(path),
                "scores_sha256": digest(scores),
                "labels": BERT_ENTITY_LABELS,
                "bio": ["O", "B", "I"],
                "checkpoint_sha256": "example",
                "encoder_files": {},
                "max_length": 512,
                "overlap": 64,
            }
        )
    )
    return SimpleNamespace(
        input=path,
        bundle=folder,
        documents=1,
        annotation_only=True,
        no_metadata=True,
        synthetic=folder,
        uza=None,
        shifts=[-2, 2],
        replicates=50,
        reference=None,
        expected_non_pii=1,
        apply=None,
        compare_grid=False,
        freeze=None,
        target=None,
        tolerance=None,
        output=folder / "report",
    )


def test_descriptive_grid_uses_all_pairs(tmp_path, monkeypatch):
    monkeypatch.setattr("deid_battery.study_curve.process", lambda docs, raw, meta: raw)
    args = data(tmp_path / "study", "private", "ab")
    args.compare_grid = True
    with pytest.raises(ValueError, match="two descriptive"):
        run(args)
    args.uza = args.synthetic

    def paired(systems, matrices, *, pairs, joint_sites, replicates):
        assert joint_sites == 1
        assert len(systems) == len(matrices) == 6
        assert all(
            a.startswith("synthetic@") and b.startswith("uza@") for a, b in pairs
        )
        return {"contrasts": [{"a": a, "b": b} for a, b in pairs]}

    monkeypatch.setattr("deid_battery.study_curve.intervals", paired)
    run(args)
    report = json.loads(args.output.read_text())
    assert report["contrast"] == "all settings"
    assert report["analysis"] == "descriptive"
    assert [(r["shift_a"], r["shift_b"]) for r in report["bootstrap"]["contrasts"]] == [
        (a, b) for a in [-2, 0, 2] for b in [-2, 0, 2]
    ]


def test_frozen_operating_point(tmp_path, monkeypatch):
    monkeypatch.setattr("deid_battery.study_curve.process", lambda docs, raw, meta: raw)
    val = data(tmp_path / "validation", "private", "ab")
    val.freeze = tmp_path / "lock"
    val.target = val.tolerance = 0
    run(val)
    rows = json.loads(val.output.read_text())["curves"]["synthetic"]
    assert [r["rates"]["overall_recall"]["estimate"] for r in rows] == [1, 1, 0]
    assert [r["rates"]["non_pii_redaction_rate"]["estimate"] for r in rows] == [1, 0, 0]
    assert "private" not in val.output.read_text()
    with pytest.raises(ValueError, match="within"):
        select(rows, 0.5, 0.1)
    for i, (key, text) in enumerate([("private", "ef"), ("other", "ab")]):
        test = data(tmp_path / str(i), key, text)
        test.apply = val.freeze
        with pytest.raises(ValueError, match="overlap"):
            run(test)
    test = data(tmp_path / "test", "other", "cd")
    test.apply = val.freeze
    run(test)
    assert json.loads(test.output.read_text())["curves"]["synthetic"][0]["shift"] == 0
    test.input.write_text(" " + test.input.read_text())
    with pytest.raises(ValueError, match="changed"):
        run(test)


def test_plot_keeps_measured_order_and_marks_origin():
    from deid_battery.study_plot import render

    points = [
        {
            "shift": i - 1,
            "rates": {
                "core_pii_recall": {"estimate": y},
                "non_pii_redaction_rate": {"estimate": x},
            },
        }
        for i, (x, y) in enumerate([(0.1, 0.8), (0.2, 0.7), (0.05, 0.4)])
    ]
    fig = render(
        {"mode": "meta", "documents": 300, "curves": {"uza": points}}, "Hospital"
    )
    assert list(fig.axes[0].lines[0].get_xdata()) == [0.1, 0.2, 0.05]
    assert len(fig.axes[0].collections) == 2
