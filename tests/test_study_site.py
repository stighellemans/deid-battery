import hashlib
import json

import pytest

from deid_battery import study_site
from deid_battery.schema import write_by_doc


def site(root, count=100):
    data = root / "evaluation_bundle"
    data.mkdir()
    with (root / "input.jsonl").open("w") as f:
        for i in range(count):
            f.write(
                json.dumps(
                    {"doc_id": str(i), "text": "z" * 19 + ("x" * 83 if not i else "")}
                )
                + "\n"
            )
    (data / "reference_items.jsonl").write_text(
        json.dumps(
            {
                "document_id": "0",
                "item_id": 0,
                "item_kind": "gold",
                "gold": {"label": "Date", "begin": 0, "end": 1},
                "segments": [{"begin": 0, "end": 1, "category": "day"}],
            }
        )
    )
    pred = {str(i): [{"begin": 0, "end": 1, "label": "Date"}] for i in range(count)}
    write_by_doc(root / "out/runs/synthetic/by_doc.meta.jsonl", pred)


def test_primary_care_inventory_and_negative_notes(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(
        study_site, "PRIMARY_DENOMINATOR", hashlib.sha256(b"1982").hexdigest()
    )
    site(tmp_path)
    args = ["--site", "primary-care", "--root", str(tmp_path)]
    study_site.main(args)
    inventory = json.loads(capsys.readouterr().out)
    assert not inventory["systems"]["uza"]["raw"]
    assert inventory["systems"]["synthetic"]["final"]
    target = tmp_path / "analysis"
    study_site.main([*args, "--output", str(target)])
    summary = json.loads((target / "summary.json").read_text())
    assert summary["reports"] == ["estimates.json"]
    assert "uza" in summary["absent_models"]
    rates = json.loads((target / "estimates.json").read_text())["systems"][
        "synthetic@meta"
    ]["rates"]
    assert rates["non_pii_redaction_rate"]["denominator"] == 1982
    with pytest.raises(FileExistsError):
        study_site.main([*args, "--output", str(target)])


def test_reject_incomplete_site(tmp_path):
    site(tmp_path, 98)
    with pytest.raises(ValueError, match="document count"):
        study_site.main(
            [
                "--site",
                "primary-care",
                "--root",
                str(tmp_path),
                "--output",
                str(tmp_path / "analysis"),
            ]
        )
