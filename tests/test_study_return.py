import json
import zipfile

import pytest

from deid_battery import study_return as sr


def fixture(root):
    def system(hits, overflow):
        return {
            "rates": {
                name: {"estimate": h / n, "numerator": h, "denominator": n}
                for name, h, n in (
                    ("core_pii_recall", hits, 37443),
                    ("non_pii_redaction_rate", overflow, 374185),
                    ("unique_non_pii_redaction_rate", overflow, 374185),
                    ("annotation_precision", 12, 14),
                )
            },
            "entities": [
                {"label": "all", "measure": "core", "full": 1},
                {"label": "Name", "measure": "core", "full": 1},
            ],
            "text": "PRIVATE",
        }

    review = root / "review"
    review.mkdir()
    reports = {
        "estimates.json": {
            "systems": {
                "synthetic@meta": system(37357, 1045),
                "uza@meta": system(36177, 1477),
            }
        },
        "paired.json": {
            "bootstrap": {
                "contrasts": [
                    {
                        "a": "synthetic@meta",
                        "b": "uza@meta",
                        "metric": "core_pii_recall",
                        "difference": 0.0315,
                        "ci": [0.02, 0.04],
                        "valid_draws": 100000,
                    }
                ]
            }
        },
        "replacements.json": {
            "systems": {"uza": {"summary": [], "failures": ["PRIVATE"]}}
        },
    }
    for name, obj in reports.items():
        (review / name).write_text(json.dumps(dict(documents=300, **obj)))
    (root / "done.json").write_text(
        json.dumps(
            {
                "site": "synthetic",
                "mode": "saved",
                "notes": 300,
                "reports": list(reports),
            }
        )
    )
    (review / "PRIVATE.txt").write_text("PRIVATE")
    return root


def test_single_reviewed_table(tmp_path):
    run = fixture(tmp_path)
    csv = sr.prepare(run)
    assert b"Name" not in csv.read_bytes()
    assert b"Name" in sr.prepare(run, True).read_bytes()
    archive = sr.pack(run)
    with zipfile.ZipFile(archive) as z:
        assert z.namelist() == ["results.csv"]
        assert z.read("results.csv") == csv.read_bytes()
        assert b"PRIVATE" not in z.read("results.csv")
    output = run / "combined.csv"
    assert sr.combine([archive], output) == ["synthetic"]
    assert output.read_bytes() == csv.read_bytes()
    with pytest.raises(FileExistsError):
        sr.combine([archive], output)
    with pytest.raises(ValueError):
        sr.combine([archive, archive], run / "bad.csv")
    with pytest.raises(FileExistsError):
        sr.pack(run)


def test_refuse_tampering(tmp_path):
    run = fixture(tmp_path)
    csv = sr.prepare(run)
    table = csv.read_bytes()
    csv.write_bytes(table + b"PRIVATE")
    with pytest.raises(ValueError):
        sr.pack(run)
    for change in (
        table.replace(b"37357", b"37356"),
        table.replace(b"uza@meta", b"=PRIVATE"),
        table.replace(b"0.0315", b"=PRIVATE"),
        table.replace(b",all,", b",PRIVATE,"),
    ):
        with pytest.raises(ValueError):
            sr.check_table(change)
    with zipfile.ZipFile(run / "bad.zip", "x") as z:
        z.writestr("results.csv", table)
        z.writestr("../private", b"PRIVATE")
    with pytest.raises(ValueError):
        sr.combine([run / "bad.zip"], run / "bad.csv")
    assert not (run / "bad.csv").exists()


def test_refuse_incomplete_or_unknown_fields(tmp_path, capsys):
    run = fixture(tmp_path)
    report = run / "review/estimates.json"
    report.write_text(report.read_text().replace('"Name"', '"PRIVATE"'))
    assert sr.main(["prepare", str(run), "--labels"]) == 1
    (run / "done.json").unlink()
    assert sr.main(["prepare", str(run)]) == 1
    assert sr.main(["pack", "--PRIVATE"]) == 1
    assert "PRIVATE" not in str(capsys.readouterr())
    assert not list(run.glob("*.csv"))
