import os
import subprocess
import sys
from pathlib import Path

import pytest

from deid_battery import study_terminal as vm


def test_legacy_and_conflicting_layouts(tmp_path):
    root = tmp_path / "archive"
    old = root / "out/uza/by_doc.meta.jsonl"
    old.parent.mkdir(parents=True)
    old.touch()
    view = tmp_path / "one"
    vm.deployment_view(root, view, ["uza"])
    assert (view / "out/runs/uza/by_doc.meta.jsonl").samefile(old)
    other = root / "out/runs/uza/raw.jsonl"
    other.parent.mkdir(parents=True)
    other.touch()
    with pytest.raises(ValueError, match="ambiguous"):
        vm.deployment_view(root, tmp_path / "two", ["uza"])


def test_paper_counts_guard():
    def system(hits, overflow):
        return {
            "rates": {
                "core_pii_recall": {"numerator": hits, "denominator": 37443},
                "non_pii_redaction_rate": {
                    "numerator": overflow,
                    "denominator": 374185,
                },
            }
        }

    report = {
        "systems": {
            "synthetic@meta": system(37357, 1045),
            "uza@meta": system(36177, 1477),
        }
    }
    vm.verify_cohort("synthetic", report)
    with pytest.raises(ValueError):
        vm.verify_cohort("hospital", report)
    report["systems"]["uza@meta"]["rates"]["core_pii_recall"]["numerator"] -= 1
    with pytest.raises(ValueError):
        vm.verify_cohort("synthetic", report, counts=True)


def test_legacy_weights_need_hash(tmp_path, monkeypatch):
    root = tmp_path / "archive"
    path = root / "models/uza/uza_model.pt"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"wrong")
    assert vm.assets(root, "hospital")[0] == {}
    monkeypatch.setattr(
        "deid_battery.study_scores.digest",
        lambda p: "4c8f5d910598f306c2b181c8ed0ea051dae7ea41def00ba71b494a5d22fb68f5",
    )
    assert vm.assets(root, "hospital")[0] == {"uza": path}
    assert vm.assets(root, "primary-care")[0] == {}


def test_terminal_no_patient_output_or_partial_success(tmp_path):
    root = tmp_path / "private-path-sentinel"
    bundle = root / "evaluation_bundle"
    bundle.mkdir(parents=True)
    (bundle / "reference_items.jsonl").touch()
    (root / "input.jsonl").write_text(
        '{"doc_id":"private-id-sentinel","text":"private-text-sentinel"}\n' * 2
    )
    for name in vm.DUTCH:
        d = root / "out/runs" / name
        d.mkdir(parents=True)
        (d / "by_doc.meta.jsonl").touch()
    for mode, code in (("check", 0), ("saved", 1), ("full", 2)):
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "deid_battery.study_terminal",
                mode,
                "--root",
                str(root),
            ],
            check=False,
            cwd=Path(vm.PACKAGE),
            env=dict(os.environ, HOME=str(tmp_path), HF_HOME=str(tmp_path)),
            capture_output=True,
            text=True,
        )
        assert result.returncode == code
        assert "sentinel" not in result.stdout and "Traceback" not in result.stdout
        assert result.stderr == ""
        assert not list(tmp_path.rglob("done.json"))
        if mode == "check":
            assert "Inventaris klaar" in result.stdout


@pytest.mark.parametrize("full", [False, True])
def test_curve_only_runs_original_pair(tmp_path, monkeypatch, full):
    expected = (*vm.DUTCH, "matched") if full else vm.DUTCH
    seen = []
    models = {k: tmp_path / k for k in expected}

    def record(args, **kwargs):
        seen.append(Path(args[args.index("--checkpoint") + 1]).name)

    monkeypatch.setattr(vm.subprocess, "run", record)
    vm.capture(tmp_path, tmp_path, models, tmp_path, lambda _: None, full=full)
    assert tuple(seen) == expected
