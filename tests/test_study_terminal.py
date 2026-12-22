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


def test_reuse_only_completed_same_site_cpu_pair(tmp_path, monkeypatch):
    import json

    from deid_battery.study_scores import digest

    monkeypatch.setenv("HOME", str(tmp_path))
    curve = tmp_path / "meddeid-revision-results/synthetic-curve-test"
    (curve / "review").mkdir(parents=True)
    (curve / "review/grid.json").write_text('{"documents":300}')
    (tmp_path / "input.jsonl").write_text("placeholder")
    models = {name: tmp_path / name for name in (*vm.DUTCH, "matched")}
    for name in vm.DUTCH:
        d = curve / "private/scores" / name
        d.mkdir(parents=True)
        models[name].write_text(name)
        (d / "scores.jsonl").write_text("placeholder")
        (d / "raw.jsonl").touch()
        (d / "run.json").write_text(
            json.dumps(
                {
                    "format": 1,
                    "documents": 300,
                    "device": "cpu",
                    "max_length": 512,
                    "overlap": 64,
                    "batch_size": 8,
                    "encoder_files": vm.TOKENIZER,
                    "input_sha256": digest(tmp_path / "input.jsonl"),
                    "scores_sha256": digest(d / "scores.jsonl"),
                    "checkpoint_sha256": digest(models[name]),
                }
            )
        )

    def link(dest):
        return vm.reuse_curve(curve, "synthetic", tmp_path, tmp_path / dest, models)

    with pytest.raises(ValueError, match="missing or redirected"):
        link("missing")
    done = {"mode": "curve", "notes": 300, "reports": ["grid.json"], "site": "hospital"}
    (curve / "done.json").write_text(json.dumps(done))
    with pytest.raises(ValueError):
        link("other")
    done["site"] = "synthetic"
    (curve / "done.json").write_text(json.dumps(done))
    assert link("scores") == {"documents": 300}
    assert (tmp_path / "scores/uza").samefile(curve / "private/scores/uza")
    seen = []
    monkeypatch.setattr(vm.subprocess, "run", lambda args, **kw: seen.append(args[-1]))
    vm.capture(
        tmp_path,
        tmp_path / "scores",
        models,
        tmp_path,
        lambda _: None,
        full=True,
        reused=True,
    )
    assert seen == [str(tmp_path / "scores/matched")]
    for path in [
        tmp_path / "input.jsonl",
        models["uza"],
        curve / "private/scores/synthetic/scores.jsonl",
    ]:
        original = path.read_bytes()
        path.write_text("changed")
        with pytest.raises(ValueError):
            link("stale")
        path.write_bytes(original)
    assert not (tmp_path / "stale").exists()
