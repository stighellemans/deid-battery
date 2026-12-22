import json
from types import SimpleNamespace

import numpy as np
import pytest

from deid_battery import study_scores


def test_private_capture(tmp_path, monkeypatch):
    args = SimpleNamespace(
        encoder=tmp_path,
        checkpoint=tmp_path / "weights",
        input=tmp_path / "input",
        output=tmp_path / "scores",
        device="cpu",
        max_length=512,
        overlap=64,
        batch_size=1,
    )
    args.checkpoint.write_bytes(b"fixture")
    args.input.write_text(
        json.dumps({"doc_id": "sensitive", "text": "private", "annotations": ["gold"]})
    )

    def fake(docs, params):
        assert params["local_encoder"] and params["weights_only"]
        assert set(docs[0]) == {"doc_id", "text"}
        params["_score_sink"](
            docs[0], [(0, 7)], np.array([[1.0, 0.0, 0.0]]), np.array([0])
        )
        return {"sensitive": []}

    monkeypatch.setattr(study_scores.robbert, "run", fake)
    study_scores.capture(args)
    manifest = (args.output / "run.json").read_text()
    assert "private" not in manifest and "sensitive" not in manifest
    assert json.loads(manifest)["scores_sha256"] == study_scores.digest(
        args.output / "scores.jsonl"
    )
    with pytest.raises(FileExistsError):
        study_scores.capture(args)


def test_peak_rss_units():
    assert study_scores.peak_bytes(10, "darwin") == 10
    assert study_scores.peak_bytes(10, "linux") == 10240
    with pytest.raises(ValueError):
        study_scores.peak_bytes(10, "unknown")
