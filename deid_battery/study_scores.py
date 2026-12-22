"""Private offline Dutch detector run. Never export the output directory."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

from deid_schema.taxonomy import BERT_ENTITY_LABELS

from .runners import robbert
from .schema import write_by_doc
from .study import index_rows, write_report


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024**2), b""):
            h.update(chunk)
    return h.hexdigest()


def capture(args):
    docs = [{"doc_id": k, "text": v["text"]} for k, v in index_rows(args.input).items()]
    if args.overlap < 0 or args.overlap >= args.max_length - 2 or args.max_length > 512:
        raise ValueError("Invalid window geometry")
    if not args.encoder.is_dir():
        raise ValueError("Supply the local RobBERT config and tokenizer directory")
    args.output.mkdir(mode=0o700, parents=True, exist_ok=False)
    params = {
        "checkpoint": args.checkpoint,
        "base_model": str(args.encoder.resolve()),
        "entity_labels": list(BERT_ENTITY_LABELS),
        "local_encoder": True,
        "weights_only": True,
        "device": args.device,
        "batch_size": args.batch_size,
        "max_length": args.max_length,
        "overlap": args.overlap,
        "_timing_path": args.output / "runner_timing.json",
    }
    with (args.output / "scores.jsonl").open("x") as f:

        def save(doc, offsets, logits, types):
            row = {
                "doc_id": doc["doc_id"],
                "offsets": offsets,
                "bio": logits.tolist(),
                "types": types.tolist(),
            }
            f.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")

        params["_score_sink"] = save
        predictions = robbert.run(docs, params)
    write_by_doc(args.output / "raw.jsonl", predictions)
    write_report(
        args.output / "run.json",
        {
            "format": 1,
            "checkpoint_sha256": digest(args.checkpoint),
            "input_sha256": digest(args.input),
            "scores_sha256": digest(args.output / "scores.jsonl"),
            "encoder_files": {
                p.name: digest(p)
                for p in args.encoder.iterdir()
                if p.name
                in {
                    "tokenizer.json",
                    "tokenizer_config.json",
                    "config.json",
                    "merges.txt",
                    "vocab.json",
                    "special_tokens_map.json",
                }
            },
            "labels": list(BERT_ENTITY_LABELS),
            "bio": ["O", "B", "I"],
            "documents": len(docs),
            "max_length": args.max_length,
            "overlap": args.overlap,
            "device": args.device,
            "batch_size": args.batch_size,
        },
    )


def peak_bytes(maxrss, system):
    # getrusage is in bytes on Darwin and KiB on Linux.
    if system not in {"darwin", "linux"}:
        raise ValueError("Unsupported peak RSS units")
    return maxrss if system == "darwin" else maxrss * 1024


def profile(args):
    import resource

    import torch
    import transformers

    if args.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    capture(args)
    elapsed = time.perf_counter() - start
    usage = resource.getrusage(resource.RUSAGE_SELF)
    report = {
        "scope": "process including model load, warmup, Dutch detector, scores and raw output",
        "platform": sys.platform,
        "architecture": platform.machine(),
        "torch": str(torch.__version__),
        "transformers": transformers.__version__,
        "device": args.device,
        "requested_batch_size": args.batch_size,
        "initial_batch_size": robbert._resolved_batch_size(
            args.batch_size, args.device
        ),
        "documents": json.loads((args.output / "run.json").read_text())["documents"],
        "capture_seconds": elapsed,
        "peak_process_rss_bytes": peak_bytes(usage.ru_maxrss, sys.platform),
        "peak_cuda_tensor_bytes": None,
        "peak_cuda_reserved_bytes": None,
        "artifact_bytes_before_profile": sum(
            p.stat().st_size for p in args.output.iterdir()
        ),
    }
    if args.device == "cuda":
        report.update(
            gpu=torch.cuda.get_device_name(),
            peak_cuda_tensor_bytes=torch.cuda.max_memory_allocated(),
            peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved(),
        )
    write_report(args.output / "profile.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("input", "encoder", "checkpoint", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda", "mps"], default="cpu")
    parser.add_argument("--batch-size", type=int, default=0)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--overlap", type=int, default=64)
    parser.add_argument(
        "--profile",
        action="store_true",
        help="Measure cold capture in a fresh Linux/macOS process",
    )
    args = parser.parse_args()
    if args.profile:
        profile(args)
    else:
        capture(args)


if __name__ == "__main__":
    main()
