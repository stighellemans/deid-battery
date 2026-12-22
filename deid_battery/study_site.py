"""Inventory one Dutch site. With --output, run available offline analyses in a new directory."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from . import study, study_curve, study_replacements
from .schema import write_by_doc

SITES = {"synthetic": 300, "hospital": 300, "primary-care": 100}
PRIMARY_DENOMINATOR = "a1744fe8dd1b0156eb03b303654d0634c67d1e5f1dbb415e94dae601ad28232b"
DUTCH = ("synthetic", "uza")
MODELS = DUTCH + (
    "belgian-deduce",
    "deduce",
    "deidentify",
    "gliner-pii",
    "openai-privacy-filter",
    "openmed-multilingual",
    "qwen3-8b",
    "matched",
)


def inventory(root, scores):
    status = {}
    for model in MODELS:
        folder = root / "out" / "runs" / model
        status[model] = {
            "final": (folder / "by_doc.meta.jsonl").is_file(),
            "rules": (folder / "by_doc.nometa.jsonl").is_file(),
            "raw": (folder / "raw.jsonl").is_file(),
            "scores": all(
                (scores / model / name).is_file()
                for name in ("scores.jsonl", "run.json", "raw.jsonl")
            ),
            "timing": (folder / "runner_timing.json").is_file(),
        }
    return {
        "input": (root / "input.jsonl").is_file(),
        "bundle": (root / "evaluation_bundle" / "reference_items.jsonl").is_file(),
        "bootstrap": (root / "out/analysis/raw/bootstrap/estimates.csv").is_file(),
        "quantity_payload": (root / "out/analysis/raw/quantity_payload.json").is_file(),
        "checkpoint_present": {
            "uza": (root / "models/uza/model.pt").is_file(),
            "synthetic": (root / "models/synthetic/best.pt").is_file(),
        },
        "systems": status,
    }


def analyze(args, info, work):
    root, output = args.root, args.output
    n = SITES[args.site]
    common = [
        "--input",
        str(root / "input.jsonl"),
        "--bundle",
        str(root / "evaluation_bundle"),
        "--documents",
        str(n),
    ]
    guard = []
    reference = (
        ["--reference", str(root / "out/analysis/raw/bootstrap/estimates.csv")]
        if info["bootstrap"]
        else []
    )
    final, raw, scores = {}, {}, {}
    bench = study.Benchmark.load(root / "input.jsonl", root / "evaluation_bundle", n)
    if args.site == "primary-care":
        sizes, _ = bench.score({key: [] for key in bench.docs})
        outside = sizes["rates"]["non_pii_redaction_rate"]["denominator"]
        if hashlib.sha256(str(outside).encode()).hexdigest() != PRIMARY_DENOMINATOR:
            raise ValueError("Unexpected non-PII denominator")
        guard = ["--expected-non-pii", str(outside)]
    for model, files in info["systems"].items():
        folder = root / "out/runs" / model
        if files["final"]:
            final[model] = folder / "by_doc.meta.jsonl"
        if model not in DUTCH + ("matched",):
            continue
        if files["scores"]:
            scores[model] = args.scores_root / model
            tokens, _ = study_curve.load_scores(
                scores[model], root / "input.jsonl", bench.docs
            )
            baseline = study_curve.decode(tokens, bench.docs, 0.0)
            if baseline != bench.predictions(scores[model] / "raw.jsonl"):
                raise ValueError(f"{model} scores disagree with saved raw predictions")
            if files["raw"] and baseline != bench.predictions(folder / "raw.jsonl"):
                raise ValueError(
                    f"{model} zero shift disagrees with historical detector"
                )
            if files["final"] and not files["raw"]:
                replay = study.process(bench.docs, baseline, True)
                if replay != bench.predictions(final[model]):
                    raise ValueError(
                        f"{model} zero shift disagrees with historical final predictions"
                    )
        if files["raw"]:
            raw[model] = folder
        elif model in scores:
            raw[model] = scores[model]
        if model not in final and model in raw:
            predictions = bench.predictions(raw[model] / "raw.jsonl")
            final[model] = write_by_doc(
                work / f"{model}.jsonl", study.process(bench.docs, predictions, True)
            )
    if not final:
        raise ValueError("No complete final files or usable Dutch detector outputs")
    # Keep historical replay and additional models separate so a new model
    # does not need a row in the old estimates.csv.
    paired = all(name in final for name in DUTCH)
    pair = ["--pair", "synthetic@meta", "uza@meta"] if paired else []
    if paired and args.family_size is not None:
        pair.extend(["--family-size", str(args.family_size)])
    originals = [
        arg
        for m, p in final.items()
        if m != "matched"
        for arg in ("--source", f"{m}@meta={p}")
    ]
    if originals:
        study.main(
            common
            + guard
            + originals
            + pair
            + reference
            + ["--output", str(output / "estimates.json")]
        )
    if "matched" in final:
        sources = [
            arg
            for m in ("matched", *DUTCH)
            if m in final
            for arg in ("--source", f"{m}@meta={final[m]}")
        ]
        pairs = [
            arg
            for m in DUTCH
            if m in final
            for arg in ("--pair", "matched@meta", m + "@meta")
        ]
        study.main(
            common
            + guard
            + sources
            + pairs
            + ["--output", str(output / "matched.json")]
        )
    if raw:
        replay = [arg for m, p in raw.items() for arg in ("--stages", f"{m}={p}")]
        comparisons = [
            arg
            for m in raw
            for a, b in (("nometa", "raw"), ("meta", "nometa"))
            for arg in ("--pair", f"{m}@{a}", f"{m}@{b}")
        ]
        study.main(
            common
            + guard
            + replay
            + comparisons
            + ["--output", str(output / "stages.json")]
        )
    if paired:
        study_replacements.main(
            common
            + [
                "--synthetic",
                str(final["synthetic"]),
                "--uza",
                str(final["uza"]),
                "--output",
                str(output / "replacements.json"),
            ]
        )
    if args.curve:
        if not all(name in scores for name in DUTCH):
            raise ValueError("Requested curve requires both private score captures")
        study_curve.main(
            common
            + guard
            + reference
            + [
                "--synthetic",
                str(scores["synthetic"]),
                "--uza",
                str(scores["uza"]),
                "--output",
                str(output / "curve.json"),
            ]
        )
    return {
        "site": args.site,
        "documents": n,
        "inventory": info,
        "original_reference_checked": bool(originals and reference),
        "absent_models": [m for m in MODELS if m not in final],
        "reports": sorted(p.name for p in output.glob("*.json")),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--site", choices=SITES, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--scores-root", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--curve", action="store_true")
    parser.add_argument("--family-size", type=int)
    args = parser.parse_args(argv)
    args.scores_root = args.scores_root or args.root / "out/scores"
    info = inventory(args.root, args.scores_root)
    if not args.output:
        print(json.dumps(info, indent=2))
        return
    if not info["input"] or not info["bundle"]:
        parser.error("Need original input and evaluation bundle")
    args.output.mkdir(mode=0o700, parents=True, exist_ok=False)
    with TemporaryDirectory(dir=args.output) as temp:
        summary = analyze(args, info, Path(temp))
    study.write_report(args.output / "summary.json", summary)
    print(json.dumps(summary["reports"]))


if __name__ == "__main__":
    main()
