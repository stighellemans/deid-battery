"""Descriptive Dutch recall-redaction curves, or locked validation operating points."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from deid_schema.taxonomy import BERT_ENTITY_LABELS

from .runners.robbert import _decode
from .study import Benchmark, add_benchmark, index_rows, process, write_report
from .study_intervals import check_reference, intervals
from .study_scores import digest


def load_scores(folder, input_path, docs):
    manifest = json.loads((folder / "run.json").read_text())
    path = folder / "scores.jsonl"
    if (
        manifest["format"] != 1
        or manifest["input_sha256"] != digest(input_path)
        or manifest["scores_sha256"] != digest(path)
        or manifest["labels"] != list(BERT_ENTITY_LABELS)
        or manifest["bio"] != ["O", "B", "I"]
    ):
        raise ValueError("Scores, input or label order changed")
    scores = index_rows(path)
    if scores.keys() != docs.keys():
        raise ValueError("Incomplete scores")
    for key, row in scores.items():
        n = len(row["offsets"])
        logits = np.array(row["bio"], dtype=float).reshape(-1, 3)
        if (
            len(logits) != n
            or len(row["types"]) != n
            or not np.isfinite(logits).all()
            or any(not 0 <= b <= e <= len(docs[key]["text"]) for b, e in row["offsets"])
            or any(not 0 <= t < len(BERT_ENTITY_LABELS) for t in row["types"])
        ):
            raise ValueError("Malformed token scores")
        row["bio"] = logits
    return scores, {
        k: manifest[k]
        for k in ("checkpoint_sha256", "encoder_files", "max_length", "overlap")
    }


def decode(scores, docs, shift):
    predictions = {}
    for key, row in scores.items():
        logits = row["bio"].copy()
        logits[:, 0] += shift
        predictions[key] = _decode(
            logits.argmax(1),
            row["types"],
            row["offsets"],
            docs[key]["text"],
            ["O", "B", "I"],
            BERT_ENTITY_LABELS,
            0,
        )
    return predictions


def fingerprints(docs):
    # Private calibration artifact only, including hashes of identifiers and text.
    return sorted(
        {
            hashlib.sha256((field + value).encode()).hexdigest()
            for key, doc in docs.items()
            for field, value in (("id:", key), ("text:", doc["text"]))
        }
    )


def select(points, target, tolerance):
    if not (0 <= target <= 1 and 0 <= tolerance <= 1):
        raise ValueError("Use fractions for target and tolerance")

    def distance(point):
        return abs(point["rates"]["non_pii_redaction_rate"]["estimate"] - target)

    best = min(points, key=lambda p: (distance(p), abs(p["shift"]), p["shift"]))
    if distance(best) > tolerance:
        raise ValueError("No validation operating point within the requested tolerance")
    return best["shift"]


def run(args):
    bench = Benchmark.load(
        args.input, args.bundle, args.documents, args.annotation_only
    )
    mode = "meta" if not args.no_metadata else "nometa"
    sources = {"synthetic": args.synthetic, "uza": args.uza}
    sources = {k: v for k, v in sources.items() if v}
    if not sources or not np.isfinite(args.shifts).all():
        raise ValueError("Provide at least one system and finite shifts")
    if args.compare_grid and (len(sources) != 2 or args.apply or args.freeze):
        raise ValueError("Grid comparison needs two descriptive curves")
    locked = json.loads(args.apply.read_text()) if args.apply else None
    if locked is not None and (
        locked["mode"] != mode
        or set(locked["models"]) != set(sources)
        or set(fingerprints(bench.docs)).intersection(locked["validation"])
    ):
        raise ValueError("Incompatible validation settings or validation/test overlap")
    models, systems, matrices, curves, settings = {}, {}, {}, {}, {}
    for name, folder in sources.items():
        scores, signature = load_scores(folder, args.input, bench.docs)
        if locked is not None and locked["models"][name]["signature"] != signature:
            raise ValueError("Model or window settings changed after validation")
        shifts = (
            [locked["models"][name]["shift"]]
            if locked
            else sorted(set(args.shifts + [0.0]))
        )
        points = []
        for i, shift in enumerate(shifts):
            raw = decode(scores, bench.docs, shift)
            if shift == 0 and raw != bench.predictions(folder / "raw.jsonl"):
                raise ValueError("Zero shift differs from the original detector")
            predictions = process(bench.docs, raw, mode == "meta")
            result, matrix = bench.score(predictions)
            rates = result["rates"]
            if (
                args.expected_non_pii is not None
                and rates["non_pii_redaction_rate"]["denominator"]
                != args.expected_non_pii
            ):
                raise ValueError("Unexpected non-PII denominator")
            alias = f"{name}@{mode}" if shift == 0 or locked else f"{name}@{mode}.{i}"
            systems[alias] = {"rates": rates}
            matrices[alias] = matrix
            settings[alias] = shift
            points.append({"shift": shift, "rates": rates})
        curves[name] = points
        if args.freeze:
            models[name] = {
                "signature": signature,
                "shift": select(points, args.target, args.tolerance),
            }
    pairs = [[f"synthetic@{mode}", f"uza@{mode}"]] if len(sources) == 2 else []
    if args.compare_grid:
        pairs = [
            [a, b]
            for a in systems
            if a.startswith("synthetic@")
            for b in systems
            if b.startswith("uza@")
        ]
    bootstrap = intervals(
        systems,
        matrices,
        pairs=pairs,
        replicates=args.replicates,
        joint_sites=1 if args.compare_grid else None,
    )
    if args.compare_grid:
        for row in bootstrap["contrasts"]:
            row.update(shift_a=settings[row["a"]], shift_b=settings[row["b"]])
    if args.reference:
        if locked:
            raise ValueError("Reference checks require a zero-shift curve")
        check_reference(
            {k: v for k, v in systems.items() if k.endswith("@" + mode)},
            args.reference,
            args.documents,
            args.replicates,
            20260821,
        )
    if args.freeze:
        write_report(
            args.freeze,
            {
                "mode": mode,
                "validation": fingerprints(bench.docs),
                "models": models,
                "target": args.target,
                "tolerance": args.tolerance,
            },
        )
    write_report(
        args.output,
        {
            "documents": len(bench.docs),
            "mode": mode,
            "curves": curves,
            "analysis": "locked"
            if locked
            else "validation"
            if args.freeze
            else "descriptive",
            "contrast": "all settings"
            if args.compare_grid
            else "locked"
            if locked
            else "zero shift",
            "target": locked["target"] if locked else args.target,
            "tolerance": locked["tolerance"] if locked else args.tolerance,
            "bootstrap": bootstrap,
        },
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_benchmark(parser)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--synthetic", type=Path)
    parser.add_argument("--uza", type=Path)
    parser.add_argument(
        "--shifts", type=float, nargs="+", default=[-4, -2, -1, 0, 1, 2, 4, 6, 8]
    )
    parser.add_argument("--replicates", type=int, default=10000)
    parser.add_argument("--no-metadata", action="store_true")
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--freeze", type=Path)
    options.add_argument("--apply", type=Path)
    options.add_argument(
        "--compare-grid",
        action="store_true",
        help="Descriptive paired differences at every pair of shifts, joint within this site",
    )
    parser.add_argument("--target", type=float)
    parser.add_argument("--tolerance", type=float)
    args = parser.parse_args(argv)
    if (args.freeze and None in (args.target, args.tolerance)) or (
        not args.freeze and (args.target is not None or args.tolerance is not None)
    ):
        parser.error("--target and --tolerance are required exclusively with --freeze")
    run(args)


if __name__ == "__main__":
    main()
