"""Reapply the paper date/age protocol to two complete, aligned Dutch prediction sets."""

from __future__ import annotations

import argparse
from pathlib import Path

from . import pseudonymization_eval as protocol
from .study import Benchmark, write_report


def compare(benchmark, bundle, sources):
    api = protocol._load_evaluator()
    texts = {k: doc["text"] for k, doc in benchmark.docs.items()}
    gold = api["load_gold_date_spans"](bundle, document_texts=texts)
    if not gold or any(g.document_id not in texts for g in gold):
        raise ValueError("Missing or unaligned gold targets")
    settings = {
        "document_creation_date": "2025-01-15",
        "date_shift_days": 371,
        "birthdate_replacement_mode": "age",
    }
    config = api["EvaluationSettings"](**settings)
    direct = api["evaluate_spans"](gold, config)
    report = {
        "settings": settings,
        "documents": len(texts),
        "gold_targets": len(gold),
        "gold_valid": sum(bool(r.protocol_valid) for r in direct),
        "systems": {},
    }
    for name, path in sources.items():
        benchmark.predictions(
            path
        )  # Check completeness, offsets and stale text before transformation.
        spans, inputs = protocol._load_predicted_spans(
            path, document_texts=texts, gold_span_factory=api["GoldSpan"]
        )
        transformations = {
            (r.document_id, int(r.item_id)): (r.protocol_valid, r.failure_reason)
            for r in api["evaluate_spans"](inputs, config)
        }
        outcomes = protocol.score_predicted_spans(gold, spans, transformations)
        summary, failures = protocol.build_predicted_aggregate_tables(outcomes)
        for row in summary:
            reasons = {
                r["failure_reason"]: r["count"]
                for r in failures
                if r["label"] == row["label"]
            }
            row["single_cover"] = row["fully_redacted"] - reasons.get(
                "fragmented_prediction_coverage", 0
            )
            row["correct_label_and_cover"] = row["single_cover"] - reasons.get(
                "incorrect_label", 0
            )
            row["transformation_errors"] = (
                row["correct_label_and_cover"] - row["end_to_end_valid"]
            )
            if not row["gold_spans"]:
                for key in list(row):
                    if key.endswith("_rate"):
                        row[key] = None
        report["systems"][name] = {"summary": summary, "failures": failures}
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("input", "bundle", "synthetic", "uza", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--documents", required=True, type=int)
    args = parser.parse_args(argv)
    benchmark = Benchmark.load(
        args.input, args.bundle, args.documents, annotation_only=True
    )
    write_report(
        args.output,
        compare(benchmark, args.bundle, {"synthetic": args.synthetic, "uza": args.uza}),
    )


if __name__ == "__main__":
    main()
