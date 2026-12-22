"""Aggregate coverage from complete battery runs. Never serialize the per-note matrix."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from deid_schema.taxonomy import ENTITY_LABELS

from .schema import read_jsonl
from .study_intervals import check_reference, intervals

EXCLUDED = {"formatting", "additional_info", "medical_info", "time", "title"}


def ratio(hit, total):
    return float(hit / total) if total else None


def index_rows(path):
    rows = {}
    for row in read_jsonl(path):
        key = row.get("doc_id", row.get("document_id"))
        if key is None or not str(key).strip() or str(key) in rows:
            raise ValueError("Missing or repeated document identifier")
        rows[str(key)] = row
    if not rows:
        raise ValueError("Empty input")
    return rows


def bounds(span, text):
    b, e = span["begin"], span["end"]
    if not (isinstance(b, int) and isinstance(e, int) and 0 <= b < e <= len(text)):
        raise ValueError("Invalid span offsets")
    if span.get("text") is not None and span["text"] != text[b:e]:
        raise ValueError("Span text disagrees with input")
    return b, e


@dataclass
class Benchmark:
    docs: dict
    targets: dict
    annotation_only: bool

    @classmethod
    def load(cls, path, bundle, documents, annotation_only=False):
        docs = index_rows(path)
        if len(docs) != documents:
            raise ValueError("Unexpected document count (include negative notes)")
        targets = {key: [] for key in docs}
        seen = set()
        for row in read_jsonl(Path(bundle) / "reference_items.jsonl"):
            if row["item_kind"] != "gold":
                continue
            key = str(row["document_id"])
            identity = (key, row["item_id"])
            if key not in docs or identity in seen:
                raise ValueError("Unknown note or duplicate gold item")
            seen.add(identity)
            text = docs[key]["text"]
            span = row["gold"]
            label = span["label"]
            if label not in ENTITY_LABELS:
                raise ValueError("Unknown gold label")
            b, e = bounds(span, text)
            core = []
            if not annotation_only:
                cursor = b
                for segment in sorted(row["segments"], key=lambda s: s["begin"]):
                    start, end = bounds(segment, text)
                    if start != cursor or not segment.get("category"):
                        raise ValueError("Incomplete gold segmentation")
                    if segment["category"] not in EXCLUDED:
                        core.append((start, end))
                    cursor = end
                if cursor != e:
                    raise ValueError("Incomplete gold segmentation")
            targets[key].append((label, b, e, core))
        if not seen:
            raise ValueError("No gold items")
        return cls(docs, targets, annotation_only)

    def predictions(self, path):
        rows = index_rows(path)
        if rows.keys() != self.docs.keys():
            raise ValueError(
                "Require one prediction row per input note, including empty rows"
            )
        results = {}
        for key, row in rows.items():
            spans = row.get("entities", row.get("spans"))
            if not isinstance(spans, list) or row.get(
                "num_entities", len(spans)
            ) != len(spans):
                raise ValueError("Invalid prediction row")
            if "text" in row and row["text"] != self.docs[key]["text"]:
                raise ValueError("Prediction text disagrees with input")
            for span in spans:
                bounds(span, self.docs[key]["text"])
            results[key] = spans
        return results

    def score(self, predictions, *, coverage=None):
        if predictions.keys() != self.docs.keys():
            raise ValueError("Incomplete predictions")
        groups = defaultdict(Counter)
        counts = []
        for key in sorted(self.docs):
            text = self.docs[key]["text"]
            predicted = np.zeros(len(text), dtype=bool)
            annotated = np.zeros_like(predicted)
            for span in predictions[key]:
                b, e = bounds(span, text)
                predicted[b:e] = True
            flags = set()
            note = Counter()
            recall_total = recall_hit = 0
            for label, b, e, core in self.targets[key]:
                annotated[b:e] = True
                metrics = {"annotation": (e - b, int(predicted[b:e].sum()))}
                if not self.annotation_only:
                    total = sum(y - x for x, y in core)
                    hit = sum(int(predicted[x:y].sum()) for x, y in core)
                    metrics["core"] = (total, hit)
                # The submitted recall sums gold items, including nested annotations.
                total, hit = metrics["annotation" if self.annotation_only else "core"]
                recall_total += total
                recall_hit += hit
                for mode, (total, hit) in metrics.items():
                    if coverage is not None and total:
                        note[mode, "eligible"] += 1
                        note[mode, "full"] += int(hit == total)
                    for group in {"all", label, label.split(":")[0]}:
                        k = (mode, group)
                        c = groups[k]
                        if not total:
                            c["empty"] += 1
                            continue
                        c["characters"] += total
                        c["covered"] += hit
                        c[
                            "full" if hit == total else "partial" if hit else "missed"
                        ] += 1
                        flags.add((k, "eligible_notes"))
                        if hit < total:
                            flags.add((k, "affected_notes"))
            if coverage is not None:
                # A note with no eligible targets stays in the note denominator.
                row = []
                for mode in ("core", "annotation"):
                    full, eligible = note[mode, "full"], note[mode, "eligible"]
                    row.extend((full, eligible, int(full < eligible), 1))
                coverage.append(row)
            for k, flag in flags:
                groups[k][flag] += 1
            # Precision and redaction count unique positions, even for nested spans.
            tp = int((predicted & annotated).sum())
            pp = int(predicted.sum())
            gold = int(annotated.sum())
            # Original evaluator sums non-gold pieces separately per prediction.
            historical = sum(
                e - b - int(annotated[b:e].sum())
                for b, e in ((s["begin"], s["end"]) for s in predictions[key])
            )
            counts.append(
                [
                    recall_hit,
                    recall_total,
                    tp,
                    pp,
                    historical,
                    len(text) - gold,
                    pp - tp,
                    len(text) - gold,
                ]
            )
        matrix = np.asarray(counts, dtype=np.int64)
        names = [
            "overall_recall" if self.annotation_only else "core_pii_recall",
            "annotation_precision",
            "non_pii_redaction_rate",
            "unique_non_pii_redaction_rate",
        ]
        rates = {}
        for name, (a, b) in zip(names, matrix.sum(axis=0).reshape(-1, 2).tolist()):
            rates[name] = {"numerator": a, "denominator": b, "estimate": ratio(a, b)}
        entities = []
        for (mode, group), c in sorted(groups.items()):
            n = c["full"] + c["partial"] + c["missed"]
            entities.append(
                {
                    "measure": mode,
                    "label": group,
                    "eligible_entities": n,
                    "empty_targets": c["empty"],
                    "full": c["full"],
                    "partial": c["partial"],
                    "missed": c["missed"],
                    "full_recall": ratio(c["full"], n),
                    "overlap_recall": ratio(c["full"] + c["partial"], n),
                    "characters": c["characters"],
                    "missed_characters": c["characters"] - c["covered"],
                    "character_recall": ratio(c["covered"], c["characters"]),
                    "eligible_notes": c["eligible_notes"],
                    "affected_notes": c["affected_notes"],
                    "fraction_all_notes": ratio(c["affected_notes"], len(self.docs)),
                    "fraction_eligible_notes": ratio(
                        c["affected_notes"], c["eligible_notes"]
                    ),
                }
            )
        return {"rates": rates, "entities": entities}, matrix


def add_benchmark(parser):
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--documents", type=int, required=True)
    parser.add_argument("--annotation-only", action="store_true")
    parser.add_argument("--expected-non-pii", type=int)
    parser.add_argument("--output", type=Path, required=True)


def write_report(path, report):
    encoded = json.dumps(report, indent=2, allow_nan=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        stream.write(encoded + "\n")


def process(docs, raw, metadata):
    from .postprocess import post_process

    if metadata and not any(doc.get("metadata") for doc in docs.values()):
        raise ValueError("No input metadata available")
    return {
        key: post_process(
            spans,
            docs[key]["text"],
            docs[key].get("metadata") if metadata else None,
            doc_id=key,
        )
        for key, spans in raw.items()
    }


def stages(benchmark, directory):
    raw = benchmark.predictions(directory / "raw.jsonl")
    yield "raw", raw, False
    for stage in ("nometa", "meta"):
        replay = process(benchmark.docs, raw, stage == "meta")
        path = directory / f"by_doc.{stage}.jsonl"
        if path.exists():
            saved = benchmark.predictions(path)

            def signature(spans):
                return sorted((s["begin"], s["end"], s["label"]) for s in spans)

            if any(signature(saved[k]) != signature(replay[k]) for k in saved):
                raise ValueError(f"{stage} replay differs from saved spans")
        yield stage, replay, path.exists()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_benchmark(parser)
    parser.add_argument("--source", action="append", default=[], metavar="MODEL=JSONL")
    parser.add_argument(
        "--stages", action="append", default=[], metavar="MODEL=RUN_DIRECTORY"
    )
    parser.add_argument("--pair", nargs=2, action="append", default=[])
    parser.add_argument("--family-size", type=int)
    parser.add_argument("--joint-sites", type=int)
    parser.add_argument("--replicates", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20260821)
    parser.add_argument(
        "--reference", type=Path, help="Original bootstrap estimates.csv"
    )
    args = parser.parse_args(argv)
    benchmark = Benchmark.load(
        args.input, args.bundle, args.documents, args.annotation_only
    )
    results, matrices = {}, {}
    if not (args.source or args.stages):
        parser.error("Provide --source or --stages")

    def record(name, predictions):
        if name in results:
            parser.error("Duplicate alias")
        results[name], matrices[name] = benchmark.score(predictions)
        denominator = results[name]["rates"]["non_pii_redaction_rate"]["denominator"]
        if args.expected_non_pii is not None and denominator != args.expected_non_pii:
            raise ValueError("Unexpected non-PII denominator")

    for replay, sources in [(False, args.source), (True, args.stages)]:
        for source in sources:
            name, _, path = source.partition("=")
            if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.@+-]*", name) or not path:
                parser.error("Supply public model aliases and paths")
            if replay:
                for stage, predictions, verified in stages(benchmark, Path(path)):
                    alias = f"{name}@{stage}"
                    record(alias, predictions)
                    results[alias]["verified_against_saved_stage"] = verified
            else:
                record(name, benchmark.predictions(path))
    bootstrap = intervals(
        results,
        matrices,
        pairs=args.pair,
        family_size=args.family_size,
        joint_sites=args.joint_sites,
        replicates=args.replicates,
        seed=args.seed,
    )
    if args.reference:
        check_reference(
            results, args.reference, args.documents, args.replicates, args.seed
        )
    write_report(
        args.output,
        {
            "documents": args.documents,
            "systems": results,
            "bootstrap": bootstrap,
            "checked_reference": bool(args.reference),
        },
    )


if __name__ == "__main__":
    main()
