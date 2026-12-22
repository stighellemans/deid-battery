"""Reconstruct precision and coverage from an approved text-free battery count export."""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from deid_schema.taxonomy import ENTITY_LABELS

from .study import ratio, write_report
from .study_intervals import check_reference, intervals

PAIR = ("synthetic@meta", "uza@meta")


def distinct_counts(gold, overflow):
    """Count nested gold once. Reject crossing ranges with unknown joint coverage."""
    outer = []
    for b, e, hit in sorted(gold, key=lambda x: (x[0], -x[1])):
        if not (0 <= b < e and 0 <= hit <= e - b):
            raise ValueError("Invalid annotation count")
        if outer and b < outer[-1][1]:
            left, right, total = outer[-1]
            if e > right or hit > total or (e - b - hit) > (right - left - total):
                raise ValueError("Crossing or inconsistent gold ranges")
            continue
        outer.append((b, e, hit))

    def outside(b, e):
        return e - b - sum(max(0, min(e, y) - max(b, x)) for x, y, _ in outer)

    merged = []
    for b, e, n in sorted(overflow):
        if not (0 <= b < e and n > 0 and outside(b, e) == n):
            raise ValueError("Inconsistent non-PII detail")
        if merged and b <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(e, merged[-1][1]))
        else:
            merged.append((b, e))
    return (
        sum(h for _, _, h in outer),
        sum(outside(b, e) for b, e in merged),
        sum(e - b for b, e, _ in outer),
    )


def counts(rows):
    gold, overflow = [], []
    core_hit = core_total = full = eligible = whole = 0
    signature = []
    for row in rows:
        kind = row["row_kind"]
        if kind == "gold_span":
            r = row["gold_range"]
            a, c = row["overall_recall"], row["core_pii_recall"]
            if (
                a["total_chars"] != r["end"] - r["begin"]
                or not 0 <= c["covered_chars"] <= c["total_chars"] <= a["total_chars"]
            ):
                raise ValueError("Invalid character totals")
            gold.append((r["begin"], r["end"], a["covered_chars"]))
            signature.append(
                (r["begin"], r["end"], row["gold_label"], c["total_chars"])
            )
            core_hit += c["covered_chars"]
            core_total += c["total_chars"]
            eligible += int(c["total_chars"] > 0)
            full += int(0 < c["total_chars"] == c["covered_chars"])
            whole += int(a["total_chars"] == a["covered_chars"])
        elif kind == "non_pii_redaction":
            r = row["prediction_range"]
            overflow.append((r["begin"], r["end"], row["non_pii_redacted_chars"]))
        else:
            raise ValueError("Unknown count row")
    tp, fp, gold_size = distinct_counts(gold, overflow)
    return (
        sorted(signature),
        gold_size,
        sum(n for _, _, n in overflow),
        [
            core_hit,
            core_total,
            tp,
            tp + fp,
            full,
            eligible,
            int(full < eligible),
            1,
            whole,
            len(gold),
            int(whole < len(gold)),
            1,
        ],
    )


def grouped_entities(grouped):
    result = defaultdict(Counter)
    for rows in grouped.values():
        affected = set()
        present = set()
        for row in rows:
            if row["row_kind"] != "gold_span":
                continue
            label = row["gold_label"]
            if label not in ENTITY_LABELS:
                raise ValueError("Invalid gold label")
            for mode, metric in (
                ("core", "core_pii_recall"),
                ("annotation", "overall_recall"),
            ):
                n = row[metric]["total_chars"]
                hit = row[metric]["covered_chars"]
                if n == 0:
                    continue
                key = (mode, label)
                present.add(key)
                if hit < n:
                    affected.add(key)
                result[key][
                    "complete" if hit == n else "partial" if hit else "missed"
                ] += 1
        for key in affected:
            result[key]["affected"] += 1
        for key in present:
            result[key]["eligible"] += 1
    return [
        {
            "measure": k[0],
            "label": k[1],
            "full": c["complete"],
            "partial": c["partial"],
            "missed": c["missed"],
            "affected_notes": c["affected"],
            "eligible_notes": c["eligible"],
        }
        for k, c in sorted(result.items())
    ]


def summarize(matrices, metrics, pairs, replicates, family=None):
    results = {}
    for name, matrix in matrices.items():
        rates = {}
        for metric, (hit, n) in zip(
            metrics, matrix.sum(0).reshape(-1, 2).tolist(), strict=True
        ):
            rates[metric] = {
                "numerator": hit,
                "denominator": n,
                "estimate": ratio(hit, n),
            }
        results[name] = {"rates": rates}
    boot = intervals(
        results,
        matrices,
        pairs=pairs,
        replicates=replicates,
        family_size=family,
        joint_sites=3 if family else None,
    )
    return {"systems": results, "bootstrap": boot}


def metadata_effect(matrices):
    pairs = [(name, name.replace("@meta", "@nometa")) for name in PAIR]
    required = [source for pair in pairs for source in pair]
    if not set(required).issubset(matrices):
        raise ValueError("Need both metadata conditions for both Dutch systems")
    return summarize(
        {name: matrices[name][:, :4] for name in required},
        ["core_pii_recall", "annotation_precision"],
        pairs,
        10000,
    )


def analyze(raw, documents, replicates, *, metadata=False):
    payload = json.loads((raw / "quantity_payload.json").read_text())
    if any(payload["skipped_predictions"].values()):
        raise ValueError("Export contains skipped predictions")
    ids = sorted(
        {
            str(r["document_id"])
            for src in payload["results"]
            for r in src["result"]["details"]
        }
    )
    if len(ids) != documents:
        raise ValueError("Cannot recover the full set of notes")
    with (raw / "summary.csv").open() as f:
        totals = {
            r["annotation_id"]: int(r["non_pii_redacted_chars"])
            for r in csv.DictReader(f)
        }
    matrices = {}
    groups = {}
    reference = None
    controls = (
        {name.replace("@meta", "@nometa") for name in PAIR} if metadata else set()
    )
    for src in payload["results"]:
        name = src["annotation_id"]
        if not name.endswith("@meta") and name not in controls:
            continue
        if name in matrices or not re.fullmatch(
            r"[a-zA-Z0-9][a-zA-Z0-9_.+-]*@(?:no)?meta", name
        ):
            raise ValueError("Duplicate system")
        grouped = defaultdict(list)
        for row in src["result"]["details"]:
            grouped[str(row["document_id"])].append(row)
        signatures, gold, overflow, values = zip(
            *(counts(grouped[k]) for k in ids), strict=True
        )
        if reference is not None and signatures != reference:
            raise ValueError("Unpaired references")
        reference = signatures
        if (
            sum(gold) != payload["gold_character_summary"]["pii_chars"]
            or sum(overflow) != totals[name]
        ):
            raise ValueError("Failed to reproduce archived counts")
        matrices[name] = np.asarray(values, dtype=np.int64)
        if name in PAIR:
            groups[name] = grouped_entities(grouped)
    if not set(PAIR).issubset(matrices):
        raise ValueError("Need both Dutch systems")
    main = summarize(
        {k: v[:, :4] for k, v in matrices.items() if k not in controls},
        ["core_pii_recall", "annotation_precision"],
        [PAIR],
        10000,
    )
    check_reference(
        main["systems"], raw / "bootstrap/estimates.csv", documents, 10000, 20260821
    )
    if metadata:
        effect = metadata_effect(matrices)
        check_reference(
            effect["systems"],
            raw / "bootstrap/estimates.csv",
            documents,
            10000,
            20260821,
        )
        main["metadata_effect"] = effect
    pair = summarize(
        {k: matrices[k][:, :4] for k in PAIR},
        ["core_pii_recall", "annotation_precision"],
        [PAIR],
        replicates,
        9,
    )
    for start, label in ((4, "core"), (8, "annotation")):
        main[label] = summarize(
            {k: matrices[k][:, start : start + 4] for k in PAIR},
            ["complete_entities", "notes_with_misses"],
            [PAIR],
            10000,
        )
    main["entities"] = groups
    main["sensitivity"] = pair
    main["documents"] = documents
    return main


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--documents", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--replicates", type=int, default=100000)
    parser.add_argument("--metadata-effect", action="store_true")
    args = parser.parse_args()
    write_report(
        args.output,
        analyze(
            args.raw, args.documents, args.replicates, metadata=args.metadata_effect
        ),
    )


if __name__ == "__main__":
    main()
