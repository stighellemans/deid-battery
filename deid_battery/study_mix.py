"""Decompose a recall gap from previously released group counts, without reading notes."""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

from deid_schema.taxonomy import ENTITY_LABELS

from .study import write_report


def read_site(root, model):
    groups = {}
    with (root / "recall_by_gold_label.csv").open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            label = row["gold_label"]
            if label not in ENTITY_LABELS or label in groups:
                raise ValueError("Invalid label table")
            n = int(row["total_core_pii_chars"])
            recall = float(row[f"{model} (with metadata)"])
            # Historical exports retain at least six decimals. Only invert unambiguous counts.
            hits = round(recall * n)
            if (
                n <= 0
                or n >= 1000000
                or not 0 <= recall <= 1
                or abs(hits / n - recall) > 5.00001e-7
            ):
                raise ValueError("Insufficient precision for core character counts")
            groups[label] = (n, n - hits)
    with (root / "analysis/raw/bootstrap/estimates.csv").open(
        encoding="utf-8-sig"
    ) as f:
        refs = [
            r
            for r in csv.DictReader(f)
            if r["annotation_id"] == model + "@meta"
            and r["metric"] == "core_pii_recall"
        ]
    rate = 1 - sum(m for n, m in groups.values()) / sum(n for n, m in groups.values())
    if len(refs) != 1 or not math.isclose(
        rate, float(refs[0]["estimate"]), abs_tol=1e-12, rel_tol=0
    ):
        raise ValueError("Label counts do not reproduce the archived recall")
    return groups


def decompose(hospital, practice):
    if not hospital or hospital.keys() != practice.keys():
        raise ValueError("Need every label at both sites")
    totals = [sum(n for n, m in s.values()) for s in (hospital, practice)]
    rows = []
    for label in sorted(hospital):
        (n0, m0), (n1, m1) = hospital[label], practice[label]
        w0, w1 = n0 / totals[0], n1 / totals[1]
        r0, r1 = m0 / n0, m1 / n1
        rows.append(
            {
                "label": label,
                "hospital_core": n0,
                "hospital_missed": m0,
                "primary_core": n1,
                "primary_missed": m1,
                "mix_pp": 50 * (w1 - w0) * (r1 + r0),
                "within_label_pp": 50 * (r1 - r0) * (w1 + w0),
                "loss_pp": 100 * (r1 * w1 - r0 * w0),
            }
        )
    sums = {
        k: sum(r[k] for r in rows) for k in ("loss_pp", "mix_pp", "within_label_pp")
    }
    if not math.isclose(
        sums["loss_pp"], sums["mix_pp"] + sums["within_label_pp"], abs_tol=1e-10
    ):
        raise ValueError("Components do not add up")
    return {**sums, "rows": sorted(rows, key=lambda r: -r["loss_pp"])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("hospital", "primary-care", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    write_report(
        args.output,
        {
            m: decompose(read_site(args.hospital, m), read_site(args.primary_care, m))
            for m in ("synthetic", "uza")
        },
    )


if __name__ == "__main__":
    main()
