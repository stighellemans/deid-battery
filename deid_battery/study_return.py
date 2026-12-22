"""Prepare, review and combine allowlisted aggregate VM tables. No transfers."""

from __future__ import annotations

import argparse
import contextlib
import csv
import io
import json
import math
import os
import sys
import zipfile
from pathlib import Path

from deid_schema.taxonomy import ENTITY_LABELS

from .study_site import DUTCH, MODELS, SITES
from .study_terminal import verify_cohort

HEADER = (
    "site",
    "documents",
    "run",
    "part",
    "model",
    "reference",
    "measure",
    "label",
    "shift",
    "reference_shift",
    "estimate",
    "low95",
    "high95",
    "sim_low95",
    "sim_high95",
    "bonf_low95",
    "bonf_high95",
    "bh_p",
    "numerator",
    "denominator",
    "draws",
)
MODES = {"full", "saved", "counts", "curve"}
PARTS = {
    "main",
    "stages",
    "paired",
    "matched",
    "matched_paired",
    "entities",
    "replacements",
    "grid",
    "grid_paired",
    "counts",
    "coverage_core",
    "coverage_annotation",
    "counts_core",
    "counts_annotation",
    "counts_paired",
}
ALIASES = {f"{m}@{s}" for m in MODELS for s in ("meta", "raw", "nometa")}
ALIASES.update(f"{m}@meta.{i}" for m in DUTCH for i in range(9))
LABELS = {"all", "Overall", "core", "annotation", *ENTITY_LABELS}
LABELS.update(label.split(":")[0] for label in ENTITY_LABELS)
RATES = {
    "core_pii_recall",
    "annotation_precision",
    "non_pii_redaction_rate",
    "unique_non_pii_redaction_rate",
    "complete_entities",
    "notes_with_misses",
}
ENTITY = {
    "full",
    "partial",
    "missed",
    "affected_notes",
    "eligible_notes",
    "eligible_entities",
    "characters",
    "missed_characters",
}
REPL = {
    "gold_spans",
    "fully_redacted",
    "residual_exposure",
    "single_cover",
    "correct_label_and_cover",
    "transformation_errors",
    "end_to_end_valid",
    "end_to_end_failed",
}
METRICS = (
    RATES
    | REPL
    | {f"{mode}_{key}" for mode in ("core", "annotation") for key in ENTITY}
)
LIMIT = 4 * 1024 * 1024


def number(x):
    if x is None:
        return ""
    if type(x) not in (int, float) or not math.isfinite(x):
        raise ValueError("unexpected value")
    return str(x)


def validate(row):
    site, n, mode, part, model, reference, metric, label, *values = row
    if not (
        len(row) == len(HEADER)
        and n == str(SITES[site])
        and mode in MODES
        and part in PARTS
        and model in ALIASES
        and (not reference or reference in ALIASES)
        and metric in METRICS
        and label in LABELS
    ):
        raise ValueError("unknown field")
    for value in values:
        if value and (len(value) > 30 or number(json.loads(value)) != value):
            raise ValueError("invalid number")


def encode(rows):
    if not rows:
        raise ValueError("empty")
    buf = io.StringIO(newline="")
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(HEADER)
    for row in rows:
        validate(row)
        writer.writerow(row)
    return buf.getvalue().encode()


def generate(root, labels=False):
    def read(path):
        if path.is_symlink() or path.stat().st_size > LIMIT:
            raise ValueError("unexpected report")
        return json.loads(path.read_text(encoding="utf-8"))

    done = read(root / "done.json")
    site, mode = done["site"], done["mode"]
    if mode not in MODES or SITES[site] != done["notes"]:
        raise ValueError("unexpected run")
    folder = root / "review"
    if folder.is_symlink():
        raise ValueError("unexpected directory")

    def report(filename):
        if filename not in done["reports"]:
            raise ValueError("incomplete")
        obj = read(folder / filename)
        if obj["documents"] != SITES[site]:
            raise ValueError("different cohort")
        return obj

    rows = []

    def add(
        part,
        model,
        metric,
        value,
        *,
        label="all",
        ref="",
        a=None,
        b=None,
        info=None,
        draws=None,
    ):
        d = info or {}
        bounds = []
        for key in ("ci", "max_standardized_ci", "bonferroni_ci"):
            bounds.extend(d.get(key) or [None, None])
        numbers = [
            a,
            b,
            value,
            *bounds,
            d.get("exploratory_bh_within_site"),
            d.get("numerator"),
            d.get("denominator"),
            draws,
        ]
        rows.append(
            [
                site,
                str(SITES[site]),
                mode,
                part,
                model,
                ref,
                metric,
                label,
                *map(number, numbers),
            ]
        )

    def rates(part, name, source, shift=None):
        for metric, r in source["rates"].items():
            if metric not in RATES:
                raise ValueError("unexpected measure")
            add(
                part,
                name,
                metric,
                r["estimate"],
                a=shift,
                info=r,
                draws=r.get("valid_draws"),
            )

    def contrasts(part, data):
        for c in data["bootstrap"]["contrasts"]:
            if c["metric"] not in RATES:
                raise ValueError("unexpected difference")
            add(
                part,
                c["a"],
                c["metric"],
                c["difference"],
                ref=c["b"],
                a=c.get("shift_a"),
                b=c.get("shift_b"),
                info=c,
                draws=c["valid_draws"],
            )

    def entities(name, items):
        for r in items:
            if not labels and r["label"] != "all":
                continue
            for key in sorted(ENTITY.intersection(r)):
                add(
                    "entities", name, r["measure"] + "_" + key, r[key], label=r["label"]
                )

    def replacements(data):
        for name, details in data["systems"].items():
            for r in details["summary"]:
                if labels or r["label"] == "Overall":
                    for key in sorted(REPL):
                        add(
                            "replacements",
                            name + "@meta",
                            key,
                            r[key],
                            label=r["label"],
                        )

    main = report("counts.json" if mode == "counts" else "estimates.json")
    verify_cohort(site, main, counts=mode == "counts")
    for name, s in main["systems"].items():
        rates("counts" if mode == "counts" else "main", name, s)
        entities(name, s.get("entities", []))
    if mode == "counts":
        for name, items in main["entities"].items():
            entities(name, items)
        for level in ("core", "annotation"):
            for name, s in main[level]["systems"].items():
                rates("counts_" + level, name, s)
            contrasts("counts_" + level, main[level])
        contrasts("counts_paired", main["sensitivity"])
    else:
        if "coverage.json" in done["reports"]:
            coverage = report("coverage.json")
            for level in ("core", "annotation"):
                for name, s in coverage[level]["systems"].items():
                    rates("coverage_" + level, name, s)
                contrasts("coverage_" + level, coverage[level])
        contrasts("paired", report("paired.json"))
        replacements(report("replacements.json"))
        if "stages.json" in done["reports"]:
            stages = report("stages.json")
            for name, s in stages["systems"].items():
                rates("stages", name, s)
            contrasts("stages", stages)
        if mode == "full":
            name = "matched@meta"
            matched = report("matched.json")["systems"][name]
            rates("matched", name, matched)
            entities(name, matched["entities"])
            contrasts("matched_paired", report("matched-paired.json"))
            replacements(report("matched-replacements.json"))
        if mode in ("curve", "full"):
            grid = report("grid.json")
            for model, points in grid["curves"].items():
                for point in points:
                    rates("grid", model + "@meta", point, point["shift"])
            contrasts("grid_paired", grid)
    table = encode(rows)
    check_table(table)
    return site, mode, table


def prepare(root, labels=False):
    site, mode, table = generate(root, labels)
    name = f"{site}-{mode}" + ("-labels" if labels else "")
    target = root / (name + ".csv")
    with target.open("xb") as file:
        file.write(table)
    return target


def pack(root, labels=False):
    site, mode, table = generate(root, labels)
    name = f"{site}-{mode}" + ("-labels" if labels else "")
    preview = root / (name + ".csv")
    if preview.is_symlink() or preview.read_bytes() != table:
        raise ValueError("reviewed table changed")
    target = root / (name + ".zip")
    with zipfile.ZipFile(target, "x", compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr("results.csv", table)
    return target


def check_table(data):
    """Require one site and run type, original counts and unique, typed rows."""
    records = list(
        csv.reader(io.StringIO(data.decode("utf-8"), newline=""), strict=True)
    )
    if not records or tuple(records[0]) != HEADER or not records[1:]:
        raise ValueError("invalid format")
    rows = records[1:]
    if encode(rows) != data:
        raise ValueError("unexpected content")
    site, _, mode = rows[0][:3]
    systems = {}
    seen = set()
    for row in rows:
        key = tuple(row[:10])
        if row[0] != site or row[2] != mode or key in seen:
            raise ValueError("inconsistent table")
        seen.add(key)
        if row[3] == ("counts" if mode == "counts" else "main"):
            if row[5] or row[7:10] != ["all", "", ""]:
                raise ValueError("unexpected estimate")
            hit, total = map(int, row[18:20])
            if (
                hit < 0
                or total < 0
                or (total and float(row[10]) != hit / total)
                or (not total and row[10])
            ):
                raise ValueError("inconsistent estimate")
            rates = systems.setdefault(row[4], {"rates": {}})["rates"]
            rates[row[6]] = {"numerator": hit, "denominator": total}
    required = {"core_pii_recall", "annotation_precision"}
    if mode != "counts":
        required.update(("non_pii_redaction_rate", "unique_non_pii_redaction_rate"))
    if any(set(s["rates"]) != required for s in systems.values()):
        raise ValueError("incomplete metrics")
    verify_cohort(site, {"systems": systems}, counts=mode == "counts")
    return site, rows


def combine(archives, output):
    sites = {}
    for archive in archives:
        if archive.stat().st_size > LIMIT:
            raise ValueError("large archive")
        with zipfile.ZipFile(archive) as z:
            files = z.infolist()
            if (
                len(files) != 1
                or files[0].filename != "results.csv"
                or files[0].file_size > LIMIT
            ):
                raise ValueError("unexpected archive")
            site, rows = check_table(z.read(files[0]))
        if site in sites:
            raise ValueError("duplicate site")
        sites[site] = rows
    table = encode([r for s in sorted(sites) for r in sites[s]])
    with output.open("xb") as file:
        file.write(table)
    return sorted(sites)


def main(argv=None):
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    cmd = parser.add_subparsers(dest="action", required=True)
    for action in ("prepare", "pack"):
        p = cmd.add_parser(action)
        p.add_argument("run", type=Path)
        p.add_argument("--labels", action="store_true")
    merge = cmd.add_parser("combine")
    merge.add_argument("archives", type=Path, nargs="+")
    merge.add_argument("--output", type=Path, required=True)
    # User-supplied paths and the contents of malformed reports stay off screen.

    try:
        with contextlib.redirect_stderr(io.StringIO()):
            args = parser.parse_args(argv)
        if args.action == "combine":
            sites = combine(args.archives, args.output)
            print("Apart samengebracht per testset – " + ", ".join(sites))
        elif args.action == "prepare":
            name = prepare(args.run, args.labels).name
            print("Controleer lokaal op vrijgave en kleine aantallen – " + name)
        else:
            name = pack(args.run, args.labels).name
            print("Lokaal verpakt, niets verzonden – " + name)
        return 0
    except FileExistsError:
        print("Doel bestaat al. Geen bestand overschreven.")
    except (Exception, SystemExit) as exc:  # noqa: BLE001 - never echo file contents
        if isinstance(exc, SystemExit) and exc.code == 0:
            return 0
        print(
            "Gestopt. Controleer de opdracht, de voltooide run, de tabel en het aantal bestanden per testset."
        )
    return 1


if __name__ == "__main__":
    sys.exit(main())
