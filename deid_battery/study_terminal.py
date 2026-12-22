"""Private VM runner for the Dutch revision. Only fixed status messages reach the terminal."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1]
# Fingerprints of the two cohort totals and each paired published metric.
# Store no underlying clinical results in this distribution.
ANCHORS = {
    "hospital": [
        "ae67b1bd432195bd0b94ea5d68689437b021f62c1a86005829df43fb7bef5402",
        "c03958a78074ec96021aac6d596e8215d802a33409fbd74bc86adae245e15d2c",
        "99a2368f988d057877c63d93477e9b6bf6bba3b8a2a556249cb4a0f50aee8ab7",
    ],
    "primary-care": [
        "4a96c726f4f3f257473449ee739a84440945e7341ffd637b63191d8558942243",
        "4a5f82e2aa5e3f013e23beab290d396979f6bef2dedfcf14b639f06bb455afd5",
        "871de7bfa1d185aaeceeeb7733ab4f0c02dab7a18e1bc0707308378c5004d3d1",
    ],
    "synthetic": [
        "baf9e6ac2f3e208f8204dd1801518c35c9dc05f484faa138bfb135c30b05cd77",
        "a0ae546e73a124000be813e4dd36f3bf18cf2b55146af4c71b05f47f6477a140",
        "8b0e4644bf33df783b57528149915e0fc09cb2c9f002744b62bc2ef04a783c2a",
    ],
}
DUTCH = ("synthetic", "uza")
MATCHED = "0aa8f9e9b661c17e1c794a2356539cf9c9181293d34e9613756a793d0322ac1d"
MATCHED_WEIGHTS = "bfb1f7fd74d242501f99e18690c1b8d36539cec4e2833a7fd5dfbf3dcadc8a04"
REVISION = "1164b2df6d3ceb1735900c839da8de9bad1a99f9"
TOKENIZER = {
    "config.json": "7b00cdbabf2d3c3e10d6fbbf752acd224e92fe0887e5ac1f0485b90b779eac5d",
    "merges.txt": "cf83785420e37100ba5bb6dfb3af4adcfa9bcc81c7cdc59bb68843ff7e2e823f",
    "special_tokens_map.json": "8293ae960b0a0852d4d3813118030a1149a3ed9fe37bc2e1e7b3c2e62eb2d4b7",
    "tokenizer.json": "5f827ddfba44a02bdac4a8619166ee5cef80bf420396729ca373bd5612edc2d6",
    "tokenizer_config.json": "3a40c2212f1f261462a4604781d1c8984090a7d9467ff6f3ad6d945d4d76ca64",
    "vocab.json": "058eebb53079923475636d45236b5b354e2bcd7ef1e94111acdb7e4f10532d8d",
}


def assets(root, site, encoder=None, matched=None):
    from .study_scores import digest

    lock = (PACKAGE / "deployment/hospital-models.sha256").read_text().splitlines()
    expected = {Path(p).parent.name: h for h, p in (line.split() for line in lock)}
    candidates = {
        "uza": [root / "models/uza" / name for name in ("model.pt", "uza_model.pt")],
        "synthetic": [
            root / "models/synthetic" / name for name in ("best.pt", "synth_model.pt")
        ],
    }
    # Never look for a hospital weight outside the selected deployment.
    if site != "primary-care":
        expected["matched"] = MATCHED
        candidates["matched"] = [matched or PACKAGE / "matched.pt"]
    else:
        candidates.pop("uza")
    found = {}
    for model, paths in candidates.items():
        for path in paths:
            allowed = {expected[model]}
            if model == "matched":
                allowed.add(MATCHED_WEIGHTS)
            if path.is_file() and digest(path) in allowed:
                found[model] = path
                break
    cache = Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface"))
    snapshot = (
        cache
        / "hub/models--DTAI-KULeuven--robbert-2023-dutch-base/snapshots"
        / REVISION
    )
    folders = (
        [encoder]
        if encoder
        else [PACKAGE / "robbert-config", root / "models/robbert-config", snapshot]
    )
    config = next(
        (
            path
            for path in folders
            if all(
                (path / name).is_file() and digest(path / name) == sha
                for name, sha in TOKENIZER.items()
            )
        ),
        None,
    )
    return found, config


def deployment_view(root, view, models):
    """Provide one read-only input layout without touching the old deployment."""
    view.mkdir()
    for name in ("input.jsonl", "evaluation_bundle", "out/analysis/raw"):
        source = root / name
        if source.exists():
            (view / name).parent.mkdir(parents=True, exist_ok=True)
            (view / name).symlink_to(source.resolve())
    for name in models:
        if name == "matched":
            continue
        candidates = [root / "out/runs" / name, root / "out" / name]
        available = {
            p.resolve()
            for p in candidates
            if any(
                (p / f).is_file()
                for f in ("raw.jsonl", "by_doc.meta.jsonl", "by_doc.nometa.jsonl")
            )
        }
        if len(available) > 1:
            raise ValueError("ambiguous deployment")
        if available:
            dest = view / "out/runs" / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.symlink_to(available.pop())


def fingerprint(values):
    return hashlib.sha256(
        json.dumps(values, separators=(",", ":")).encode()
    ).hexdigest()


def verify_cohort(site, report, counts=False):
    for i, metric in enumerate(("core_pii_recall", "non_pii_redaction_rate"), start=1):
        if counts and i == 2:
            continue
        rows = [report["systems"][name + "@meta"]["rates"][metric] for name in DUTCH]
        if (
            fingerprint([[r["numerator"], r["denominator"]] for r in rows])
            != ANCHORS[site][i]
        ):
            raise ValueError("submitted counts differ")


def preflight(view, info, site):
    from .study import Benchmark
    from .study_site import SITES

    if not (info["input"] and info["bundle"]):
        raise ValueError("no input")
    bench = Benchmark.load(
        view / "input.jsonl", view / "evaluation_bundle", SITES[site]
    )
    check, _ = bench.score({key: [] for key in bench.docs})
    sizes = tuple(
        check["rates"][k]["denominator"]
        for k in ("core_pii_recall", "non_pii_redaction_rate")
    )
    if ANCHORS[site][0] != fingerprint(sizes):
        raise ValueError("wrong site")
    return sizes[1]


def reuse_curve(source, site, view, scores, models):
    """Reuse only a completed local CPU pair. The new run recomputes all reports."""
    from .study_scores import digest
    from .study_site import SITES

    area = Path.home() / "meddeid-revision-results"
    if (
        source.is_symlink()
        or source.resolve().parent != area.resolve()
        or not source.name.startswith(site + "-curve-")
    ):
        raise ValueError("unexpected source")

    def local_file(path):
        if not path.is_file() or path.is_symlink():
            raise ValueError("missing or redirected file")
        return path

    done = json.loads(local_file(source / "done.json").read_text())
    if (
        done["mode"] != "curve"
        or done["site"] != site
        or done["notes"] != SITES[site]
        or "grid.json" not in done["reports"]
    ):
        raise ValueError("incomplete curve")
    for folder in (source / "private", source / "private/scores", source / "review"):
        if folder.is_symlink():
            raise ValueError("redirected source")
    grid = local_file(source / "review/grid.json")
    input_hash = digest(view / "input.jsonl")
    for name in DUTCH:
        folder = source / "private/scores" / name
        if folder.is_symlink():
            raise ValueError("redirected scores")
        meta = json.loads(local_file(folder / "run.json").read_text())
        required = {
            "format": 1,
            "documents": SITES[site],
            "device": "cpu",
            "max_length": 512,
            "overlap": 64,
            "batch_size": 8,
            "encoder_files": TOKENIZER,
            "checkpoint_sha256": digest(models[name]),
            "input_sha256": input_hash,
            "scores_sha256": digest(local_file(folder / "scores.jsonl")),
        }
        if any(meta.get(k) != v for k, v in required.items()):
            raise ValueError("incompatible scores")
        local_file(folder / "raw.jsonl")
    # Keep one private set of scores. Only the two expected subfolders are linked.
    scores.mkdir(mode=0o700)
    for name in DUTCH:
        (scores / name).symlink_to(
            (source / "private/scores" / name).resolve(), target_is_directory=True
        )
    return json.loads(grid.read_text())


def capture(view, scores, models, encoder, say, *, full, reused=False):
    names = () if reused else DUTCH
    for name in (*names, "matched") if full else names:
        say("CPU " + name)
        subprocess.run(
            [
                sys.executable,
                "-m",
                "deid_battery.study_scores",
                "--input",
                str(view / "input.jsonl"),
                "--checkpoint",
                str(models[name]),
                "--encoder",
                str(encoder),
                "--device",
                "cpu",
                "--batch-size",
                "8",
                "--profile",
                "--output",
                str(scores / name),
            ],
            cwd=PACKAGE,
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )


def coverage_report(bench, sources):
    """Pointwise paired intervals for complete entities and notes with any miss."""
    import numpy as np

    from .study_counts import summarize

    matrices = {}
    for model, predictions in sources:
        rows = []
        bench.score(predictions, coverage=rows)
        matrices[model + "@meta"] = np.asarray(rows, dtype=np.int64)
    pairs = [("synthetic@meta", "uza@meta")]
    if "matched@meta" in matrices:
        pairs.extend(("matched@meta", name + "@meta") for name in DUTCH)
    report = {"documents": len(bench.docs)}
    for offset, level in ((0, "core"), (4, "annotation")):
        report[level] = summarize(
            {name: m[:, offset : offset + 4] for name, m in matrices.items()},
            ["complete_entities", "notes_with_misses"],
            pairs,
            10000,
        )
    return report


def extra_reports(view, private, output, site, full, infer, say, non_pii):
    from . import study, study_curve, study_replacements
    from .schema import write_by_doc
    from .study_site import SITES

    bundle = view / "evaluation_bundle"
    scores = private / "scores"
    bench = study.Benchmark.load(view / "input.jsonl", bundle, SITES[site])
    common = [
        "--input",
        str(view / "input.jsonl"),
        "--bundle",
        str(bundle),
        "--documents",
        str(SITES[site]),
    ]
    guard = ["--expected-non-pii", str(non_pii)]
    paths = {}
    for model in (*DUTCH, "matched") if full else DUTCH:
        folder = view / "out/runs" / model
        path = folder / "by_doc.meta.jsonl"
        if not path.is_file():
            raw = folder / "raw.jsonl"
            if not raw.is_file():
                raw = scores / model / "raw.jsonl"
            path = write_by_doc(
                private / (model + ".jsonl"),
                study.process(bench.docs, bench.predictions(raw), True),
            )
        paths[model] = path

    def paired(models, pairs, size, filename):
        args = [arg for m in models for arg in ("--source", f"{m}@meta={paths[m]}")]
        for a, b in pairs:
            args.extend(["--pair", a + "@meta", b + "@meta"])
        study.main(
            common
            + guard
            + args
            + [
                "--joint-sites",
                "3",
                "--family-size",
                str(size),
                "--replicates",
                "100000",
                "--output",
                str(output / filename),
            ]
        )

    say("Dekking per entiteit en per nota")
    study.write_report(
        output / "coverage.json",
        coverage_report(bench, ((m, bench.predictions(p)) for m, p in paths.items())),
    )
    say("Gepaarde intervallen")
    paired(DUTCH, [DUTCH], 9, "paired.json")
    if full:
        say("Gelijke omvang")
        paired(paths, [("matched", m) for m in DUTCH], 18, "matched-paired.json")
        study.write_report(
            output / "matched-replacements.json",
            study_replacements.compare(bench, bundle, {"matched": paths["matched"]}),
        )
    if infer:
        say("Drempelcurves")
        study_curve.main(
            common
            + guard
            + [
                "--synthetic",
                str(scores / "synthetic"),
                "--uza",
                str(scores / "uza"),
                "--compare-grid",
                "--replicates",
                "20000",
                "--output",
                str(output / "grid.json"),
            ]
        )


def execute(args, say):
    from . import study, study_counts, study_site

    site = args.site
    root = args.root.expanduser().resolve()
    if not root.is_dir():
        say("Geen bronmap. Controleer DEID_ROOT.")
        return 2
    mode = args.mode
    if args.reuse_curve is not None and mode != "full":
        say("Een voorgaande drempelproef kan alleen bij full worden opgegeven.")
        return 2
    infer = mode in ("full", "curve")
    if infer and site == "primary-care":
        say("Alleen heranalyse op de huisarts-VM met dit pakket.")
        return 2
    models, encoder = ({}, None)
    if mode == "check" or infer:
        say("Controle van bestanden en modelversies")
        models, encoder = assets(root, site, args.encoder, args.matched)
    # This view and any reconstructed spans are discarded on return.
    with tempfile.TemporaryDirectory(dir=Path.home()) as scratch:
        view = Path(scratch) / "bron"
        deployment_view(root, view, study_site.MODELS)
        info = study_site.inventory(view, Path(scratch) / "empty")
        if mode == "check":
            for key in ("input", "bundle", "bootstrap", "quantity_payload"):
                say(f"{key}={int(info[key])}")
            for name, state in info["systems"].items():
                if name != "matched":
                    say(
                        name
                        + " "
                        + " ".join(
                            f"{k}={int(state[k])}" for k in ("final", "raw", "rules")
                        )
                    )
            say("modelhash OK = " + (", ".join(sorted(models)) or "geen"))
            say(f"tokenizer={int(encoder is not None)}")
            for lib in ("torch", "transformers", "matplotlib"):
                say(f"{lib}={int(importlib.util.find_spec(lib) is not None)}")
            say("Inventaris klaar. Geen nota geopend.")
            return 0
        if mode == "counts":
            if not (info["quantity_payload"] and info["bootstrap"]):
                say("Tellingen of referentie ontbreken.")
                return 2
        else:
            if infer and (
                not set(DUTCH).issubset(models)
                or encoder is None
                or (mode == "full" and "matched" not in models)
            ):
                say(
                    "Vereiste modellen of tokenizer ontbreken of hash wijkt af. Gebruik check."
                )
                return 2
            if mode == "saved" and any(
                not (info["systems"][m]["final"] or info["systems"][m]["raw"])
                for m in DUTCH
            ):
                say(
                    "Beide Nederlandse systemen zijn vereist. Controleer counts of full."
                )
                return 2
            say("Controle van testset en noemers")
            non_pii = preflight(view, info, site)
        area = Path.home() / "meddeid-revision-results"
        if area.is_symlink():
            raise ValueError("unsafe destination")
        area.mkdir(mode=0o700, exist_ok=True)
        run = Path(tempfile.mkdtemp(prefix=site + "-" + mode + "-", dir=area))
        private = run / "private"
        private.mkdir(mode=0o700)
        output = run / "review"
        say("Lokale uitvoer ~/meddeid-revision-results/" + run.name)
        if mode == "counts":
            say("Controle van tellingen")
            counts = study_counts.analyze(
                view / "out/analysis/raw", study_site.SITES[site], 100000
            )
            verify_cohort(site, counts, True)
            study.write_report(output / "counts.json", counts)
        else:
            scores = private / "scores"
            reuse = args.reuse_curve is not None
            if reuse:
                say("Controle van de eerdere CPU-scores")
                prior_grid = reuse_curve(args.reuse_curve, site, view, scores, models)
            if infer:
                capture(
                    view,
                    scores,
                    models,
                    encoder,
                    say,
                    full=mode == "full",
                    reused=reuse,
                )
            say("Heranalyse en controle van de oorspronkelijke cijfers")
            study_site.main(
                [
                    "--site",
                    site,
                    "--root",
                    str(view),
                    "--scores-root",
                    str(scores),
                    "--output",
                    str(output),
                    "--family-size",
                    "9",
                ]
            )
            estimates = json.loads((output / "estimates.json").read_text())
            verify_cohort(site, estimates)
            if not estimates["checked_reference"]:
                say(
                    "Alleen de twee oorspronkelijke puntmetingen gecontroleerd. Bootstrapreferentie ontbreekt."
                )
            extra_reports(
                view, private, output, site, mode == "full", infer, say, non_pii
            )
            if reuse:
                if json.loads((output / "grid.json").read_text()) != prior_grid:
                    raise ValueError("recomputed grid differs")
                say("De volledige drempelvergelijking is identiek.")
        incomplete = [
            m
            for m in study_site.MODELS
            if m != "matched" and not info["systems"][m]["final"]
        ]
        if mode != "counts":
            incomplete = [
                m for m in incomplete if m + "@meta" not in estimates["systems"]
            ]
            if incomplete:
                say("Ontbrekende vergelijkingsmodellen " + ", ".join(incomplete))
        study.write_report(
            run / "done.json",
            {
                "site": site,
                "mode": mode,
                "notes": study_site.SITES[site],
                "reports": sorted(p.name for p in output.glob("*.json")),
                "missing_final": incomplete if mode != "counts" else None,
                "bootstrap_reference": info["bootstrap"],
                "reused_curve": args.reuse_curve is not None,
            },
        )
        say("Klaar. Controleer review binnen de VM. Geen automatische export.")
        return 0


def main():
    os.umask(0o077)
    os.environ.update(
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        TOKENIZERS_PARALLELISM="false",
        MPLBACKEND="Agg",
        PYTHONDONTWRITEBYTECODE="1",
    )
    # Keep library messages, exceptions, paths and source excerpts off the screen.
    with (
        os.fdopen(os.dup(1), "w", encoding="utf-8") as terminal,
        open(os.devnull, "w") as sink,
    ):
        os.dup2(sink.fileno(), 1)
        os.dup2(sink.fileno(), 2)

        def say(message):
            print(message, file=terminal, flush=True)

        parser = argparse.ArgumentParser()
        parser.add_argument(
            "mode", choices=("check", "saved", "counts", "curve", "full")
        )
        parser.add_argument("--site", choices=tuple(ANCHORS), default="hospital")
        parser.add_argument("--root", type=Path, required=True)
        parser.add_argument("--encoder", type=Path)
        parser.add_argument("--matched", type=Path)
        parser.add_argument("--reuse-curve", type=Path)
        try:
            return execute(parser.parse_args(), say)
        except (KeyboardInterrupt, SystemExit):
            say(
                "Gestopt. Controleer de opdracht. Gebruik check, saved, counts, curve of full."
            )
        except ImportError:
            say("Python-omgeving onvolledig. Controleer de vereisten in START.md.")
        except (ValueError, KeyError, AssertionError):
            say(
                "Validatie gestopt. Controleer de laatste stap, de bronversie en de oorspronkelijke cijfers."
            )
        except subprocess.CalledProcessError:
            say("CPU-stap mislukt. Controleer de offline modelomgeving op de VM.")
        except Exception:  # noqa: BLE001 - prevent disclosure of source excerpts in traceback
            say(
                "Stap mislukt. Controleer de laatste stap en de lokale lees- en schrijfrechten."
            )
        return 1


if __name__ == "__main__":
    sys.exit(main())
