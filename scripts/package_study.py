"""Make a source-only ZIP from committed study code and the paper schema."""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

SCHEMA = "cfa99eb04e7884a13e05df27f942fa03855f4209"
FILES = (
    "LICENSE",
    "docs/study.md",
    "docs/paper_reproducibility.md",
    "deployment/hospital-models.sha256",
    "deid_battery/__init__.py",
    "deid_battery/checkpoint.py",
    "deid_battery/metadata.py",
    "deid_battery/progress.py",
    "deid_battery/postprocess.py",
    "deid_battery/schema.py",
    "deid_battery/pseudonymization_eval.py",
    "deid_battery/runners/__init__.py",
    "deid_battery/runners/phase_timing.py",
    "deid_battery/runners/robbert.py",
    "deid_battery/_vendor/VENDORED.json",
    "deid_battery/_vendor/evaluation/__init__.py",
    "deid_battery/_vendor/evaluation/pseudonymization_evaluation.py",
    "deid_battery/_vendor/post_process/VENDORED.json",
    "deid_battery/_vendor/post_process/date_pseudonyms.py",
    "deid_battery/_vendor/post_process/post_process.py",
    "tests/test_predicted_pseudonymization.py",
    "tests/test_robbert_batching.py",
)


def git(repo, *args):
    return subprocess.check_output(["git", "-C", str(repo), *args])


def package(schema, output):
    root = Path(__file__).resolve().parents[1]
    revision = git(root, "rev-parse", "HEAD").decode().strip()
    modules = (
        git(
            root,
            "ls-tree",
            "-r",
            "--name-only",
            revision,
            "--",
            "deid_battery",
            "tests",
        )
        .decode()
        .splitlines()
    )
    study = [
        p
        for p in modules
        if p.endswith(".py")
        and p.startswith(("deid_battery/study", "tests/test_study"))
    ]
    sources = {p: git(root, "show", f"{revision}:{p}") for p in (*FILES, *study)}
    for module in ("__init__", "taxonomy", "normalize", "models", "validate"):
        path = f"deid_schema/{module}.py"
        sources[path] = git(schema, "show", f"{SCHEMA}:src/{path}")
    sources["VERSIONS.txt"] = (
        f"deid-battery {revision}\ndeid-schema {SCHEMA}\n".encode()
    )
    output.parent.mkdir(exist_ok=True, parents=True)
    with ZipFile(output, "x", compression=ZIP_DEFLATED) as archive:
        for path, content in sources.items():
            archive.writestr("study/" + path, content)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--schema", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    package(args.schema, args.output)
