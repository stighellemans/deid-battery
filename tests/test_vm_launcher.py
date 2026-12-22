"""Exercise the shell boundary independently of the source checkout layout."""

import os
import shutil
import subprocess
import sys
from pathlib import Path


def test_private_launcher_defaults_to_check(tmp_path):
    base = Path(__file__).resolve().parents[1]
    command = tmp_path / "scripts/study_terminal.sh"
    command.parent.mkdir()
    shutil.copyfile(base / "scripts/study_terminal.sh", command)
    for folder in ["deid_battery", "deployment"]:
        (tmp_path / folder).symlink_to(base / folder)
    active = tmp_path / "home/Desktop/admin/deid-battery"
    active.mkdir(parents=True)
    (active / "input.jsonl").write_text("do not read in check")
    env = dict(
        os.environ,
        HOME=str(tmp_path / "home"),
        DEID_PYTHON=sys.executable,
        DEID_SITE="hospital",
        DEID_ROOT=str(active),
        DEID_ASSETS=str(tmp_path / "bundle"),
    )

    def call():
        return subprocess.run(
            ["bash", str(command)],
            cwd=tmp_path,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )

    ok = call()
    assert ok.returncode == 0
    assert "Inventaris klaar" in ok.stdout and "input=1" in ok.stdout
    assert not list(tmp_path.rglob("done.json"))
    (tmp_path / "bundle").mkdir()
    (tmp_path / "bundle/SHA256SUMS").write_text("0" * 64 + "  missing.pt\n")
    bad = call()
    assert bad.returncode == 2 and "Pakketcontrole" in bad.stdout
