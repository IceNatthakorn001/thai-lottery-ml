"""The unattended daily job must install exact versions, so a new library release can't break it."""
import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _pins():
    lines = (ROOT / "requirements-ci.txt").read_text(encoding="utf-8").splitlines()
    return {re.split(r"==", l)[0].strip().lower().replace("_", "-"): l for l in lines if l and not l.startswith("#")}


def test_every_dependency_is_pinned_exactly():
    deps = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["dependencies"]
    pins = _pins()
    for dep in deps + ["pytest"]:
        name = re.split(r"[<>=!\[ ]", dep)[0].lower().replace("_", "-")
        assert name in pins and "==" in pins[name], f"{name} not pinned in requirements-ci.txt"


def test_update_workflow_installs_the_lock_file():
    wf = (ROOT / ".github/workflows/update.yml").read_text(encoding="utf-8")
    assert "pip install -r requirements-ci.txt" in wf and "--no-deps" in wf
