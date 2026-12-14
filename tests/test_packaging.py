"""Packaging hygiene: pinned dependencies, one source of truth, Python 3.12."""

from __future__ import annotations

import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _project() -> dict[str, object]:
    return tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]


def _requirements() -> set[str]:
    lines = (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
    return {line.strip() for line in lines if line.strip() and not line.startswith("#")}


def test_requires_python_312() -> None:
    assert _project()["requires-python"] == ">=3.12"


def test_every_runtime_dependency_is_pinned() -> None:
    for dependency in _project()["dependencies"]:
        assert "==" in dependency, f"{dependency} is not pinned"


def test_requirements_txt_matches_pyproject() -> None:
    assert _requirements() == set(_project()["dependencies"])


def test_dev_dependencies_are_pinned_too() -> None:
    extras = _project()["optional-dependencies"]
    assert extras["dev"]
    for dependency in extras["dev"]:
        assert "==" in dependency, f"{dependency} is not pinned"


def test_readme_documents_the_offline_entry_points() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for expected in ("python main.py --demo", "python main.py --check", "pytest", "ruff"):
        assert expected in readme
