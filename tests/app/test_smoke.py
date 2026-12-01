"""Smoke: mọi module của package import được (không chạy pipeline)."""

import importlib
import pkgutil

import paper_priority


def test_import_all_modules() -> None:
    names = [m.name for m in pkgutil.walk_packages(paper_priority.__path__, "paper_priority.")]
    for name in names:
        importlib.import_module(name)
    assert "paper_priority.app.main" in names
