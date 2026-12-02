"""Công tắc PAPER_PRIORITY_SELECT: chỉ nhận rỗng hoặc ems, không đi cùng PAPER_PRIORITY_KEEP."""

import importlib

import pytest

from paper_priority.shared import config


@pytest.fixture
def reload_config(monkeypatch):
    def _reload(**env: str):
        monkeypatch.setenv("PAPER_PRIORITY_KEEP", "")
        monkeypatch.setenv("PAPER_PRIORITY_SELECT", "")
        for name, value in env.items():
            monkeypatch.setenv(f"PAPER_PRIORITY_{name}", value)
        return importlib.reload(config)

    yield _reload
    monkeypatch.undo()
    importlib.reload(config)


def test_select_is_off_by_default_and_on_for_ems(reload_config) -> None:
    assert reload_config().SELECT_EMS is False
    assert reload_config(SELECT="EMS").SELECT_EMS is True


def test_select_rejects_unknown_values_and_the_keep_override(reload_config) -> None:
    with pytest.raises(ValueError, match="empty or 'ems'"):
        reload_config(SELECT="topk")
    with pytest.raises(ValueError, match="cannot be combined"):
        reload_config(SELECT="ems", KEEP="0.6")
