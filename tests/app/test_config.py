"""PAPER_PRIORITY_KEEP: rỗng = tỷ lệ đã hiệu chỉnh; ngoài (0, 1] là lỗi ngay khi nạp cấu hình."""

import importlib

import pytest

from paper_priority.shared import config


@pytest.fixture
def reload_config(monkeypatch):
    def _reload(keep: str):
        monkeypatch.setenv("PAPER_PRIORITY_KEEP", keep)
        return importlib.reload(config)

    yield _reload
    monkeypatch.undo()
    importlib.reload(config)


def test_keep_override_is_off_when_empty_and_parsed_when_set(reload_config) -> None:
    assert reload_config("").KEEP_OVERRIDE is None
    assert reload_config("0.64").KEEP_OVERRIDE == 0.64


@pytest.mark.parametrize("keep", ["0", "1.2", "-0.5"])
def test_keep_override_outside_the_unit_interval_is_rejected(reload_config, keep) -> None:
    with pytest.raises(ValueError, match="PAPER_PRIORITY_KEEP"):
        reload_config(keep)
