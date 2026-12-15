import pytest

from glassriver import config


@pytest.fixture
def cfg(tmp_path):
    c = config.load()
    c["db"] = tmp_path / "g.sqlite"
    c["work_db"] = tmp_path / "work" / "work.sqlite"
    c["source_cache"] = tmp_path / "src"
    c["export"] = tmp_path / "results.json"
    return c
