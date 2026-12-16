import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "bench"))
import gate_bakeoff


@pytest.fixture
def status_file(tmp_path, monkeypatch):
    path = tmp_path / "STATUS.json"
    monkeypatch.setattr(gate_bakeoff, "STATUS", path)
    return path


@pytest.mark.parametrize("url", ["http://127.0.0.1:8302/v1", "http://[::1]:8302/v1"])
def test_running_loopback_endpoint(status_file, url):
    status_file.write_text(json.dumps({"status": "running", "base_url": url, "model": "served"}))
    assert gate_bakeoff.active_endpoint() == (url, "served")
    assert gate_bakeoff.active_endpoint(url + "/", "served") == (url, "served")


@pytest.mark.parametrize(
    ("update", "overrides", "message"),
    [
        ({"status": "starting"}, {}, "running server"),
        ({"status": "stopped"}, {}, "running server"),
        ({"status": "failed"}, {}, "running server"),
        ({"status": None}, {}, "running server"),
        ({"base_url": "http://example.org:8302/v1"}, {}, "HTTP loopback"),
        ({"base_url": "http://127.0.0.1:8302/v1?x=y"}, {}, "HTTP loopback"),
        ({"base_url": "http://127.0.0.1:8302/v1#x"}, {}, "HTTP loopback"),
        ({"base_url": "http://user@127.0.0.1:8302/v1"}, {}, "HTTP loopback"),
        ({"base_url": "http://127.0.0.1:invalid/v1"}, {}, "HTTP loopback"),
        ({}, {"base_url": "http://127.0.0.1:8311/v1"}, "--base-url"),
        ({}, {"model": "other"}, "--model"),
    ],
)
def test_rejects_unapproved_endpoint(status_file, update, overrides, message):
    status = {"status": "running", "base_url": "http://127.0.0.1:8302/v1", "model": "served"}
    status_file.write_text(json.dumps({**status, **update}))
    with pytest.raises(RuntimeError, match=message):
        gate_bakeoff.active_endpoint(**overrides)


@pytest.mark.parametrize(
    ("options", "message"),
    [
        (["--concurrency", "0"], "--concurrency must be between"),
        (["--concurrency", "9"], "--concurrency must be between"),
        (["--extra-body", '{"model":"other"}'], "without a model override"),
    ],
)
def test_rejects_bad_cli_before_loading_leads(status_file, monkeypatch, capsys, options, message):
    status_file.write_text(json.dumps({
        "status": "running", "base_url": "http://127.0.0.1:8302/v1", "model": "served"
    }))
    monkeypatch.setattr(sys, "argv", ["gate_bakeoff.py", *options])
    monkeypatch.setattr(gate_bakeoff, "load_items", lambda: pytest.fail("loaded leads before validation"))
    with pytest.raises(SystemExit) as exc:
        gate_bakeoff.main()
    assert exc.value.code == 2
    assert message in capsys.readouterr().err


def test_either_flag_runs_only_either_items(status_file, monkeypatch, tmp_path):
    status_file.write_text(json.dumps({
        "status": "running", "base_url": "http://127.0.0.1:8302/v1", "model": "served"
    }))
    out = tmp_path / "either.json"
    scored = [("evals", "https://example.com/s", "in", {"name": "s", "links": {}}, "labels")]
    either = [("guardrails", "https://example.com/e", "either", {"name": "e", "links": {"Weights": "https://example.com/e"}}, "labels")]
    monkeypatch.setattr(gate_bakeoff, "load_items", lambda: (scored, either, []))
    monkeypatch.setattr(gate_bakeoff, "cached_read", lambda folder: (lambda url: "page text"))
    monkeypatch.setattr(gate_bakeoff.catalog_gate, "read_pages", lambda lead, read: {"Weights": "page text"})
    monkeypatch.setattr(gate_bakeoff.catalog_gate, "judge", lambda *a, **kw: {
        "verdict": "out", "reason": "not-credible", "reputable": False, "why": "no paper"
    })
    monkeypatch.setattr(sys, "argv", ["gate_bakeoff.py", "--either", "--cache", str(tmp_path / "cache"), "--out", str(out)])
    gate_bakeoff.main()
    saved = json.loads(out.read_text())
    assert [r["key"] for r in saved["rows"]] == ["https://example.com/e"]
    assert saved["rows"][0]["reputable"] is False
    assert saved["rows"][0]["why"] == "no paper"
