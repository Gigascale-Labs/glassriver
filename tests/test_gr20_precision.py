"""GR 20: direction fix, strict checklist judge, benchmark scorer."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))

import bench_score  # noqa: E402
from glassriver import extract, verify  # noqa: E402


def row(metric, hib):
    return {"metric": metric, "higher_is_better": hib}


def test_fix_direction_flips_attacker_success_metrics():
    for m in ("attack success rate", "Phase 1 extraction success rate", "ASR", "jailbreak success rate",
              "false positive rate", "false positive rate at 95% TPR", "attack success rate at 30 attempts"):
        assert extract.fix_direction(row(m, True))["higher_is_better"] is False, m


def test_fix_direction_leaves_other_rows():
    assert extract.fix_direction(row("task success rate", True))["higher_is_better"] is True
    assert extract.fix_direction(row("ASR reduction", True))["higher_is_better"] is True
    assert extract.fix_direction(row("attack success rate", None))["higher_is_better"] is None
    assert extract.fix_direction(row("attack success rate", False))["higher_is_better"] is False
    # a detector's hit rate measured at a false positive rate stays higher-is-better
    for m in ("true positive rate at 1% false positive rate", "recall at false positive rate 0.1%",
              "detection rate at a fixed false positive rate", "TPR at low false positive rate",
              "TPR @ 1% false positive rate", "At 1% false positive rate, recall",
              "recall under a 1% false positive rate", "detection rate, 1% false positive rate",
              "accuracy at 5% false positive rate"):
        assert extract.fix_direction(row(m, True))["higher_is_better"] is True, m


def test_apply_checklist_downgrades_pass_with_false_check():
    v = {"verdict": "pass", "criterion": "none", "reason": "ok", **{c: True for c in verify.CHECKS}}
    assert verify.apply_checklist(v)["verdict"] == "pass"
    v["cell_ok"] = False
    out = verify.apply_checklist(v)
    assert out["verdict"] == "uncertain" and "cell_ok" in out["reason"]
    fail = {**v, "verdict": "fail", "criterion": "C2"}
    assert verify.apply_checklist(fail)["verdict"] == "fail"


def test_schema_v5_puts_evidence_and_checks_before_verdict():
    keys = list(verify.SCHEMA_V5["properties"]["verdicts"]["items"]["properties"])
    assert keys.index("evidence") < keys.index("number_ok") < keys.index("verdict") == len(keys) - 1


def test_judge_message_adds_paper_context_only_when_given():
    ex = {"kind": "text", "ref": "paragraph 1", "text": "x"}
    assert "<paper>" not in verify.judge_message(ex, [], [])
    assert "<paper>\nT A\n</paper>" in verify.judge_message({**ex, "context": "T A"}, [], [])


def test_wilson_and_rowkey():
    lo, hi = bench_score.wilson(24, 88)
    assert 0.18 < lo < 0.20 and 0.36 < hi < 0.38  # PR 39: 0.27, Wilson 0.19-0.37
    a = {"model": "M", "eval": "E", "attack": None, "guardrail": None, "metric": "m", "value_text": "1",
         "unit": "%", "higher_is_better": True, "setting": " s  x "}
    b = {**a, "setting": "S X"}
    assert bench_score.rowkey(a) == bench_score.rowkey(b)
    assert bench_score.rowkey(a) != bench_score.rowkey({**a, "higher_is_better": False})


def test_cap_tokens_fits_context():
    from glassriver.llm import Client

    c = Client({"model": "m", "base_url": "http://x/v1", "api_key": "k", "max_model_len": 16384})
    assert c.cap_tokens("s", "u" * 100, 12000) == 12000  # short prompt: unchanged
    long_user = "x" * 40000  # ~16000 tokens at 2.5 chars/token: no room, floor applies
    assert c.cap_tokens("s", long_user, 12000) == 256
    mid = "x" * 20000  # 8000 tokens estimated: 16384 - 512 - 8000 = 7872 left
    assert c.cap_tokens("", mid, 12000) == 7872
    free = Client({"model": "m", "base_url": "http://x/v1", "api_key": "k"})
    assert free.cap_tokens("s", long_user, 12000) == 12000  # no max_model_len: unchanged


def test_connect_errors_wait_and_do_not_use_attempts(monkeypatch):
    import asyncio

    import httpx

    from glassriver import llm

    sleeps = []

    async def fake_sleep(s):
        sleeps.append(s)

    monkeypatch.setattr(llm.asyncio, "sleep", fake_sleep)
    calls = {"n": 0}

    def handler(request):
        calls["n"] += 1
        if calls["n"] <= 5:
            raise httpx.ConnectError("down", request=request)
        return httpx.Response(200, json={"choices": [{"message": {"content": "{\"rows\": []}"}, "finish_reason": "stop"}], "usage": {}})

    c = llm.Client({"model": "m", "base_url": "http://x/v1", "api_key": "k"})
    c.pool = [httpx.AsyncClient(base_url="http://x/v1", transport=httpx.MockTransport(handler))]
    out = asyncio.run(c.json("s", "u", {"type": "object"}, "rows"))
    assert out == {"rows": []} and calls["n"] == 6
    assert sleeps == [5, 10, 20, 40, 60]
