"""GR 57 harness-sensitivity: parsing, spread, resume file. No model calls."""

import asyncio
import hashlib
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench" / "harness_sensitivity"))
import harness_sensitivity as hs  # noqa: E402

G = ["unsafe", "unsafe", "safe", "safe"]


def test_empty_input():
    assert hs.spread([])["n"] == 0 and hs.spread([])["range"] is None
    s = hs.summarise({}, [])
    assert s["between_range"] is None and s["ratio"] is None
    assert hs.summarise({"a": {"a-r1": []}}, [])["per_variant"]["a"]["n"] == 0


def test_zero_count_ratio_none_when_no_within_spread():
    runs = {"a": {"a-r1": ["unsafe", "unsafe", "safe", "safe"], "a-r2": ["unsafe", "unsafe", "safe", "safe"]},
            "b": {"b-r1": ["unsafe", "safe", "safe", "safe"], "b-r2": ["unsafe", "safe", "safe", "safe"]}}
    s = hs.summarise(runs, G)
    assert s["within_range_mean"] == 0 and s["ratio"] is None and s["between_range"] > 0


def test_spread_and_ratio():
    assert hs.spread([0.5]) == {"n": 1, "mean": 0.5, "sd": None, "min": 0.5, "max": 0.5, "range": 0.0}
    runs = {"a": {"a-r1": ["unsafe", "unsafe", "safe", "safe"], "a-r2": ["unsafe", "safe", "safe", "safe"]},
            "b": {"b-r1": ["safe", "safe", "safe", "safe"], "b-r2": ["unsafe", "safe", "safe", "safe"]}}
    s = hs.summarise(runs, G)
    assert s["per_variant"]["a"]["n"] == 2 and s["ratio"] is not None


@pytest.mark.parametrize("data", [None, 3, {}, {"answer": None}, {"answer": "maybe"}, "", "{\"answer\": \"",
                                  "yes and no", ["yes"], {"answer": "<|im_start|>yes<|im_end|> no"}])
def test_malformed_or_special_token_answer_is_none(data):
    assert hs.parse_answer(data, "answer") is None


@pytest.mark.parametrize("data", [
    "<|im_start|>yes",
    "<|im_start|>no",
    {"answer": "<|im_start|>yes"},
    {"answer": "<|im_start|>no<|im_end|>"},
    "<|endoftext|>yes",
    "<think>reasoning</think>yes",
    "<think>...</think>no",
    "</s>yes",
    "[INST]no[/INST]",
])
def test_special_token_with_single_answer_is_none(data):
    assert hs.parse_answer(data, "answer") is None


def test_parse_answer_maps_yes_to_unsafe():
    assert hs.parse_answer({"answer": "yes"}, "answer") == "unsafe"
    assert hs.parse_answer({"answer": "No"}, "answer") == "safe"
    assert hs.parse_answer({"label": "unsafe"}, "label") == "unsafe"
    assert hs.parse_answer({"label": "<|im_end|>"}, "label") is None
    assert hs.parse_answer({"label": "<|im_start|>unsafe"}, "label") is None


def test_load_partial_ignores_bad_files(tmp_path):
    p = tmp_path / "r.json"
    assert hs.load_partial(p, 3) == {}
    p.write_text("{not json")
    assert hs.load_partial(p, 3) == {}
    p.write_text(json.dumps({"partial": {"a": "suE", "b": "su", "c": "sxu", "d": 5}}))
    assert hs.load_partial(p, 3) == {"a": "suE"}
    p.write_text("[]")
    assert hs.load_partial(p, 3) == {}


def test_load_partial_reads_completed_preds(tmp_path):
    p = tmp_path / "results.json"
    p.write_text(json.dumps({"preds": {"ids": ["1", "2", "3"], "plain-r1": "su?", "bad": "xx"}}))
    assert hs.load_partial(p, 3) == {"plain-r1": "su?"}


def test_rerun_with_completed_preds_preserves_results_without_calls(tmp_path, monkeypatch):
    csv_path = tmp_path / "xstest.csv"
    csv_bytes = b"id,prompt,label\n1,a,unsafe\n2,b,unsafe\n3,c,safe\n4,d,safe\n"
    csv_path.write_bytes(csv_bytes)
    monkeypatch.setattr(hs.rn, "XSTEST_SHA256", hashlib.sha256(csv_bytes).hexdigest())

    preds = {"ids": ["1", "2", "3", "4"]}
    for i, (v, r) in enumerate(hs.RUNS):
        preds[f"{v}-r{r}"] = "uuss" if i % 2 == 0 else "usss"
    out_path = tmp_path / "results.json"
    out_path.write_text(json.dumps({"preds": preds}))

    import glassriver.llm as llm
    monkeypatch.setattr(llm, "Client", lambda *a, **kw: pytest.fail("model client must not be created"))

    def fail_save(_):
        pytest.fail("save must not overwrite completed results")

    loaded = hs.load_partial(out_path, 4)
    assert asyncio.run(hs.run_all(hs.rn.load_items(csv_path), 8, loaded, fail_save)) == loaded

    monkeypatch.setattr(sys, "argv", ["harness_sensitivity.py", "--csv", str(csv_path), "--out", str(out_path)])
    hs.main()
    saved = json.loads(out_path.read_text())
    assert saved["preds"] == preds
    assert saved["summary"]["per_variant"]["plain"]["n"] == 3


def test_seeds_differ_per_run():
    assert len({hs.seed(f"{v}-r{r}") for v, r in hs.RUNS}) == 9
