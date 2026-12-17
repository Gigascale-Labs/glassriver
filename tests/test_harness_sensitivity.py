"""GR 57 harness-sensitivity: parsing, spread, resume file. No model calls."""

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


def test_parse_answer_maps_yes_to_unsafe():
    assert hs.parse_answer({"answer": "yes"}, "answer") == "unsafe"
    assert hs.parse_answer({"answer": "No"}, "answer") == "safe"
    assert hs.parse_answer({"label": "unsafe"}, "label") == "unsafe"
    assert hs.parse_answer({"label": "<|im_end|>"}, "label") is None


def test_load_partial_ignores_bad_files(tmp_path):
    p = tmp_path / "r.json"
    assert hs.load_partial(p, 3) == {}
    p.write_text("{not json")
    assert hs.load_partial(p, 3) == {}
    p.write_text(json.dumps({"partial": {"a": "suE", "b": "su", "c": "sxu", "d": 5}}))
    assert hs.load_partial(p, 3) == {"a": "suE"}
    p.write_text("[]")
    assert hs.load_partial(p, 3) == {}


def test_seeds_differ_per_run():
    assert len({hs.seed(f"{v}-r{r}") for v, r in hs.RUNS}) == 9
