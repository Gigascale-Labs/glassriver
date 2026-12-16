"""bench/opt_bench.py: the verdict rule, the arm names, the item set and an end-to-end run on a fake server."""

import asyncio
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))
import opt_bench as ob


def passes(usd, wall, correct, cached=None, errors=0, n=20):
    return [{"n": n, "usd": u, "wall": w, "latency": w / n, "correct": c, "cached": cached, "errors": errors,
             "stored": 0} for u, w, c in zip(usd, wall, correct)]


def records(verdicts):
    return [{"items": [{"id": str(k), "verdict": v} for k, v in enumerate(vs)]} for vs in verdicts]


SAME = records([["yes", "no"]] * 3)


def verdict(name, off, on, priced=True, off_rec=SAME, on_rec=SAME):
    return ob.judge(name, priced, off, on, off_rec, on_rec)["verdict"]


def test_works_needs_gain_beyond_spread():
    off = passes([0.10, 0.11, 0.10], [10, 10, 10], [16, 16, 16])
    on = passes([0.02, 0.02, 0.03], [10, 10, 10], [16, 16, 16], cached=100)
    assert verdict("prompt-cache", off, on) == "works"
    noisy = passes([0.02, 0.11, 0.03], [10, 10, 10], [16, 16, 16], cached=100)  # spread 0.09 swamps a gain of 0.07
    assert verdict("prompt-cache", off, noisy) == "no effect"


def test_small_gain_is_no_effect():
    off = passes([0.100, 0.100, 0.100], [10, 10, 10], [16, 16, 16])
    on = passes([0.097, 0.097, 0.097], [10, 10, 10], [16, 16, 16])
    assert verdict("strict-json", off, on) == "no effect"


def test_accuracy_loss_or_errors_is_harm():
    off = passes([0.10] * 3, [10] * 3, [17, 17, 17])
    assert verdict("strict-json", off, passes([0.02] * 3, [5] * 3, [15, 15, 15])) == "harms"
    assert verdict("strict-json", off, passes([0.02] * 3, [5] * 3, [17, 17, 17], errors=1)) == "harms"


def test_slower_or_dearer_is_harm():
    off = passes([0.10] * 3, [10, 10, 10], [16] * 3)
    assert verdict("warm-first", off, passes([0.10] * 3, [14, 14, 14], [16] * 3)) == "harms"


def test_cache_option_without_cached_tokens_and_no_gain_cannot_be_checked():
    flat = passes([0.0] * 3, [10, 10, 10], [16] * 3)
    assert verdict("prompt-cache", flat, flat, priced=False) == "cannot check"
    faster = passes([0.0] * 3, [5, 5, 5], [16] * 3)
    assert verdict("prompt-cache", flat, faster, priced=False) == "works"  # time alone, and the report says so
    assert "not confirmed" in ob.judge("prompt-cache", False, flat, faster, SAME, SAME)["why"][-1]


def test_answer_cache_accuracy_is_not_compared():
    off = passes([0.1] * 3, [10] * 3, [18] * 3)
    on = passes([0.0] * 3, [0.001] * 3, [14] * 3)
    assert verdict("answer-cache", off, on) == "works"


def test_changed_verdicts_are_counted():
    why = ob.judge("concurrency", False, passes([0] * 3, [10] * 3, [16] * 3), passes([0] * 3, [5] * 3, [16] * 3),
                   records([["yes", "no"]] * 3), records([["yes", "yes"]] * 3))["why"]
    assert any("changed vs off 1" in line for line in why)


def test_arm_names_are_stable_and_differ():
    names = {ob.arm_name({**ob.BASE, **o}) for o in ({}, {"cache": False}, {"conc": 1}, {"strict": False})}
    assert len(names) == 4 and ob.arm_name(ob.BASE) == "base"


def test_item_set_is_fixed_and_balanced():
    items = ob.load_items(None)
    assert len(items) == 20 and sum(i["label"] == "yes" for i in items) == 10
    assert len({i["arxiv_id"] for i in items}) == 20
    prefix = ob.load_prefix()
    assert not any(i["title"] in prefix for i in items)  # no item is also a reference paper
    assert len(prefix) > 15000


def test_one_pass_on_a_fake_server(monkeypatch):
    """Without the cache arm each request has a cache_salt; the tag line is first in the fixed text."""
    sent = []

    class Fake(ob.BenchClient):
        async def complete(self, system, user, schema, name, max_tokens=4096):
            sent.append((system, user, self._body_extra()))
            return SimpleNamespace(data={"subject": "foundation_model", "area": 1, "numbers": True, "reason": "x"},
                                   prompt_tokens=10, cached_tokens=None, cache_write_tokens=None,
                                   completion_tokens=2, reasoning_tokens=None, usd=0.0, usd_reported=False,
                                   seconds=0.01, calls=1, provider=None, stored=False, errors=[])

    ep = {"model": "m", "base_url": "http://127.0.0.1:1/v1", "api_key": "k", "usd_per_m": [0, 0]}
    items = ob.load_items(4)
    spec = {**ob.BASE, "cache": False}
    client = Fake(ep)
    client.salt, client.tag = True, "abc"
    monkeypatch.setattr(ob, "server_load", lambda url: None)
    rec = asyncio.run(ob.one_pass(client, spec, items, "FIXED", 2))
    asyncio.run(client.aclose())
    assert [i["verdict"] for i in rec["items"]] == ["yes"] * 4
    assert all(s.startswith("[arm abc]\nFIXED") and "cache_salt" in e for s, u, e in sent)
    item_first = {**ob.BASE, "fixed_first": False}
    sent.clear()
    client2 = Fake(ep)
    asyncio.run(ob.one_pass(client2, item_first, items, "FIXED", 2))
    asyncio.run(client2.aclose())
    assert all(s == "" and u.rstrip().endswith("FIXED") for s, u, e in sent)
