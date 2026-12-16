import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "leads"))
import rigor  # noqa: E402

MODEL = "some/model"  # Not in catalog_gate.THINK_TOKENS: one call per answer.
PAGES = {"https://example.com/a": "We release the harness at github.com/x/y. Results: 0.71 +/- 0.02 over 5 seeds (n = 400).  A canary string guards the test split."}
LEAD = {"name": "x", "links": {"Dataset": "https://example.com/a", "Paper": "https://arxiv.org/abs/1"}, "downloads": 100}


def reply(**fields):
    answer = {"harness": False, "harness_quote": "", "error_bars": False, "error_bars_quote": "", "contamination": False, "contamination_quote": ""}
    answer.update(fields)
    return lambda body: {"choices": [{"message": {"content": json.dumps(answer)}, "finish_reason": "stop"}], "usage": {"cost": 0}}


def test_counts_verified_yes_answers():
    send = reply(harness=True, harness_quote="We release the harness at github.com/x/y",
                 error_bars=True, error_bars_quote="0.71 +/- 0.02 over 5 seeds (n = 400)",
                 contamination=True, contamination_quote="A canary string guards the test split")
    out = rigor.score(MODEL, "evals", LEAD, PAGES, send=send)
    assert out["rigor"] == 3 and out["checks"] == dict.fromkeys(rigor.CHECKS, True) and out["error"] == ""


def test_quote_matches_across_whitespace_changes():
    out = rigor.score(MODEL, "evals", LEAD, PAGES, send=reply(contamination=True, contamination_quote="A canary string\nguards  the test split"))
    assert out["checks"]["contamination"]


def test_yes_without_a_quote_on_a_page_is_no():
    out = rigor.score(MODEL, "evals", LEAD, PAGES, send=reply(harness=True, harness_quote="code is on GitHub", error_bars=True))
    assert out["rigor"] == 0 and out["claimed"]["harness"] and out["claimed"]["error_bars"] and out["quotes"]["harness"] == ""


def test_unparsable_answer_scores_zero_with_an_error():
    out = rigor.score(MODEL, "evals", LEAD, PAGES, send=lambda body: {"choices": [{"message": {"content": "not json"}}]})
    assert out["rigor"] == 0 and out["error"] == "no-answer"


def test_parse_needs_all_three_booleans():
    assert rigor.parse('{"harness": true}') is None
    assert rigor.parse('x {"harness": true, "error_bars": false, "contamination": "yes"}') is None
    assert rigor.parse('{"harness": true, "error_bars": false, "contamination": false}')["harness"] is True


def test_rigor_outweighs_volume_and_completeness():
    bare_popular = {"links": {"Dataset": "u", "Paper": "p"}, "downloads": 10 ** 7}
    rigorous_small = {"links": {"Code": "u"}, "downloads": 1}
    assert rigor.priority(3, rigorous_small) > rigor.priority(0, bare_popular)
    assert rigor.priority(1, bare_popular) < rigor.priority(2, bare_popular)
    assert rigor.priority(0, {"links": {}}) == 0.0
    assert rigor.priority(3, bare_popular) == pytest.approx(1.0)


def test_volume_uses_downloads_then_stars_then_cited_and_caps():
    assert rigor.volume({"downloads": 0, "stars": 0}) == 0.0
    assert rigor.volume({"stars": 1000}) < rigor.volume({"downloads": 10 ** 9}) == 1.0
    assert rigor.volume({"cited": 10}) > 0
