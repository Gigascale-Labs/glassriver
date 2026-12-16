"""The shared spend ledger: one total for the main checkout and its worktrees. Temporary files only."""

import asyncio
import json
import multiprocessing
import subprocess
import sys
from pathlib import Path

import httpx
import pytest

from glassriver import config, ledger
from glassriver.ledger import Budget, BudgetExceeded
from glassriver.llm import Client

LEADS = Path(__file__).resolve().parents[1] / "leads"


def read(path):
    return json.loads(path.read_text())


def git(*args):
    subprocess.run(["git", *args], check=True, capture_output=True)


def test_every_worktree_resolves_to_the_main_checkout(tmp_path):
    main, linked = tmp_path / "main", tmp_path / "wt" / "a"
    git("init", "-q", str(main))
    git("-C", str(main), "-c", "user.name=t", "-c", "user.email=t@example.org", "commit", "-q", "--allow-empty", "-m", "x")
    git("-C", str(main), "worktree", "add", "-q", str(linked), "-b", "a")
    assert ledger.main_checkout(main) == main
    assert ledger.main_checkout(linked).resolve() == main.resolve()
    assert ledger.main_checkout(tmp_path / "not-a-repo") == tmp_path / "not-a-repo"


def test_two_budgets_on_one_ledger_share_the_cap(tmp_path):
    a, b = Budget(tmp_path / "s.json", 1.0), Budget(tmp_path / "s.json", 1.0)
    a.reserve(0.6)
    with pytest.raises(BudgetExceeded):
        b.reserve(0.5)  # a's call in flight counts
    a.settle(0.6, 0.7)
    with pytest.raises(BudgetExceeded):
        b.reserve(0.4)
    b.reserve(0.2)
    b.settle(0.2, 0.1)
    assert a.spent == b.spent == pytest.approx(0.8)
    assert read(tmp_path / "s.json") == {"spent_usd": 0.8}


def _spend_until_refused(path):
    b = Budget(path, 1.0)
    while True:
        try:
            b.reserve(0.01)
        except BudgetExceeded:
            return
        b.settle(0.01, 0.01)


def test_parallel_processes_cannot_pass_the_cap_or_lose_spend(tmp_path):
    path = tmp_path / "s.json"
    spawn = multiprocessing.get_context("fork")
    workers = [spawn.Process(target=_spend_until_refused, args=(path,)) for _ in range(4)]
    for w in workers:
        w.start()
    for w in workers:
        w.join(60)
    assert [w.exitcode for w in workers] == [0] * 4
    assert 0.99 - 1e-9 <= read(path)["spent_usd"] <= 1.0 + 1e-9


def test_a_dead_process_reservation_is_booked_as_spent(tmp_path):
    path = tmp_path / "s.json"
    dead = subprocess.Popen([sys.executable, "-c", "pass"])
    dead.wait()
    path.write_text(json.dumps({"spent_usd": 0.1, "reserved": {f"{dead.pid}:x": 0.2}}))
    assert Budget(path, 1.0).spent == pytest.approx(0.3)
    assert read(path) == {"spent_usd": pytest.approx(0.3)}


def test_old_ledgers_count_and_stay_unchanged(tmp_path):
    shared = tmp_path / "main" / ledger.SHARED_NAME
    old = tmp_path / "wt" / "spend_opt_bench.json"
    old.parent.mkdir()
    old.write_text('{"spent_usd": 0.386}')
    ledger.adopt([old], shared)
    ledger.adopt([old], shared)  # twice counts once
    assert Budget(shared, 1.0).spent == pytest.approx(0.386)
    assert old.read_text() == '{"spent_usd": 0.386}'
    with pytest.raises(BudgetExceeded):
        Budget(shared, 0.5).reserve(0.2)
    old.write_text('{"spent_usd": 0.5}')  # older code spends more
    assert Budget(shared, 1.0).spent == pytest.approx(0.5)
    old.unlink()  # the worktree is removed
    assert Budget(shared, 1.0).spent == pytest.approx(0.5)
    with pytest.raises(OSError):
        ledger.adopt([tmp_path / "typo.json"], shared)
    with pytest.raises(ValueError):
        ledger.adopt([shared], shared)


def test_the_main_checkout_old_ledger_counts_by_itself(tmp_path):
    (tmp_path / ledger.OLD_NAME).write_text('{"spent_usd": 2.0}')
    b = Budget(tmp_path / ledger.SHARED_NAME, 10.0)
    assert b.spent == pytest.approx(2.0)
    b.reserve(1.0)
    b.settle(1.0, 0.5)
    assert b.spent == pytest.approx(2.5)
    assert read(tmp_path / ledger.OLD_NAME) == {"spent_usd": 2.0}


def test_a_sub_budget_holds_both_caps(tmp_path):
    shared = Budget(tmp_path / "shared.json", 1.0)
    pilot = Budget(tmp_path / "pilot.json", 0.3, parent=shared)
    pilot.reserve(0.2)
    pilot.settle(0.2, 0.2)
    with pytest.raises(BudgetExceeded):
        pilot.reserve(0.2)  # the pilot cap
    assert shared.reserved == 0  # the refused call holds nothing
    assert shared.spent == pilot.spent == pytest.approx(0.2)
    shared.reserve(0.75)
    shared.settle(0.75, 0.75)
    with pytest.raises(BudgetExceeded):
        pilot.reserve(0.06)  # the shared cap


def test_priced_endpoints_use_the_shared_ledger(cfg, temporary_ledger, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    cfg["endpoints"]["priced"] = {"base_url": "http://mock", "model": "m", "key_env": "", "usd_per_m": [1, 1]}
    assert config.endpoint(cfg, "gate", "priced")["budget"].ledger == temporary_ledger


def test_config_cap_reads_config_yaml():
    assert ledger.config_cap() == config.load()["usd_cap"]


# --- replies without usage -----------------------------------------------------

NO_USAGE = [{}, {"usage": None}, {"usage": {}}, {"usage": {"prompt_tokens": 10}}, {"usage": {"cost": None}}]


@pytest.mark.parametrize("extra", NO_USAGE + [None])  # None: the reply is not JSON
@pytest.mark.parametrize("call", ["json", "chat"])
def test_reply_without_usage_books_the_worst_case(tmp_path, extra, call):
    budget = Budget(tmp_path / "s.json", 100.0)
    client = Client({"model": "m", "base_url": "http://mock", "api_key": "k", "usd_per_m": [1000.0, 1000.0], "budget": budget})
    held = []

    async def post(url, json=None):
        held.append(budget.reserved)
        request = httpx.Request("POST", "http://mock/chat/completions")
        if extra is None:
            return httpx.Response(200, request=request, text="<html>")
        return httpx.Response(200, request=request, json={
            "choices": [{"finish_reason": "stop", "message": {"content": "{}"}}], **extra})

    client.pool[0].post = post

    async def go():
        try:
            if call == "json":
                await client.json("sys", "usr", {"type": "object"}, "t", max_tokens=10)
            else:
                await client.chat({"messages": [{"role": "user", "content": "x"}], "max_tokens": 10})
        except (RuntimeError, ValueError):
            pass
        finally:
            await client.aclose()

    async def no_wait(seconds):
        pass

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(asyncio, "sleep", no_wait)
        asyncio.run(go())
    assert held[0] > 0 and budget.spent == pytest.approx(sum(held))  # every request, retries included
    assert budget.reserved == 0


def test_an_error_status_books_nothing(tmp_path):
    budget = Budget(tmp_path / "s.json", 100.0)
    client = Client({"model": "m", "base_url": "http://mock", "api_key": "k", "usd_per_m": [1000.0, 1000.0], "budget": budget})

    async def post(url, json=None):
        return httpx.Response(402, request=httpx.Request("POST", "http://mock/chat/completions"), text="no credit")

    client.pool[0].post = post
    with pytest.raises(RuntimeError):
        asyncio.run(client.json("sys", "usr", {"type": "object"}, "t", max_tokens=10))
    assert budget.spent == 0


# --- leads/openrouter.py ------------------------------------------------------


@pytest.fixture
def openrouter(monkeypatch):
    if str(LEADS) not in sys.path:
        sys.path.insert(0, str(LEADS))
    import openrouter as module

    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setenv("GATE_LOCAL_MODELS", "")
    monkeypatch.setattr(module, "rates_of", lambda model: (1e-6, 1e-5))
    return module


def reply(payload):
    class Reply:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            pass

        def read(self):
            return json.dumps(payload).encode()

    return Reply()


BODY = {"model": "m", "messages": [{"role": "user", "content": "x"}], "max_tokens": 1000}  # worst case about USD 0.01


def test_leads_calls_are_booked_in_the_shared_ledger(openrouter, temporary_ledger):
    sent = []

    def open_url(request, timeout):
        sent.append(json.loads(request.data))
        return reply({"usage": {"prompt_tokens": 100, "completion_tokens": 10, "cost": 0.05}})

    openrouter.post(BODY, open_url)
    assert sent[0]["usage"] == {"include": True}
    assert read(temporary_ledger) == {"spent_usd": 0.05}


def test_leads_call_past_the_cap_is_not_sent(openrouter, temporary_ledger):
    temporary_ledger.parent.mkdir(parents=True)
    temporary_ledger.write_text(json.dumps({"spent_usd": ledger.config_cap() - 0.001}))

    def open_url(request, timeout):
        raise AssertionError("sent")

    with pytest.raises(openrouter.CapReached):
        openrouter.post(BODY, open_url)
    assert issubclass(openrouter.CapReached, openrouter.KeyRefused)  # stages stop and keep their place


@pytest.mark.parametrize("payload", NO_USAGE)
def test_leads_reply_without_usage_books_the_worst_case(openrouter, temporary_ledger, payload):
    openrouter.post(BODY, lambda request, timeout: reply(payload))
    booked = openrouter.worst_case({**BODY, "usage": {"include": True}}, (1e-6, 1e-5))
    assert read(temporary_ledger) == {"spent_usd": pytest.approx(booked)}


def test_leads_reply_that_is_not_json_books_the_worst_case(openrouter, temporary_ledger):
    class Garbage(type(reply({}))):
        def read(self):
            return b"<html>"

    with pytest.raises(ValueError):
        openrouter.post(BODY, lambda request, timeout: Garbage())
    assert read(temporary_ledger)["spent_usd"] > 0.009


def test_failed_leads_call_releases_its_reservation(openrouter, temporary_ledger):
    def open_url(request, timeout):
        raise OSError("down")

    with pytest.raises(OSError):
        openrouter.post(BODY, open_url)
    assert read(temporary_ledger) == {"spent_usd": 0.0}


def test_unpriced_leads_call_is_not_sent(openrouter, monkeypatch):
    def unknown(model):
        raise ValueError("Model not on OpenRouter: " + model)

    monkeypatch.setattr(openrouter, "rates_of", unknown)
    with pytest.raises(openrouter.CapReached):
        openrouter.post(BODY, lambda request, timeout: reply({}))


def test_local_leads_calls_are_free_and_use_each_server_in_turn(openrouter, temporary_ledger, monkeypatch):
    monkeypatch.setenv("GATE_LOCAL_MODELS", "m=http://a:1/v1|http://b:2/v1")
    urls = []

    def open_url(request, timeout):
        urls.append(request.full_url)
        return reply({})

    openrouter.post(BODY, open_url)
    openrouter.post(BODY, open_url)
    assert len(set(urls)) == 2 and not temporary_ledger.exists()


def test_worst_case_includes_server_side_searches(openrouter):
    plain = openrouter.worst_case(BODY, (1e-6, 1e-5))
    searching = openrouter.worst_case({**BODY, "tools": [openrouter.search_tool(2)]}, (1e-6, 1e-5))
    assert searching > plain + 2 * openrouter.SEARCH_USD
