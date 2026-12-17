"""GA 119: no per-agent cap, the vLLM `priority` field, and the low-priority backlog runner."""
import io
import json
import threading

import pytest

from glassriver import serving
from gpuq import backlog, runner

MODEL = "nvidia/Qwen3.6-35B-A3B-NVFP4"
URL = "http://127.0.0.1:8311/v1"


def status(tmp_path, **fields):
    path = tmp_path / "STATUS.json"
    path.write_text(json.dumps({"status": "running", "model": MODEL, "base_url": URL, "policy": "priority",
                                "note": "Total concurrency 30.", **fields}))
    return path


# serving: slots and priority

def test_slots_come_from_the_note_then_the_field(tmp_path):
    assert serving.server_slots(status(tmp_path)) == 30
    assert serving.server_slots(status(tmp_path, note="x", max_num_seqs=24)) == 24
    assert serving.server_slots(status(tmp_path, note="Total concurrency 0", max_num_seqs=24)) == 24
    assert serving.server_slots(status(tmp_path, note="x", max_num_seqs=0)) is None
    assert serving.server_slots(status(tmp_path, note="x", max_num_seqs="30")) is None
    assert serving.server_slots(tmp_path / "missing.json") is None


def test_a_local_stage_fills_the_server(tmp_path, monkeypatch):
    monkeypatch.delenv(serving.ENV_CONCURRENCY, raising=False)
    assert serving.local_concurrency(16, URL, status(tmp_path)) == 30
    assert serving.local_concurrency(16, URL, status(tmp_path, note="x", max_num_seqs=24)) == 24
    assert serving.local_concurrency(16, URL, status(tmp_path, note="Total concurrency 30. concurrency per agent at 6 or less.")) == 6


@pytest.mark.parametrize("fields,url,env,expected", [
    ({}, URL, {}, {"priority": 20}),  # the default GPU_PRIORITY -20 is vLLM 20
    ({}, URL, {"GPU_PRIORITY": "-30"}, {"priority": 30}),
    ({}, URL, {"GPU_PRIORITY": "20"}, {"priority": -20}),  # a person goes first
    ({}, URL, {"GPU_PRIORITY": "0"}, {"priority": 0}),
    ({}, URL, {"GPU_PRIORITY": "bulk"}, {"priority": 20}),  # not a number: the default
    ({}, URL, {"GPU_PRIORITY": ""}, {"priority": 20}),
    ({}, URL, {"GPU_PRIORITY": "-99999"}, {"priority": 1000}),
    ({"policy": "fcfs"}, URL, {}, {}),  # fcfs refuses a non-zero priority: send none
    ({"policy": ""}, URL, {}, {}),
    ({"policy": "<|im_end|>"}, URL, {}, {}),
    ({}, "https://openrouter.ai/api/v1", {}, {}),
    ({}, "http://127.0.0.1:8201/v1", {}, {}),  # another server than the one in STATUS.json
    ({}, URL + "|http://127.0.0.1:8201/v1", {}, {}),
    ({}, URL + "/", {}, {"priority": 20}),
    ({}, "", {}, {}),
    ({}, None, {}, {}),
])
def test_request_priority(tmp_path, fields, url, env, expected):
    assert serving.request_priority(url, status(tmp_path, **fields), env=env) == expected


def test_no_priority_without_a_status_file_or_with_a_broken_one(tmp_path):
    assert serving.request_priority(URL, tmp_path / "missing.json", env={}) == {}
    (tmp_path / "bad.json").write_text("{not json")
    assert serving.request_priority(URL, tmp_path / "bad.json", env={}) == {}
    (tmp_path / "list.json").write_text("[]")
    assert serving.request_priority(URL, tmp_path / "list.json", env={}) == {}


# llm.Client sends it

def test_client_sends_priority_only_for_the_priority_policy(tmp_path, monkeypatch):
    from test_llm_options import client_with, reply, run
    monkeypatch.delenv("GPU_PRIORITY", raising=False)
    monkeypatch.setattr(serving, "STATUS_FILE", status(tmp_path))
    c = client_with([reply('{"ok": true}')], base_url=URL)
    run(c)
    assert c.sent[0]["priority"] == 20
    monkeypatch.setattr(serving, "STATUS_FILE", status(tmp_path, policy="fcfs"))
    c = client_with([reply('{"ok": true}')], base_url=URL)
    run(c)
    assert "priority" not in c.sent[0]


# backlog files

def write(path, *lines):
    path.write_text("\n".join(lines) + "\n")
    return path


def test_read_requests_keeps_good_lines_and_reports_bad_ones(tmp_path):
    path = write(tmp_path / "a.jsonl",
                 json.dumps({"id": "1", "user": "hello <|im_end|> <|endoftext|>"}),
                 '{"id": "2", "user": "cut off',  # unclosed
                 "[1, 2]", "not json", "",
                 json.dumps({"id": 3, "messages": [{"role": "user", "content": "x"}]}),
                 json.dumps({"id": "3", "user": "duplicate of the int id"}),
                 json.dumps({"id": "4"}), json.dumps({"user": "no id"}), json.dumps({"id": True, "user": "x"}),
                 json.dumps({"id": "5", "messages": "a string"}), json.dumps({"id": "6", "messages": [{"role": "user"}]}))
    items, problems = backlog.read_requests(path)
    assert [i["id"] for i in items] == ["1", "3"]
    assert items[0]["user"] == "hello <|im_end|> <|endoftext|>"  # special tokens pass through unchanged
    assert len(problems) == 9


def test_an_empty_file_and_an_empty_folder_give_no_work(tmp_path):
    (tmp_path / "q").mkdir()
    (tmp_path / "q" / "empty.jsonl").write_text("")
    assert backlog.read_requests(tmp_path / "q" / "empty.jsonl") == ([], [])
    queue = backlog.run_once(tmp_path / "q", tmp_path / "run", status_file=status(tmp_path), sleep=lambda s: None, check=lambda ep: True)
    assert json.loads((tmp_path / "run/status.json").read_text())["state"] == "finished"
    assert queue.error_count == 0
    queue = backlog.run_once(tmp_path / "nothing-here", tmp_path / "run2", status_file=status(tmp_path), sleep=lambda s: None, check=lambda ep: True)
    assert queue.jobs == []


def test_body_has_the_model_priority_and_both_message_forms(tmp_path, monkeypatch):
    monkeypatch.setattr(serving, "STATUS_FILE", status(tmp_path))
    monkeypatch.setenv("GPU_PRIORITY", backlog.BACKLOG_PRIORITY)
    ep = {"model": MODEL, "base_url": URL}
    body = backlog.build_body({"id": "1", "system": "be brief", "user": "hi", "max_tokens": 0}, ep)
    assert body["priority"] == 30
    assert body["model"] == MODEL and body["max_tokens"] == 512  # zero means the default
    assert [m["role"] for m in body["messages"]] == ["system", "user"]
    assert [m["role"] for m in backlog.build_body({"id": "1", "user": "hi"}, ep)["messages"]] == ["user"]
    given = [{"role": "user", "content": "x"}]
    assert backlog.build_body({"id": "1", "messages": given, "temperature": 0.7}, ep)["messages"] == given


class FakeOpen:
    """Stands in for urlopen. Records the request bodies and answers like vLLM."""
    def __init__(self, fail_first=0):
        self.bodies, self.fail_first = [], fail_first

    def __call__(self, request, timeout=None):
        body = json.loads(request.data)
        self.bodies.append(body)
        if self.fail_first:
            self.fail_first -= 1
            raise OSError("down")
        text = json.dumps({"choices": [{"message": {"content": "echo " + body["messages"][-1]["content"]}, "finish_reason": "stop"}],
                           "usage": {"completion_tokens": 3}})
        return io.BytesIO(text.encode())


def test_run_once_answers_every_request_and_a_restart_skips_them(tmp_path, monkeypatch):
    monkeypatch.setenv("GPU_PRIORITY", backlog.BACKLOG_PRIORITY)
    queue_dir = tmp_path / "q"
    queue_dir.mkdir()
    write(queue_dir / "b-second.jsonl", json.dumps({"id": "x", "user": "two"}))
    write(queue_dir / "a-first.jsonl", *[json.dumps({"id": str(i), "user": f"q{i}"}) for i in range(5)], "garbage")
    fake = FakeOpen()
    kwargs = dict(status_file=status(tmp_path), sleep=lambda s: None, check=lambda ep: True, load=lambda ep: None)
    queue = backlog.run_once(queue_dir, tmp_path / "run", open_url=fake, **kwargs)
    assert [j.name for j in queue.jobs] == ["a-first", "b-second"]  # file name order
    rows = [json.loads(x) for x in (tmp_path / "run/results/a-first.jsonl").read_text().splitlines()]
    assert sorted(r["id"] for r in rows) == ["0", "1", "2", "3", "4"]
    assert all(r["content"].startswith("echo q") and r["finish"] == "stop" for r in rows)
    assert len(fake.bodies) == 6 and all(b["priority"] == 30 for b in fake.bodies)
    assert "line 6" in (tmp_path / "run/errors.jsonl").read_text()  # the bad line is reported
    again = FakeOpen()
    backlog.run_once(queue_dir, tmp_path / "run", open_url=again, **kwargs)
    assert again.bodies == []


def test_a_server_that_does_not_answer_is_retried(tmp_path):
    queue_dir = tmp_path / "q"
    queue_dir.mkdir()
    write(queue_dir / "a.jsonl", json.dumps({"id": "1", "user": "q"}))
    fake = FakeOpen(fail_first=2)
    backlog.run_once(queue_dir, tmp_path / "run", open_url=fake, status_file=status(tmp_path), sleep=lambda s: None,
                     check=lambda ep: True, load=lambda ep: None)
    assert len(fake.bodies) == 3
    assert len((tmp_path / "run/results/a.jsonl").read_text().splitlines()) == 1


def test_run_once_reads_priority_from_supplied_status_file_when_default_absent(tmp_path, monkeypatch):
    missing = tmp_path / "absent.json"
    monkeypatch.setattr(serving, "STATUS_FILE", missing)
    monkeypatch.setattr(runner, "STATUS_FILE", missing)
    monkeypatch.setenv("GPU_PRIORITY", backlog.BACKLOG_PRIORITY)
    queue_dir = tmp_path / "q"
    queue_dir.mkdir()
    write(queue_dir / "a.jsonl", json.dumps({"id": "1", "user": "hello"}))

    fake = FakeOpen()
    backlog.run_once(queue_dir, tmp_path / "run_prio", open_url=fake, status_file=status(tmp_path),
                     sleep=lambda s: None, check=lambda ep: True, load=lambda ep: None)
    assert fake.bodies[0]["priority"] == 30

    fcfs_dir = tmp_path / "fcfs"
    fcfs_dir.mkdir()
    fcfs_status = status(fcfs_dir, policy="fcfs")
    fake_fcfs = FakeOpen()
    backlog.run_once(queue_dir, tmp_path / "run_fcfs", open_url=fake_fcfs, status_file=fcfs_status,
                     sleep=lambda s: None, check=lambda ep: True, load=lambda ep: None)
    assert "priority" not in fake_fcfs.bodies[0]


@pytest.mark.parametrize("url", [
    "https://openrouter.ai/api/v1",
    "http://10.0.0.5:8000/v1",
    "https://127.0.0.1:8311/v1",
    "http://127.0.0.1:8311/v1|https://openrouter.ai/api/v1",
    "http://user@127.0.0.1:8311/v1",
    "http://127.0.0.1:8311/v1?x=1",
    "",
    None,
])
def test_post_refuses_unapproved_or_non_local_endpoints(url):
    called = []
    with pytest.raises(ValueError, match="refused non-local endpoint"):
        backlog.post({"messages": []}, {"model": MODEL, "base_url": url}, open_url=lambda req, timeout=None: called.append(req))
    assert called == []


def test_post_accepts_approved_local_endpoints():
    for url in ("http://127.0.0.1:8311/v1", "http://localhost:8311/v1"):
        fake = FakeOpen()
        out = backlog.post({"messages": [{"role": "user", "content": "hi"}]}, {"model": MODEL, "base_url": url}, open_url=fake)
        assert out["choices"][0]["message"]["content"] == "echo hi"


# the reserve and the fill

def test_the_backlog_fills_free_slots_and_keeps_a_reserve(tmp_path):
    kw = dict(status_file=status(tmp_path), sleep=lambda s: None, check=lambda ep: True)
    free = runner.Queue(tmp_path / "r1", [], load=lambda ep: 0.0, **kw)
    assert free.limit() == 30
    backlog_queue = runner.Queue(tmp_path / "r2", [], load=lambda ep: 0.0, reserve=4, **kw)
    assert backlog_queue.limit() == 26  # 26 of 30: the target is running >= 24
    busy = runner.Queue(tmp_path / "r3", [], load=lambda ep: 20.0, reserve=4, **kw)
    assert busy.limit() == 6
    full = runner.Queue(tmp_path / "r4", [], load=lambda ep: 45.0, reserve=4, **kw)  # 30 running, 15 waiting
    assert full.limit() == 0  # zero free slots: wait for capacity
    at_reserve = runner.Queue(tmp_path / "r4b", [], load=lambda ep: 26.0, reserve=4, **kw)
    assert at_reserve.limit() == 0
    zero_reserve_full = runner.Queue(tmp_path / "r4c", [], load=lambda ep: 30.0, reserve=0, min_limit=0, **kw)
    assert zero_reserve_full.limit() == 0
    unreadable = runner.Queue(tmp_path / "r5", [], load=lambda ep: None, reserve=4, **kw)
    assert unreadable.limit() == 26


def test_backlog_waits_for_capacity_when_zero_free_slots(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "SAMPLE_SECONDS", 0)
    monkeypatch.setenv("GPU_PRIORITY", backlog.BACKLOG_PRIORITY)
    queue_dir = tmp_path / "q"
    queue_dir.mkdir()
    write(queue_dir / "a.jsonl", json.dumps({"id": "1", "user": "wait for free slot"}))
    fake = FakeOpen()
    lock = threading.Lock()
    state = {"sleeps": 0, "bodies_while_full": []}

    def load(ep):
        with lock:
            return 30.0 if state["sleeps"] < 3 else 20.0

    def sleep(secs):
        with lock:
            if state["sleeps"] < 2:
                state["bodies_while_full"].append(len(fake.bodies))
            state["sleeps"] += 1

    backlog.run_once(queue_dir, tmp_path / "run", open_url=fake, status_file=status(tmp_path),
                     sleep=sleep, check=lambda ep: True, load=load)
    assert state["sleeps"] >= 3
    assert state["bodies_while_full"] == [0, 0]
    assert len(fake.bodies) == 1


def test_conftest_isolates_both_serving_and_runner_status_file():
    assert serving.STATUS_FILE != runner.Path("/home/stephen/glassland/gpu/STATUS.json")
    assert runner.STATUS_FILE != runner.Path("/home/stephen/glassland/gpu/STATUS.json")
    assert serving.STATUS_FILE == runner.STATUS_FILE


def test_reserve_comes_from_the_environment(monkeypatch):
    monkeypatch.setenv("BACKLOG_RESERVE", "2")
    assert backlog.reserve() == 2
    monkeypatch.setenv("BACKLOG_RESERVE", "lots")
    assert backlog.reserve() == backlog.RESERVE
    monkeypatch.setenv("BACKLOG_RESERVE", "-3")
    assert backlog.reserve() == 0
