"""Calls to any OpenAI-compatible chat endpoint (local vLLM now, a cloud API
later). JSON output is constrained by a JSON schema; vLLM enforces it with
guided decoding, and the reply is parsed and checked again here regardless."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from importlib import resources
from typing import Any, Awaitable, Callable, Iterable, TypeVar

import httpx

T = TypeVar("T")
R = TypeVar("R")


def prompt(name: str) -> str:
    """A prompt or rubric file from glassriver/prompts/."""
    return resources.files("glassriver.prompts").joinpath(name).read_text()


def fill(name: str, **values: str) -> str:
    """A prompt with {placeholders} replaced. Not str.format: the prompts
    contain literal braces (LaTeX, JSON examples)."""
    text = prompt(name)
    for k, v in values.items():
        text = text.replace("{" + k + "}", v)
    return text


class BudgetExceeded(RuntimeError):
    pass


class Budget:
    """USD spend cap, kept in a ledger file so it holds across runs.

    Before each call the client reserves the worst-case cost (estimated input
    tokens + max_tokens at output price). A call that would pass the cap
    raises BudgetExceeded and sends nothing."""

    def __init__(self, ledger: Path, cap: float | None):
        self.ledger, self.cap = Path(ledger), cap
        self.reserved = 0.0
        self.spent = 0.0
        if self.ledger.exists():
            self.spent = json.loads(self.ledger.read_text()).get("spent_usd", 0.0)

    def can_afford_eventually(self, worst: float) -> bool:
        """True when spent + worst fits in cap once in-flight reserves settle."""
        return self.cap is None or self.spent + worst <= self.cap

    def reserve(self, worst: float) -> None:
        if self.cap is not None and self.spent + self.reserved + worst > self.cap:
            raise BudgetExceeded(
                f"cap ${self.cap:.2f}: spent ${self.spent:.4f}, "
                f"in flight ${self.reserved:.4f}, next call up to ${worst:.4f}"
            )
        self.reserved += worst

    def settle(self, worst: float, actual: float) -> None:
        self.reserved -= worst
        self.spent += actual
        self.ledger.parent.mkdir(parents=True, exist_ok=True)
        self.ledger.write_text(json.dumps({"spent_usd": round(self.spent, 6)}))


_budgets: dict[str, Budget] = {}


def get_budget(ledger: Path, cap: float | None) -> Budget:
    key = str(ledger)
    if key not in _budgets:
        _budgets[key] = Budget(ledger, cap)
    return _budgets[key]


CONTEXT_MARGIN = 512
CHARS_PER_TOKEN = 2.5
MIN_OUT_TOKENS = 256
CONNECT_RETRIES = 8  # waits of 5, 10, 20, 40, 60, 60, 60, 60 s (about 5 min) while the server restarts


class Client:
    def __init__(self, ep: dict, timeout: float = 300.0):
        self.model = ep["model"]
        self.price = ep.get("usd_per_m", [0, 0])
        self.budget: Budget | None = ep.get("budget")
        self.extra = ep.get("extra_body") or {}
        self.log = ep.get("call_log")  # JSONL path: one line per HTTP call
        self.max_model_len = ep.get("max_model_len")  # server context; caps max_tokens by prompt size
        # base_url may name several servers of one model, separated by "|". Requests go round-robin.
        self.pool = [
            httpx.AsyncClient(base_url=u.strip().rstrip("/"), headers={"Authorization": f"Bearer {ep['api_key']}"}, timeout=timeout)
            for u in ep["base_url"].split("|")
        ]
        self.turn = 0

    def cap_tokens(self, system: str, user: str, max_tokens: int) -> int:
        """max_tokens that fits the context: prompt + max_tokens <= max_model_len - margin.

        The prompt size is estimated at 2.5 characters per token (conservative for tables).
        Without `max_model_len` on the endpoint, max_tokens is unchanged."""
        if not self.max_model_len:
            return max_tokens
        room = self.max_model_len - CONTEXT_MARGIN - int((len(system) + len(user)) / CHARS_PER_TOKEN)
        return max(MIN_OUT_TOKENS, min(max_tokens, room))

    async def json(
        self, system: str, user: str, schema: dict, name: str, max_tokens: int = 4096
    ) -> Any:
        max_tokens = self.cap_tokens(system, user, max_tokens)
        body = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": 0,
            "max_tokens": max_tokens,
            **self.extra,
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": name, "schema": schema, "strict": True},
            },
        }
        # Worst case: ~3 chars per input token (conservative), full max_tokens out.
        worst = (
            (len(system) + len(user) + len(json.dumps(schema))) / 3 * self.price[0]
            + max_tokens * self.price[1]
        ) / 1e6
        last: Exception | None = None
        down = 0  # connect failures: the server is restarting. Wait; this is not a model error.
        attempt = -1
        while attempt < 2:
            attempt += 1
            while self.budget:
                try:
                    self.budget.reserve(worst)
                    break
                except BudgetExceeded:
                    if self.budget.reserved > 0 and self.budget.can_afford_eventually(worst):
                        await asyncio.sleep(0.1)
                        continue
                    raise
            actual = 0.0
            try:
                http = self.pool[self.turn % len(self.pool)]
                self.turn += 1
                r = await http.post("/chat/completions", json=body)
                r.raise_for_status()
                data = r.json()
                u = data.get("usage") or {}
                actual = (
                    u.get("prompt_tokens", 0) * self.price[0]
                    + u.get("completion_tokens", 0) * self.price[1]
                ) / 1e6
                ch = data["choices"][0]
                self._log(name, u, ch.get("finish_reason"), None)
                if ch.get("finish_reason") == "length":
                    # Runaway output. A retry would bill the same again.
                    raise RuntimeError(f"{name}: output hit max_tokens={max_tokens}")
                text = ch["message"]["content"]
                return json.loads(_strip_fence(text))
            except httpx.HTTPStatusError as e:
                last = e
                self._log(name, None, None, f"HTTP {e.response.status_code}: {e.response.text[:300]}")
                if e.response.status_code not in (408, 429) and e.response.status_code < 500:
                    break  # 4xx (402 no credit, 400 bad request): retrying cannot help
                await asyncio.sleep(2**attempt)
            except RuntimeError:
                raise
            except httpx.ConnectError as e:
                last = e
                self._log(name, None, None, f"ConnectError: {str(e)[:200]}")
                if down < CONNECT_RETRIES:
                    down += 1
                    attempt -= 1  # does not use one of the 3 model attempts
                    await asyncio.sleep(min(60, 5 * 2 ** (down - 1)))
                else:
                    await asyncio.sleep(2**attempt)
            except (httpx.HTTPError, json.JSONDecodeError, KeyError, TypeError) as e:
                last = e
                self._log(name, None, None, f"{type(e).__name__}: {str(e)[:200]}")
                await asyncio.sleep(2**attempt)
            finally:
                if self.budget:
                    # A failed request may still have billed; count worst case
                    # only when no usage came back and the server did answer.
                    self.budget.settle(worst, actual)
        raise RuntimeError(f"{name}: {last}")

    async def chat(self, body: dict, max_tokens_cap: int = 4096) -> dict:
        """One free-form chat completion under the same budget as json().

        `body` is an OpenAI chat request from a tool such as Inspect. The model
        is forced to this client's model, `stream` is off, and max_tokens is
        capped at `max_tokens_cap`. Returns the upstream reply as a dict. A call
        that could pass the cap raises BudgetExceeded and sends nothing. The
        spend is the larger of the token price and the cost the API reports."""
        body = dict(body, model=self.model, stream=False, **self.extra)
        body.pop("stream_options", None)
        body["max_tokens"] = min(int(body.get("max_tokens") or max_tokens_cap), max_tokens_cap)
        body.pop("max_completion_tokens", None)
        body["usage"] = {"include": True}  # OpenRouter then reports the billed cost
        worst = (len(json.dumps(body["messages"])) / 3 * self.price[0] + body["max_tokens"] * self.price[1]) / 1e6
        last: Exception | None = None
        for attempt in range(3):
            while self.budget:
                try:
                    self.budget.reserve(worst)
                    break
                except BudgetExceeded:
                    if self.budget.reserved > 0 and self.budget.can_afford_eventually(worst):
                        await asyncio.sleep(0.1)
                        continue
                    raise
            actual = 0.0
            try:
                http = self.pool[self.turn % len(self.pool)]
                self.turn += 1
                r = await http.post("/chat/completions", json=body)
                r.raise_for_status()
                data = r.json()
                u = data.get("usage") or {}
                actual = max(
                    (u.get("prompt_tokens", 0) * self.price[0] + u.get("completion_tokens", 0) * self.price[1]) / 1e6,
                    float(u.get("cost") or 0),
                )
                self._log("chat", u, (data.get("choices") or [{}])[0].get("finish_reason"), None)
                return data
            except httpx.HTTPStatusError as e:
                last = e
                self._log("chat", None, None, f"HTTP {e.response.status_code}: {e.response.text[:300]}")
                if e.response.status_code not in (408, 429) and e.response.status_code < 500:
                    break
                await asyncio.sleep(2**attempt)
            except (httpx.HTTPError, ValueError) as e:
                last = e
                self._log("chat", None, None, f"{type(e).__name__}: {str(e)[:200]}")
                await asyncio.sleep(2**attempt)
            finally:
                if self.budget:
                    self.budget.settle(worst, actual)
        raise RuntimeError(f"chat: {last}")

    def _log(self, name, usage, finish, error) -> None:
        if not self.log:
            return
        Path(self.log).parent.mkdir(parents=True, exist_ok=True)
        with open(self.log, "a") as f:
            f.write(json.dumps({"model": self.model, "call": name, "usage": usage,
                                "finish": finish, "error": error}) + "\n")

    async def aclose(self) -> None:
        for http in self.pool:
            await http.aclose()


def _strip_fence(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1] if "\n" in text else ""
        text = text.rsplit("```", 1)[0]
    return text


async def gather_bounded(
    items: Iterable[T], fn: Callable[[T], Awaitable[R]], limit: int
) -> list[tuple[T, R | BaseException]]:
    """Run fn over items, at most `limit` at once. Errors are returned, not raised."""
    sem = asyncio.Semaphore(limit)

    async def one(item: T):
        async with sem:
            try:
                return item, await fn(item)
            except Exception as e:  # noqa: BLE001 - one bad paper must not stop a backfill
                return item, e

    return await asyncio.gather(*(one(i) for i in items))
