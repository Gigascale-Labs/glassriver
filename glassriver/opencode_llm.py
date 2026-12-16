"""Optional opencode adapter for LOCAL endpoints. Off by default.

Same interface as llm.Client (`json`, `aclose`). Turn it on with
`harness: opencode` in config.yaml. API endpoints (usd_per_m > 0) always use
llm.Client, because only llm.py enforces the USD cap.

How it works: the adapter starts one `opencode serve` process on a free
loopback port, with a generated config that points at the endpoint. Each call
opens a session and posts one message with `format: json_schema`. opencode
enforces the schema with a StructuredOutput tool call and validates it. This
is not vLLM guided decoding. The model must call the tool by itself.
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import socket
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import httpx

from .llm import Client

AGENT = "glassriver"
_NO_TOOLS = ["bash", "edit", "write", "read", "glob", "grep", "list", "webfetch", "websearch",
             "task", "todowrite", "todoread", "patch", "skill", "lsp"]


def make_client(cfg: dict, ep: dict):
    """llm.Client unless harness is "opencode" and the endpoint is local and free."""
    if cfg.get("harness", "llm") == "opencode" and not any(ep.get("usd_per_m", [0, 0])):
        return OpencodeClient(ep)
    return Client(ep)


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class OpencodeClient:
    def __init__(self, ep: dict, timeout: float = 300.0, binary: str | None = None):
        self.ep, self.timeout = ep, timeout
        self.binary = binary or os.environ.get("OPENCODE_BIN") or shutil.which("opencode") \
            or str(Path("~/.local/bin/opencode").expanduser())
        self.log = ep.get("call_log")
        self.proc: subprocess.Popen | None = None
        self.http: httpx.AsyncClient | None = None
        self._lock = asyncio.Lock()
        self.last_usage: dict | None = None

    async def _start(self) -> None:
        async with self._lock:
            if self.http:
                return
            self.tmp = tempfile.mkdtemp(prefix="opencode-")
            cfgfile = Path(self.tmp) / "opencode.json"
            mid = self.ep["model"]
            cfgfile.write_text(json.dumps({
                "share": "disabled", "autoupdate": False,
                "provider": {"local": {
                    "npm": "@ai-sdk/openai-compatible", "name": "local",
                    "options": {"baseURL": self.ep["base_url"].split("|")[0].strip(), "apiKey": self.ep.get("api_key") or "EMPTY"},
                    "models": {mid: {"name": mid, "limit": {"context": 32768, "output": 8192}}},
                }},
                "model": f"local/{mid}",
                "agent": {AGENT: {"mode": "primary", "tools": {t: False for t in _NO_TOOLS}, "prompt": "Answer only with the requested structured output."}},
            }))
            port = _free_port()
            env = {**os.environ, "OPENCODE_CONFIG": str(cfgfile)}
            self.proc = subprocess.Popen(
                [self.binary, "serve", "--port", str(port), "--hostname", "127.0.0.1"],
                cwd=self.tmp, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            self.http = httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}", timeout=self.timeout)
            for _ in range(100):
                try:
                    await self.http.get("/session")
                    return
                except httpx.HTTPError:
                    await asyncio.sleep(0.2)
            raise RuntimeError("opencode serve did not start")

    async def json(self, system: str, user: str, schema: dict, name: str, max_tokens: int = 4096) -> Any:
        # max_tokens is not forwarded: opencode takes the model's output limit from its config.
        await self._start()
        last: Exception | None = None
        for attempt in range(3):
            try:
                s = await self.http.post("/session", json={})
                s.raise_for_status()
                sid = s.json()["id"]
                r = await self.http.post(f"/session/{sid}/message", json={
                    "agent": AGENT, "system": system,
                    "format": {"type": "json_schema", "schema": schema},
                    "parts": [{"type": "text", "text": user}],
                })
                r.raise_for_status()
                info = r.json()["info"]
                self.last_usage = info.get("tokens")
                if info.get("error"):
                    raise RuntimeError(f"{name}: opencode error {str(info['error'])[:200]}")
                if info.get("structured") is None:
                    raise ValueError("no structured output")
                self._log(name, self.last_usage, None)
                return info["structured"]
            except (httpx.HTTPError, ValueError, KeyError) as e:
                last = e
                self._log(name, None, f"{type(e).__name__}: {str(e)[:200]}")
                await asyncio.sleep(2**attempt)
        raise RuntimeError(f"{name}: {last}")

    def _log(self, name, usage, error) -> None:
        if not self.log:
            return
        Path(self.log).parent.mkdir(parents=True, exist_ok=True)
        with open(self.log, "a") as f:
            f.write(json.dumps({"harness": "opencode", "call": name, "usage": usage, "error": error}) + "\n")

    async def aclose(self) -> None:
        if self.http:
            await self.http.aclose()
        if self.proc:
            self.proc.terminate()
            try:
                self.proc.wait(10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        if getattr(self, "tmp", None):
            shutil.rmtree(self.tmp, ignore_errors=True)
