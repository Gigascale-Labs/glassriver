"""GB 23: the GR 66 verdict files and their manifest agree (no model, no network)."""
import hashlib
import json
from pathlib import Path

DIR = Path(__file__).resolve().parents[1] / "leads/research/gpu-queue"
MANIFEST = json.loads((DIR / "gb23-gr66-manifest.json").read_text())


def test_manifest_matches_each_file():
    assert set(MANIFEST["files"]) == {"gb23-paper-release.jsonl", "gb23-rest.jsonl"}
    for name, info in MANIFEST["files"].items():
        raw = (DIR / name).read_bytes()
        rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
        assert hashlib.sha256(raw).hexdigest() == info["sha256"]
        assert len(rows) == info["rows"] == len({r["id"] for r in rows})
        assert sorted(r["id"] for r in rows if r["reason"] == "unread") == info["ungated_ids_unread"]
        assert all(r["model"] and r["code"] and r["at"] for r in rows)  # model, code version and date on every row
        assert all(r["verdict"] in ("in", "out") for r in rows)
        assert all(r["id"].split("|")[0] in ("evals", "guardrails", "interp", "incidents") for r in rows)  # malformed id fails here
