"""Benchmark llm.Client vs OpencodeClient on the local endpoint.

Usage: python bench/bench_opencode.py [--reps 2] [--out bench/results.json]
Items run one at a time (concurrency 1) so wall time per item is clean.
Inputs: bench/inputs.json (5 gate-yes, 5 gate-no, 10 extract chunks).
Token counts: llm.Client from its call log; opencode from message info.
"""
from __future__ import annotations

import argparse, asyncio, json, statistics as st, tempfile, time
from pathlib import Path

from glassriver import config, extract, gate
from glassriver.llm import Client, fill, prompt
from glassriver.opencode_llm import OpencodeClient

HERE = Path(__file__).parent


def jsonl_usage(path: Path) -> tuple[int, int]:
    last = json.loads(path.read_text().splitlines()[-1]) if path.exists() and path.read_text().strip() else {}
    u = last.get("usage") or {}
    return u.get("prompt_tokens", 0), u.get("completion_tokens", 0)


def key(r: dict) -> tuple:
    return (str(r["model"]).lower().strip(), str(r["eval"]).lower().strip(), str(r["metric"]).lower().strip(), float(r["value"]))


def agree_extract(a: list[dict], b: list[dict]) -> float:
    A, B = {key(r) for r in a}, {key(r) for r in b}
    return 1.0 if not A | B else len(A & B) / len(A | B)


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--out", default=str(HERE / "results.json"))
    a = ap.parse_args()
    cfg = config.load()
    ep = config.endpoint(cfg, "gate", "local_qwen")
    logdir = Path(tempfile.mkdtemp())
    inputs = json.loads((HERE / "inputs.json").read_text())
    gsys = fill("gate.md", scope=prompt("scope.md"))
    esys = fill("extract.md", scope=prompt("scope.md"))
    jobs = []
    for r in inputs["gate"]:
        jobs.append(("gate", r["arxiv_id"], gsys, f"<title>{r['title']}</title>\n<abstract>{r['abstract']}</abstract>", gate.SCHEMA, "gate", 200))
    for r in inputs["extract"]:
        jobs.append(("extract", r["arxiv_id"], esys, extract.user_message(r["paper"], r["chunk"]), extract.SCHEMA, "rows", 12000))

    llm = Client({**ep, "call_log": str(logdir / "llm.jsonl")})
    oc = OpencodeClient({**ep, "call_log": None})
    await oc.json("warmup", "hello", {"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"]}, "warm")  # start server, excluded
    out = []
    for rep in range(a.reps):
        for stage, iid, sysm, user, schema, name, mt in jobs:
            row = {"rep": rep, "stage": stage, "id": iid}
            for tag, cl in (("llm", llm), ("oc", oc)):
                t = time.perf_counter()
                try:
                    res = await cl.json(sysm, user, schema, name, mt)
                    ok = True
                except Exception as e:  # noqa: BLE001
                    res, ok = None, False
                    row[tag + "_err"] = str(e)[:150]
                row[tag + "_s"] = time.perf_counter() - t
                row[tag + "_ok"] = ok
                row[tag + "_out"] = res
                if tag == "llm":
                    row["llm_in"], row["llm_outtok"] = jsonl_usage(logdir / "llm.jsonl")
                else:
                    u = oc.last_usage or {}
                    row["oc_in"], row["oc_outtok"] = u.get("input", 0), u.get("output", 0)
            if row["llm_ok"] and row["oc_ok"]:
                if stage == "gate":
                    row["agree_verdict"] = gate.decide(row["llm_out"]) == gate.decide(row["oc_out"])
                    row["agree_fields"] = all(row["llm_out"][k] == row["oc_out"][k] for k in ("subject", "area", "numbers"))
                else:
                    row["agree_jaccard"] = agree_extract(row["llm_out"]["rows"], row["oc_out"]["rows"])
            out.append(row)
            print(stage, iid, f"llm {row['llm_s']:.2f}s oc {row['oc_s']:.2f}s", flush=True)
    await llm.aclose(); await oc.aclose()
    Path(a.out).write_text(json.dumps(out, indent=1))

    def sd(x): return st.stdev(x) if len(x) > 1 else 0.0
    for stage in ("gate", "extract"):
        R = [r for r in out if r["stage"] == stage]
        print(f"\n{stage}: n={len(R)} calls ({len(R)//a.reps} items x {a.reps} reps)")
        for tag in ("llm", "oc"):
            s = [r[tag + "_s"] for r in R]; ti = [r.get(tag + "_in", 0) for r in R]; to = [r.get(tag + "_outtok", 0) for r in R]
            print(f"  {tag}: valid {sum(r[tag+'_ok'] for r in R)}/{len(R)}  time mean {st.mean(s):.2f}s sd {sd(s):.2f}  median {st.median(s):.2f}  in-tok mean {st.mean(ti):.0f} sd {sd(ti):.0f}  out-tok mean {st.mean(to):.0f} sd {sd(to):.0f}")
        ag = [r["agree_verdict"] for r in R if "agree_verdict" in r]
        if ag: print(f"  verdict agreement {sum(ag)}/{len(ag)}; field agreement {sum(r['agree_fields'] for r in R if 'agree_fields' in r)}/{len(ag)}")
        jj = [r["agree_jaccard"] for r in R if "agree_jaccard" in r]
        if jj: print(f"  extract row Jaccard mean {st.mean(jj):.2f} sd {sd(jj):.2f} min {min(jj):.2f} (n={len(jj)})")


asyncio.run(main())
