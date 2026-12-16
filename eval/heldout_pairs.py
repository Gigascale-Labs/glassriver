"""Build candidate pairs the #12 patch never saw: embedding cosine in [LO, 0.80),
never asked before (not in merge_decisions). Judge A (Qwen) keeps those it calls same.
Usage: python eval/heldout_pairs.py OUT.jsonl
"""
import asyncio, json, sys
from collections import Counter, defaultdict

from sentence_transformers import SentenceTransformer

from glassriver import config, db
from glassriver.consolidate import KINDS, GENERIC, key, _ask

LO = 0.68
cfg = config.load()
con = db.published(cfg)
model = SentenceTransformer(cfg["embed_model"], device="cpu")
ep = config.endpoint(cfg, "consolidate")
out = []
for kind, col in KINDS.items():
    by = defaultdict(Counter)
    for (n,) in con.execute(f"SELECT {col} FROM results WHERE {col} IS NOT NULL"):
        k = key(n)
        if k and k not in GENERIC:
            by[k][n] += 1
    keys = sorted(by)
    sp = {k: by[k].most_common(1)[0][0] for k in keys}
    seen = {(r["a"], r["b"]) for r in con.execute("SELECT a,b FROM merge_decisions WHERE kind=?", (kind,))}
    v = model.encode([sp[k] for k in keys], normalize_embeddings=True)
    s = v @ v.T
    pairs = [tuple(sorted((keys[i], keys[j]))) for i in range(len(keys)) for j in range(i + 1, len(keys)) if LO <= s[i, j] < 0.80]
    pairs = [p for p in pairs if p not in seen]
    res = dict(asyncio.run(_ask(ep, kind, pairs, sp, 8, "consolidate.md")))
    n = 0
    for p, r in res.items():
        if not isinstance(r, BaseException) and r["same"]:
            out.append({"kind": kind, "a": p[0], "b": p[1], "spell_a": sp[p[0]], "spell_b": sp[p[1]]}); n += 1
    print(kind, "new pairs", len(pairs), "A says same", n, file=sys.stderr)
open(sys.argv[1], "w").write("".join(json.dumps(d, ensure_ascii=False) + "\n" for d in out))
