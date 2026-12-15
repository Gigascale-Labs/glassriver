"""Fetch: download each gated paper's arXiv source and flatten it to text.

LaTeX first: tables survive as rows and cells. PDF only when arXiv has no
source. Archives are untrusted: tar extraction uses the 'data' filter (no
absolute paths, no `..`, no links out, no devices) and a size cap.
"""

from __future__ import annotations

import gzip
import io
import re
import tarfile
import time
from pathlib import Path

import httpx

from . import db

MAX_BYTES = 50 * 1024 * 1024
UA = "glassriver/0.1 (research pipeline; +https://github.com/Gigascale-Labs/glassriver)"
INPUT = re.compile(r"\\(?:input|include)\s*\{([^}]+)\}")


def flatten_tex(root: Path, max_depth: int = 8) -> str:
    """The main .tex file with \\input and \\include resolved, comments removed."""
    texs = sorted(root.rglob("*.tex"))
    main = next(
        (p for p in texs if "\\documentclass" in _read(p) and "\\begin{document}" in _read(p)),
        texs[0] if texs else None,
    )
    if main is None:
        return ""

    def expand(path: Path, depth: int) -> str:
        text = strip_comments(_read(path))
        if depth >= max_depth:
            return text

        def sub(m: re.Match) -> str:
            name = m.group(1).strip()
            for cand in (root / name, root / f"{name}.tex", path.parent / name, path.parent / f"{name}.tex"):
                cand = cand.resolve()
                if cand.is_file() and root.resolve() in cand.parents:
                    return expand(cand, depth + 1)
            return ""

        return INPUT.sub(sub, text)

    return expand(main, 0)


def strip_comments(tex: str) -> str:
    # A `%` not preceded by a backslash starts a comment.
    return re.sub(r"(?<!\\)%.*", "", tex)


def _read(p: Path) -> str:
    return p.read_bytes()[:MAX_BYTES].decode("utf-8", errors="replace")


def unpack(data: bytes, dest: Path) -> str:
    """Write the e-print to dest. Returns 'latex', 'pdf' or 'none'."""
    dest.mkdir(parents=True, exist_ok=True)
    if data[:5] == b"%PDF-":
        (dest / "paper.pdf").write_bytes(data)
        return "pdf"
    if data[:2] == b"\x1f\x8b":
        data = gzip.decompress(data)[:MAX_BYTES]
    try:
        with tarfile.open(fileobj=io.BytesIO(data)) as tar:
            tar.extractall(dest, filter="data")
        return "latex" if any(dest.rglob("*.tex")) else "none"
    except tarfile.FilterError:
        # A member tried to leave dest, or was a link or device. Reject the
        # whole archive; the caller falls back to the PDF.
        return "none"
    except tarfile.TarError:
        # A single gzipped .tex file, not a tarball.
        if b"\\documentclass" in data[:20000] or b"\\begin{" in data:
            (dest / "main.tex").write_bytes(data)
            return "latex"
        return "none"


def to_text(cache: Path, aid: str) -> str:
    """The cached paper as one text: flattened LaTeX, or PDF text."""
    d = cache / aid
    if (d / "flat.tex").exists():
        return (d / "flat.tex").read_text()
    if (d / "paper.pdf").exists():
        import fitz  # pymupdf

        with fitz.open(d / "paper.pdf") as doc:
            return "\n\n".join(page.get_text() for page in doc)
    return ""


def fetch(cfg: dict, limit: int | None = None) -> dict[str, int]:
    con = db.work(cfg)
    rows = con.execute(
        "SELECT arxiv_id FROM corpus WHERE gate = 'yes' AND source_fmt IS NULL ORDER BY arxiv_id"
        + (f" LIMIT {int(limit)}" if limit else "")
    ).fetchall()
    cache = Path(cfg["source_cache"])
    counts = {"latex": 0, "pdf": 0, "none": 0, "error": 0}
    with httpx.Client(headers={"User-Agent": UA}, timeout=120, follow_redirects=True) as http:
        for i, r in enumerate(rows):
            aid = r["arxiv_id"]
            if i:
                time.sleep(cfg["arxiv_delay_s"])
            try:
                fmt = _fetch_one(http, aid, cache / aid)
                con.execute(
                    "UPDATE corpus SET source_fmt = ?, fetch_error = NULL WHERE arxiv_id = ?", (fmt, aid)
                )
                counts[fmt] += 1
            except Exception as e:  # noqa: BLE001
                con.execute("UPDATE corpus SET fetch_error = ? WHERE arxiv_id = ?", (str(e)[:300], aid))
                counts["error"] += 1
            con.commit()
    return counts


def _fetch_one(http: httpx.Client, aid: str, dest: Path) -> str:
    res = http.get(f"https://arxiv.org/e-print/{aid}")
    res.raise_for_status()
    data = res.content[:MAX_BYTES]
    fmt = unpack(data, dest / "src")
    if fmt == "latex":
        (dest / "flat.tex").write_text(flatten_tex(dest / "src"))
    elif fmt == "pdf":
        (dest / "src" / "paper.pdf").rename(dest / "paper.pdf")
    if fmt == "none":
        # No usable source: fall back to the PDF.
        time.sleep(3)
        pdf = http.get(f"https://arxiv.org/pdf/{aid}")
        pdf.raise_for_status()
        if pdf.content[:5] == b"%PDF-":
            dest.mkdir(parents=True, exist_ok=True)
            (dest / "paper.pdf").write_bytes(pdf.content[:MAX_BYTES])
            fmt = "pdf"
    return fmt
