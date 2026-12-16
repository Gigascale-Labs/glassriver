import httpx
import pytest

from glassriver import config, db, las_site

PAGE = """<html><body><div class="space-y-14">
<section id="2026-12-15"><h2>2026-12-15</h2><p>187 fetched</p><div>
<article id="paper-2612.23686"><h3><a href="https://arxiv.org/abs/2612.23686">PaRD-Act: Persona <b>Rationale</b></a></h3>
<p>A One, B Two</p><p>2612.23686<!-- --> &middot; nearest in the canon: <a href="x">Y</a></p>
<p>Proposes   a teacher-student framework.</p>
<details><summary>1 open question</summary><ul><li>Why?</li></ul></details></article>
<article id="paper-2612.24148"><h3><a href="u">Second paper</a></h3><p>C</p><p>2612.24148</p><p>Second summary.</p></article>
</div></section>
<section id="2026-12-10"><article id="paper-2612.10000"><h3><a href="u">Old paper</a></h3><p>D</p><p>id</p><p>Old summary.</p></article>
<article id="paper-notanid"><h3><a href="u">Bad</a></h3><p>D</p><p>id</p><p>Bad.</p></article></section>
</body></html>"""


def test_parse_papers():
    ps = las_site.parse_papers(PAGE)
    assert [p["arxiv_id"] for p in ps] == ["2612.23686", "2612.24148", "2612.10000"]
    assert ps[0]["title"] == "PaRD-Act: Persona Rationale"
    assert ps[0]["summary"] == "Proposes a teacher-student framework."
    assert ps[0]["authors"] == "A One, B Two"
    assert ps[0]["day"] == "2026-12-15" and ps[2]["day"] == "2026-12-10"


def test_from_site_since_skip_and_idempotent(tmp_path):
    cfg = dict(config.load())
    cfg["work_db"] = tmp_path / "work.sqlite"
    seen, new = las_site.from_site(cfg, since="2026-12-15", skip_ids={"2612.24148"}, html=PAGE)
    assert (seen, new) == (2, 1)
    assert las_site.from_site(cfg, since="2026-12-15", skip_ids={"2612.24148"}, html=PAGE) == (2, 0)
    con = db.work(cfg)
    row = con.execute("SELECT title, abstract, published FROM corpus").fetchone()
    assert row["published"] == "2026-12-15" and row["abstract"].startswith("Proposes")


def test_fetch_page_retries_then_raises(monkeypatch):
    calls = []

    def handler(request):
        calls.append(request.headers["user-agent"])
        return httpx.Response(503)

    real = httpx.Client
    monkeypatch.setattr(las_site.httpx, "Client", lambda **kw: real(transport=httpx.MockTransport(handler), **kw))
    monkeypatch.setattr(las_site.time, "sleep", lambda s: None)
    with pytest.raises(RuntimeError):
        las_site.fetch_page("http://x/papers", retries=3)
    assert len(calls) == 3 and calls[0].startswith("glassriver-live")
