import json

from glassriver import ingest


def test_glassbay_arxiv_ids(tmp_path):
    d = tmp_path / "catalogs" / "evals"
    d.mkdir(parents=True)
    (d / "a.json").write_text(json.dumps({"id": "a", "links": {"Paper": "https://arxiv.org/abs/2406.14598v2"}, "evidence": "see arXiv:2308.01263"}))
    (d / "b.json").write_text(json.dumps({"id": "b", "links": {}}))
    assert ingest.glassbay_arxiv_ids(tmp_path) == {"2406.14598": ["evals/a"], "2308.01263": ["evals/a"]}
