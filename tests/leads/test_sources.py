"""The structured lead sources (scripts/sources.py). Each test feeds a fake response, so no test reads the network."""
import sys
import unittest
from unittest import mock
from unittest import mock
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "leads"))
import catalog_collect
import scrape_catalog
import sources
from entries import SPEC

EVAL_YAML = """title: 'AgentHarm: Harmfulness Potential in AI Agents'
description: |
  Assesses whether AI agents might engage in harmful activities.
  Second line.
arxiv: https://arxiv.org/abs/2410.09024
group: Safeguards
tags:
  - Agent
external_assets:
  - type: huggingface
    source: ai-safety-institute/AgentHarm
    state: pinned
"""


class Inspect(unittest.TestCase):
    def test_parse_eval_yaml(self):
        meta = sources.parse_eval_yaml(EVAL_YAML)
        self.assertEqual(meta["title"], "AgentHarm: Harmfulness Potential in AI Agents")
        self.assertEqual(meta["description"], "Assesses whether AI agents might engage in harmful activities. Second line.")
        self.assertEqual((meta["group"], meta["tags"], meta["dataset"]), ("Safeguards", ["Agent"], "ai-safety-institute/AgentHarm"))

    def test_inspect_leads(self):
        urls = []
        def fetch(url):
            urls.append(url)
            if url.startswith("https://api.github.com/"):
                return [{"type": "dir", "name": "agentharm", "html_url": "https://github.com/o/r/tree/main/src/agentharm"},
                        {"type": "file", "name": "README.md"}, {"type": "dir", "name": "_private", "html_url": "x"}]
            return EVAL_YAML
        source = {"id": "inspect-evals", "repo": "o/r", "paths": ["src"]}
        (lead,) = sources.inspect_leads(source, fetch=fetch)
        self.assertEqual(lead["links"], {"Code": "https://github.com/o/r/tree/main/src/agentharm", "Paper": "https://arxiv.org/abs/2410.09024",
                                         "Dataset": "https://huggingface.co/datasets/ai-safety-institute/AgentHarm"})
        self.assertEqual(lead["details"], {"harness": ["Inspect"]})
        self.assertTrue(urls[1].endswith("/src/agentharm/eval.yaml"))
        self.assertEqual(catalog_collect.key_of(lead), "https://huggingface.co/datasets/ai-safety-institute/AgentHarm")


class Collections(unittest.TestCase):
    def test_items_become_leads_and_include_filters(self):
        data = [{"title": "Safety Benchmarks", "items": [{"type": "paper", "id": "2604.17730", "title": "MHSafeEval"},
                                                         {"type": "dataset", "id": "o/d"}, {"type": "space", "id": "o/s"}]},
                {"title": "Robot parts", "items": [{"type": "model", "id": "o/robot"}]}]
        leads = sources.hf_collection_leads({"id": "c", "search": ["safety"], "include": "safe"}, fetch=lambda url: data)
        self.assertEqual([l["links"] for l in leads], [{"Paper": "https://arxiv.org/abs/2604.17730"}, {"Dataset": "https://huggingface.co/datasets/o/d"}])


class Proceedings(unittest.TestCase):
    def test_neurips_keeps_the_benchmark_track_and_the_include_pattern(self):
        page = ('<a href="/paper_files/paper/2024/hash/aa11-Abstract-Datasets_and_Benchmarks_Track.html">WildGuard: Safety <i>tools</i></a>'
                '<a href="/paper_files/paper/2024/hash/bb22-Abstract-Datasets_and_Benchmarks_Track.html">Car Dataset</a>'
                '<a href="/paper_files/paper/2024/hash/cc33-Abstract-Conference.html">Safety in the main track</a>')
        leads = sources.neurips_leads({"id": "n", "years": [2024], "include": "safe"}, fetch=lambda url: page)
        self.assertEqual([l["name"] for l in leads], ["WildGuard: Safety tools"])
        self.assertTrue(leads[0]["links"]["Paper"].startswith("https://proceedings.neurips.cc/paper_files/paper/2024/hash/aa11"))

    def test_acl_reads_title_and_abstract_and_skips_a_missing_volume(self):
        xml = ('<collection id="2025.acl"><volume id="long"><paper id="1"><title>A <fixed-case>LLM</fixed-case> sycophancy test</title>'
               '<abstract>We release data at https://github.com/o/r.</abstract><url>2025.acl-long.1</url></paper>'
               '<paper id="2"><title>Parsing</title><abstract>Syntax.</abstract></paper></volume></collection>')
        def fetch(url):
            if "2099" in url:
                raise sources.urllib.error.HTTPError(url, 404, "no", {}, None)
            return xml
        leads = sources.acl_leads({"id": "a", "volumes": ["2099.none", "2025.acl"], "include": "sycophan"}, fetch=fetch)
        self.assertEqual(len(leads), 1)
        self.assertEqual((leads[0]["name"], leads[0]["links"]), ("A LLM sycophancy test", {"Paper": "https://aclanthology.org/2025.acl-long.1/"}))
        self.assertEqual(leads[0]["lead"]["artifacts"], ["https://github.com/o/r"])


class OpenAlex(unittest.TestCase):
    WORK = {"id": "https://openalex.org/W1", "title": "Sycophancy in models", "doi": "https://doi.org/10.48550/arxiv.2310.13548",
            "publication_date": "2023-10-20", "cited_by_count": 99, "abstract_inverted_index": {"Models": [0], "agree": [1]},
            "primary_location": {"landing_page_url": "https://arxiv.org/abs/2310.13548"}, "locations": []}

    def test_abstract_and_arxiv_link(self):
        lead = sources.openalex_lead({"id": "o"}, self.WORK, "q")
        self.assertEqual((lead["links"], lead["lead"]["snippet"], lead["lead"]["cited"]), ({"Paper": "https://arxiv.org/abs/2310.13548"}, "Models agree", 99))

    def test_a_work_with_no_paper_link_is_dropped(self):
        self.assertIsNone(sources.openalex_lead({"id": "o"}, dict(self.WORK, doi="https://doi.org/10.1/x", primary_location={}), "q"))

    def test_search_and_snowball(self):
        urls = []
        def fetch(url):
            urls.append(url)
            if "/works/doi:" in url:
                return {"id": "https://openalex.org/W77"}
            return {"results": [self.WORK]}
        original = sources.catalogue_papers
        sources.catalogue_papers = lambda catalog: ["2307.04657"]
        try:
            leads = sources.openalex_leads({"id": "o", "catalog": "evals", "search": ["sycophancy"], "snowball": ["cites", "cited_by"], "seeds": 1},
                                           fetch=fetch)
        finally:
            sources.catalogue_papers = original
        self.assertEqual(len(leads), 3)
        self.assertTrue(any("title_and_abstract.search%3Asycophancy" in u for u in urls))
        self.assertTrue(any("cites%3AW77" in u for u in urls) and any("cited_by%3AW77" in u for u in urls))


class Lists(unittest.TestCase):
    README = """# Awesome
| [Neat SAE paper for models](https://arxiv.org/abs/2407.02646) | [code](https://github.com/o/neat) |
- [osmosis/Guard-0.6B](https://huggingface.co/osmosis/Guard-0.6B) 0.6B token-classification
- [Home](https://github.com/topics/guard) not a lead
- Bare link https://huggingface.co/datasets/o/data here
- [Neat SAE paper for models](https://arxiv.org/abs/2407.02646) repeated
"""

    def test_awesome_list(self):
        leads = sources.awesome_leads({"id": "w", "repos": ["a/b"]}, fetch=lambda url: self.README)
        self.assertEqual([(l["name"], l["links"]) for l in leads], [
            ("Neat SAE paper for models", {"Paper": "https://arxiv.org/abs/2407.02646", "Code": "https://github.com/o/neat"}),
            ("osmosis/Guard-0.6B", {"Weights": "https://huggingface.co/osmosis/Guard-0.6B"}),
            ("o/data", {"Dataset": "https://huggingface.co/datasets/o/data"})])

    def test_github_search_skips_forks_and_small_repos(self):
        repo = {"full_name": "o/r", "html_url": "https://github.com/o/r", "stargazers_count": 90, "description": "d", "created_at": "2025-01-01T00:00:00Z",
                "topics": ["x"], "license": {"spdx_id": "MIT"}}
        data = {"items": [repo, dict(repo, full_name="o/fork", fork=True), dict(repo, full_name="o/small", stargazers_count=3)]}
        leads = sources.github_search_leads({"id": "g", "search": ["topic:x"], "min_stars": 30}, fetch=lambda url: data)
        self.assertEqual([(l["name"], l["license"], l["lead"]["stars"]) for l in leads], [("o/r", "mit", 90)])


class Wiring(unittest.TestCase):
    def test_every_spec_source_has_a_collector_or_a_manual_note(self):
        for catalog, spec in SPEC["catalogs"].items():
            for source in spec["sources"]:
                self.assertTrue(source["kind"] in scrape_catalog.COLLECTORS or source.get("note"), f"{catalog}/{source['id']}")

    def test_paper_sources_need_a_topic_word(self):
        lead = lambda name, **meta: {"name": name, "links": {"Paper": "p"}, "lead": meta}
        for kind in ("neurips", "acl-anthology", "openalex"):
            self.assertEqual(catalog_collect.screen("evals", {"kind": kind}, lead("Car dataset")), "no topic signal")
            self.assertIsNone(catalog_collect.screen("evals", {"kind": kind}, lead("A safety benchmark")))
        self.assertIsNone(catalog_collect.screen("evals", {"kind": "awesome-list"}, lead("Car dataset")))

    def test_rank_uses_stars_or_citations_when_downloads_are_missing(self):
        a = {"key": "a", "links": {"Code": "c"}, "stars": 500}
        b = {"key": "b", "links": {"Code": "c"}, "cited": 40}
        self.assertLess(catalog_collect.rank(a), catalog_collect.rank(b))


class Shadowed(unittest.TestCase):
    def test_a_richer_lead_replaces_a_poorer_one(self):
        rec = lambda links, **more: {"links": links, "reason": "candidate", **more}
        records = {"code": rec({"Code": "https://github.com/o/r"}),
                   "data": rec({"Code": "https://github.com/o/r", "Dataset": "https://huggingface.co/datasets/o/d"}),
                   "judged": rec({"Paper": "https://arxiv.org/abs/2401.00001"}, gate={"verdict": "in"}),
                   "paper": rec({"Paper": "https://arxiv.org/abs/2401.00001", "Code": "https://github.com/o/p"}),
                   "alone": rec({"Paper": "https://arxiv.org/abs/2402.00002"})}
        catalog_collect.drop_shadowed(records)
        self.assertEqual(sorted(records), ["alone", "data", "judged", "paper"])


class Rejected(unittest.TestCase):
    def test_a_gated_out_lead_stays_out_when_a_source_lists_it_again(self):
        ledger = {"candidates": {"https://huggingface.co/o/m": {"links": {"Weights": "https://huggingface.co/o/m"}, "reason": "gated-out",
                                                              "review": "agent", "gate": {"verdict": "out"}}}}
        fake = lambda url: [{"id": "o/m", "tags": [], "downloads": 1}]
        source = {"id": "t", "kind": "hf-hub", "scope": "models", "search": ["x"], "map": {"id": "links.Weights"}, "review": "agent"}
        with mock.patch.dict(SPEC["catalogs"]["guardrails"], {"sources": [source]}):
            catalog_collect.run("guardrails", ledger, "2026-12-14", "daily", set(), fetch=fake, limit=1)
        self.assertEqual(ledger["candidates"]["https://huggingface.co/o/m"]["reason"], "gated-out")


class Mode(unittest.TestCase):
    def test_a_backfill_does_nothing_in_test_mode_and_only_restricts_sources(self):
        import io, json, tempfile
        from contextlib import redirect_stdout
        with tempfile.TemporaryDirectory() as folder:
            argv = ["catalog_collect.py", folder, "--backfill"]
            out = io.StringIO()
            with mock.patch.object(catalog_collect, "collection_mode", lambda: "test"), mock.patch.object(sys, "argv", argv), redirect_stdout(out):
                catalog_collect.main()
            self.assertIn("Collection mode is test", out.getvalue())
            self.assertEqual(list(Path(folder).iterdir()), [])
        self.assertIn(catalog_collect.collection_mode(), ("test", "prod"))
        ledger = {}
        with mock.patch.object(sources, "get_json", lambda url, delay=0: {"items": []}):
            catalog_collect.run("guardrails", ledger, "2026-12-14", "backfill", set(), fetch=lambda url: {"items": []}, limit=1, only={"github-guardrails"})
        self.assertEqual([c["source"] for c in ledger["runs"][-1]["coverage"]], ["github-guardrails"])


if __name__ == "__main__":
    unittest.main()
