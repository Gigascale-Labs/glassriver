"""GR 105: gate rules and collectors for mitigations, taxonomies and model cards. No model, no network."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "leads")]
import catalog_collect
import catalog_discover
import catalog_gate
from entries import SPEC

NEW = ("mitigations", "taxonomies", "modelcards")


class Rules(unittest.TestCase):
    def test_each_new_catalogue_has_gate_rules_and_a_scope_page(self):
        for name in NEW:
            self.assertIn(name, catalog_gate.PAGES)
            self.assertTrue(catalog_gate.USES[name] and catalog_gate.EXTRA[name])
            scope = catalog_gate.scope_text(name)  # Everything before "## Sources".
            self.assertIn("Rejection reasons", scope)
            self.assertNotIn("| Source |", scope)
            self.assertIn(name, catalog_collect.SIGNAL)

    def test_each_rejection_reason_in_the_spec_page_is_a_word_without_spaces(self):
        for name in NEW:
            text = catalog_gate.scope_text(name)
            reasons = [line.split("`")[1] for line in text.splitlines() if line.startswith("| `")]
            self.assertTrue(reasons)
            self.assertIn("not-credible" if name != "modelcards" else "no-safety-section", reasons)

    def test_the_topic_signal_screens_by_catalogue(self):
        self.assertTrue(catalog_collect.SIGNAL["mitigations"].search("Trusted monitoring for untrusted agents"))
        self.assertFalse(catalog_collect.SIGNAL["mitigations"].search("Quantifying urban metro waiting time"))
        self.assertTrue(catalog_collect.SIGNAL["taxonomies"].search("A taxonomy of failure modes in agents"))
        self.assertTrue(catalog_collect.SIGNAL["modelcards"].search("Phi-4 Technical Report"))


class Seeds(unittest.TestCase):
    def test_a_manual_source_reads_its_seed_file_and_a_seed_sets_its_own_review(self):
        with tempfile.TemporaryDirectory() as tmp:
            seeds = Path(tmp)
            (seeds / "developer-card-pages.json").write_text(json.dumps([
                {"name": "Report A", "links": {"Paper": "https://arxiv.org/abs/2412.08905"}, "review": "agent", "view": "safety"},
                {"name": "Report B", "links": {"Paper": "https://arxiv.org/abs/2412.08906"}}]))
            with mock.patch.object(catalog_collect, "SEEDS", seeds):
                source = {"id": "developer-card-pages", "kind": "manual", "review": "human"}
                self.assertIs(catalog_collect.collector_for(source), catalog_collect.seed_leads)
                self.assertIsNone(catalog_collect.collector_for({"id": "no-file", "kind": "manual", "review": "human"}))
                spec = {"modelcards": {"sources": [source]}}
                with mock.patch.object(catalog_collect, "CATALOG_SPECS", spec):
                    ledger = catalog_collect.run("modelcards", {}, "2026-12-16", "backfill", set())
        records = ledger["candidates"]
        a, b = records["https://arxiv.org/abs/2412.08905"], records["https://arxiv.org/abs/2412.08906"]
        self.assertEqual((a["reason"], a["review"], a["view"]), ("candidate", "agent", "safety"))
        self.assertEqual((b["reason"], b["review"]), ("human-review", "human"))

    def test_the_committed_seed_file_is_valid(self):
        rows = json.loads((ROOT / "leads/research/seed-leads/developer-card-pages.json").read_text())
        self.assertGreaterEqual(len(rows), 20)
        for row in rows:
            self.assertEqual(row["view"], "safety")
            self.assertTrue(all(u.startswith("https://") for u in row["links"].values()))
        self.assertEqual(len({tuple(r["links"].values()) for r in rows}), len(rows))


class View(unittest.TestCase):
    def test_a_long_report_keeps_its_start_and_its_safety_passages_within_the_limit(self):
        filler = "lorem ipsum dolor sit amet " * 300
        text = "title of the report. " + filler + " we ran a red team test with 200 prompts. " + filler + " the harmful rate was 3 percent. " + filler
        out = catalog_gate.safety_view(text)
        self.assertLessEqual(len(out), catalog_gate.PAGE_CHARS + 20)
        self.assertTrue(out.startswith("title of the report."))
        self.assertIn("red team test with 200 prompts", out)
        self.assertIn("harmful rate was 3 percent", out)
        self.assertEqual(catalog_gate.safety_view("short text"), "short text")

    def test_a_safety_view_reads_the_arxiv_html_page_and_falls_back_to_the_abstract(self):
        calls = []

        def read(url):
            calls.append(url)
            if "/html/" in url:
                raise OSError("404")
            return "<html>abstract text</html>"

        lead = {"links": {"Paper": "https://arxiv.org/abs/2412.08905"}, "view": "safety"}
        pages = catalog_gate.read_pages(lead, read)
        self.assertEqual(calls, ["https://arxiv.org/html/2412.08905", "https://arxiv.org/abs/2412.08905"])
        self.assertEqual(pages, {"https://arxiv.org/abs/2412.08905": "abstract text"})
        calls.clear()
        catalog_gate.read_pages({"links": {"Paper": "https://arxiv.org/abs/2412.08905"}}, read)  # No view: the abstract only.
        self.assertEqual(calls, ["https://arxiv.org/abs/2412.08905"])


class LocalDraft(unittest.TestCase):
    """The no-tool draft path of the local model (the server has no tool-call parser)."""

    def test_the_answer_is_rekeyed_by_catalogue_and_a_problem_goes_back_once(self):
        from entries import ROOT as GLASSBAY, validate_entry
        source = next(iter(sorted((GLASSBAY / "catalogs/mitigations").glob("*.json"))))
        good = json.loads(source.read_text())
        page = "<html>" + good["evidence"] + " " + "x" * 50 + "</html>"
        url = good["links"]["Paper"]
        excerpt = good["evidence"][:100]
        bad = {**good, "source": {"authors": "A. Author"}}  # A string where the validator wants a list.
        answers = [json.dumps({"entries": {good["id"]: bad}, "citations": {good["id"]: {"locator": "abstract", "excerpt": excerpt}}, "sources": []}),
                   json.dumps({"entries": {"mitigations": good}, "citations": {good["id"]: {"locator": "abstract", "excerpt": excerpt}}, "sources": []})]
        sent = []

        def send(body):
            sent.append(body)
            return {"choices": [{"message": {"content": answers[len(sent) - 1]}}]}

        lead = {"key": url, "name": good["name"], "links": {"Paper": url}}
        with mock.patch.object(catalog_gate, "read_pages", lambda lead, read=None: {catalog_gate.canonical(url): catalog_gate.visible(page)}):
            report, pages = catalog_discover.local_report("PROMPT", {"mitigations": [lead]}, "m", "2026-12-16", send=send)
        self.assertEqual(len(sent), 2)  # One repair request.
        self.assertIn("authors", sent[1]["messages"][-1]["content"])
        self.assertFalse(sent[0]["chat_template_kwargs"]["enable_thinking"])
        self.assertEqual(list(report["entries"]), ["mitigations"])
        self.assertEqual(report["sources"], sorted(pages))
        self.assertEqual(catalog_discover.entry_problems(report, "2026-12-16"), [])

    def test_an_answer_that_is_not_json_twice_gives_an_error_report(self):
        sent = []

        def send(body):
            sent.append(body)
            return {"choices": [{"message": {"content": "not json"}}]}

        with mock.patch.object(catalog_gate, "read_pages", lambda lead, read=None: {}):
            report, _ = catalog_discover.local_report("P", {"mitigations": [{"links": {}}]}, "m", "2026-12-16", send=send)
        self.assertEqual(len(sent), 2)
        self.assertIn("error", report)


if __name__ == "__main__":
    unittest.main()
