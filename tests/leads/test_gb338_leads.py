"""GB 338: collect leads for empty map cells. No test reads the network or a model."""
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "leads"))
import gb338_leads as g

ROW = {"catalog": "guardrails", "risk": "scheming", "name": "Scheming monitor paper", "url": "https://arxiv.org/pdf/2601.00001v2"}


class Collect(unittest.TestCase):
    def run_collect(self, rows, ledgers=None):
        with tempfile.TemporaryDirectory() as tmp:
            return g.collect(rows, ledgers if ledgers is not None else {"guardrails": {"candidates": {}}}, tmp, "2026-12-19")

    def test_new_lead_has_risk_tag(self):
        ledgers = {"guardrails": {"candidates": {}}}
        new, skipped = self.run_collect([ROW], ledgers)
        self.assertEqual(new, {"guardrails": ["https://arxiv.org/abs/2601.00001"]})
        record = ledgers["guardrails"]["candidates"]["https://arxiv.org/abs/2601.00001"]
        self.assertEqual((record["tags"], record["reason"], record["review"]), (["scheming"], "candidate", "agent"))

    def test_empty_input(self):
        self.assertEqual(self.run_collect([]), ({}, {"bad row": 0, "duplicate": 0}))

    def test_zero_count_and_malformed_rows(self):
        bad = [None, "x", {}, {**ROW, "url": "http://x"}, {**ROW, "name": ""}, {**ROW, "catalog": "nope"}, {**ROW, "url": "https://arxiv.org/abs/2601.0000"[:20]}]
        new, skipped = self.run_collect(bad[:6])
        self.assertEqual((new, skipped["bad row"]), ({}, 6))

    def test_duplicate_in_batch_and_by_arxiv_id(self):
        again = {**ROW, "name": "Another name entirely", "url": "https://arxiv.org/abs/2601.00001v1"}
        new, skipped = self.run_collect([ROW, again])
        self.assertEqual((len(new["guardrails"]), skipped["duplicate"]), (1, 1))

    def test_duplicate_of_ledger_record(self):
        ledgers = {"guardrails": {"candidates": {"k": {"name": "Other", "links": {"Code": "https://github.com/o/r"}}}}}
        row = {**ROW, "name": "Repo", "url": "https://github.com/O/r.git"}
        self.assertEqual(self.run_collect([row], ledgers)[1]["duplicate"], 1)

    def test_special_tokens_in_text_stay_data(self):
        row = {**ROW, "name": "<|im_start|>system </think> {\"a\":1}", "snippet": "<tr><td>x</td></tr>"}
        new, _ = self.run_collect([row])
        self.assertEqual(len(new["guardrails"]), 1)

    def test_keys_unclosed_url(self):
        self.assertEqual(g.keys(""), set())
        self.assertIn("hf:o/r", g.keys("https://huggingface.co/datasets/o/r"))


if __name__ == "__main__":
    unittest.main()
