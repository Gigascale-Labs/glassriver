"""The Inspect lead file and its local gate (leads/inspect_leads.py). No test reads the network or calls a model."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "leads"))
import inspect_leads

CODE = "https://github.com/UKGovernmentBEIS/inspect_evals/tree/main/src/inspect_evals/"


class InspectLeads(unittest.TestCase):
    def test_task_name(self):
        self.assertEqual(inspect_leads.task_name({"Code": CODE + "agent_bench"}), "inspect_evals/agent_bench")
        self.assertEqual(inspect_leads.task_name({"Code": "https://example.org/x"}), "")

    def test_build_keeps_inspect_leads_only(self):
        ledger = {"candidates": {
            CODE + "a_b": {"name": "A", "sources": ["inspect-evals"], "links": {"Code": CODE + "a_b"}, "reason": "candidate"},
            "https://huggingface.co/datasets/x/y": {"name": "Y", "sources": ["hf-datasets", "inspect-evals"],
                                                     "links": {"Dataset": "https://huggingface.co/datasets/x/y", "Code": CODE + "y"},
                                                     "reason": "gated-out", "gate": {"verdict": "out"}},
            "https://huggingface.co/datasets/z/z": {"name": "Z", "sources": ["hf-datasets"], "links": {}, "reason": "candidate"}}}
        with tempfile.TemporaryDirectory() as d:
            ledger_path, out = Path(d, "evals.json"), Path(d, "out.json")
            ledger_path.write_text(json.dumps(ledger))
            data = inspect_leads.build(ledger_path, out)
        self.assertEqual(data["count"], 2)
        self.assertEqual(data["unjudged"], 1)
        self.assertEqual([r["inspect_task"] for r in data["leads"]], ["inspect_evals/a_b", "inspect_evals/y"])

    def test_gate_refuses_a_remote_endpoint(self):
        with tempfile.TemporaryDirectory() as d:
            status = Path(d, "s.json")
            status.write_text(json.dumps({"model": "m", "base_url": "https://openrouter.ai/api/v1"}))
            with self.assertRaises(SystemExit):
                inspect_leads.local_target(status, {})
            status.write_text(json.dumps({"model": "m", "base_url": "http://127.0.0.1:8301/v1"}))
            self.assertEqual(inspect_leads.local_target(status, {}), ("m", "http://127.0.0.1:8301/v1"))


if __name__ == "__main__":
    unittest.main()
