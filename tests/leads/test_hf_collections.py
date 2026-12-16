import io
import sys
import unittest
import urllib.error
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "leads"))
import hf_collections


def http_error(code):
    return urllib.error.HTTPError("https://huggingface.co/api", code, "x", {}, None)


class Add404Test(unittest.TestCase):
    def run_sync(self, code):
        def fake_call(method, path, token, body=None):
            if method == "GET":
                return {"items": []}
            if method == "POST":
                raise http_error(code)
        out, err = io.StringIO(), io.StringIO()
        with mock.patch.object(hf_collections, "call", fake_call), \
                mock.patch.object(hf_collections, "wanted", return_value={("paper", "2601.10543"): "n"}), \
                mock.patch.object(hf_collections, "meta", return_value={"title": "t", "description": "d"}), \
                redirect_stdout(out), redirect_stderr(err):
            errors = hf_collections.sync("c", {"t": "o/slug"}, "tok", True)
        return errors, out.getvalue(), err.getvalue()

    def test_404_is_skipped(self):
        errors, out, err = self.run_sync(404)
        self.assertEqual(errors, [])
        self.assertIn("SKIPPED (HTTP 404) paper 2601.10543", out)
        self.assertIn("WARNING", err)

    def test_other_errors_fail(self):
        for code in (403, 500):
            errors, _, _ = self.run_sync(code)
            self.assertEqual(errors, [f"add paper 2601.10543: HTTP {code}"])


if __name__ == "__main__":
    unittest.main()
