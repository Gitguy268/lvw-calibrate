import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import calib  # noqa: E402


class CalibTest(unittest.TestCase):
    def test_strings_finds_long_values_in_nested_json(self):
        rec = {"a": "short", "b": ["x" * 50, {"c": "y" * 40}], "d": 3}
        self.assertEqual(calib.strings(rec, []), ["x" * 50, "y" * 40])

    def test_take_respects_budget(self):
        out = calib.take(["a" * 30, "b" * 30, "c" * 30], 45)
        self.assertEqual(sum(map(len, out)), 45)
        self.assertEqual(out[1], "b" * 15)

    def test_read_own_jsonl_and_gzip(self):
        import gzip
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "x.jsonl.gz"
            p.write_bytes(gzip.compress((json.dumps({"t": "z" * 60}) + "\n").encode()))
            self.assertEqual(calib.read_own(p), ["z" * 60])


if __name__ == "__main__":
    unittest.main()
