import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from src.jsample import main


def write_dataset(path, count):
    with path.open("w", encoding="utf-8") as handle:
        for idx in range(count):
            label = "pos" if idx % 2 == 0 else "neg"
            handle.write(json.dumps({"id": idx, "label": label}) + "\n")


class CliTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.data = self.root / "data.jsonl"
        write_dataset(self.data, 20)

    def run_cli(self, argv):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = main(argv)
        return code, out.getvalue(), err.getvalue()

    def test_samples_requested_number(self):
        out_dir = self.root / "out"
        code, output, _ = self.run_cli(
            [str(self.data), "--n", "5", "--seed", "42", "--out-dir", str(out_dir)]
        )
        self.assertEqual(code, 0)
        self.assertIn("sample: 5 records", output)
        rows = (out_dir / "sample.jsonl").read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(rows), 5)

    def test_split_writes_two_files(self):
        out_dir = self.root / "split"
        code, output, _ = self.run_cli(
            [str(self.data), "--n", "10", "--split", "--out-dir", str(out_dir)]
        )
        self.assertEqual(code, 0)
        self.assertIn("label key: label", output)
        self.assertTrue((out_dir / "train.jsonl").exists())
        self.assertTrue((out_dir / "val.jsonl").exists())

    def test_seed_is_reproducible(self):
        first = self.root / "a"
        second = self.root / "b"
        self.run_cli([str(self.data), "--n", "6", "--seed", "9", "--out-dir", str(first)])
        self.run_cli([str(self.data), "--n", "6", "--seed", "9", "--out-dir", str(second)])
        self.assertEqual(
            (first / "sample.jsonl").read_text(encoding="utf-8"),
            (second / "sample.jsonl").read_text(encoding="utf-8"),
        )

    def test_missing_file_exits_two(self):
        code, _, err = self.run_cli([str(self.root / "nope.jsonl"), "--quiet"])
        self.assertEqual(code, 2)
        self.assertIn("jsample:", err)

    def test_bad_n_is_rejected(self):
        with redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as caught:
                main([str(self.data), "--n", "-1"])
        self.assertEqual(caught.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
