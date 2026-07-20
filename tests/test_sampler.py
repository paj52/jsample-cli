import json
import tempfile
import unittest
from pathlib import Path

from src.jsample import (
    balance,
    format_balance,
    guess_label_key,
    iter_records,
    label_of,
    sample_records,
    split_records,
    write_jsonl,
)


def make_record(idx, label="pos"):
    return {"id": idx, "text": f"row {idx}", "label": label}


class IterRecordsTest(unittest.TestCase):
    def write_lines(self, lines):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name) / "data.jsonl"
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return path

    def test_skips_blank_lines(self):
        path = self.write_lines(['{"id": 1}', "", "   ", '{"id": 2}'])
        rows = [record["id"] for _, record in iter_records(path)]
        self.assertEqual(rows, [1, 2])

    def test_reports_line_number_for_bad_json(self):
        path = self.write_lines(['{"id": 1}', "{oops"])
        with self.assertRaises(ValueError) as caught:
            list(iter_records(path))
        self.assertIn("line 2", str(caught.exception))


class LabelKeyTest(unittest.TestCase):
    def test_detects_first_known_key(self):
        records = [{"text": "a"}, {"text": "b", "target": 1}]
        self.assertEqual(guess_label_key(records), "target")

    def test_explicit_key_wins(self):
        records = [{"label": "pos", "category": "news"}]
        self.assertEqual(guess_label_key(records, "category"), "category")

    def test_missing_key_is_none(self):
        self.assertIsNone(guess_label_key([{"text": "a"}]))


class LabelValueTest(unittest.TestCase):
    def test_list_labels_are_sorted(self):
        self.assertEqual(label_of({"labels": ["b", "a"]}, "labels"), "a|b")

    def test_unlabeled_record(self):
        self.assertEqual(label_of({"text": "a"}, "label"), "<unlabeled>")
        self.assertEqual(label_of({"label": "x"}, None), "<unlabeled>")


class SamplingTest(unittest.TestCase):
    def setUp(self):
        self.records = [make_record(i, "pos" if i % 2 else "neg") for i in range(40)]

    def test_same_seed_gives_same_ids(self):
        first = [row["id"] for row in sample_records(self.records, 5, 7)]
        second = [row["id"] for row in sample_records(self.records, 5, 7)]
        self.assertEqual(first, second)

    def test_n_larger_than_input_keeps_everything(self):
        rows = sample_records(self.records, 100, 7)
        self.assertEqual(len(rows), 40)

    def test_split_keeps_all_records(self):
        train, val = split_records(self.records, 0.25, 3)
        self.assertEqual(len(train) + len(val), 40)
        self.assertEqual(len(val), 10)


class BalanceTest(unittest.TestCase):
    def test_counts_and_share(self):
        rows = [make_record(1, "pos"), make_record(2, "pos"), make_record(3, "neg")]
        counts = balance(rows, "label")
        self.assertEqual(counts["pos"], 2)
        report = format_balance(counts, len(rows))
        self.assertIn("66.7%", report)

    def test_empty_report(self):
        self.assertEqual(format_balance(balance([], "label"), 0), "  (no records)")


class WriteTest(unittest.TestCase):
    def test_round_trip(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name) / "out.jsonl"
        write_jsonl(path, [{"id": 1}, {"id": 2}])
        lines = path.read_text(encoding="utf-8").splitlines()
        self.assertEqual([json.loads(line)["id"] for line in lines], [1, 2])


if __name__ == "__main__":
    unittest.main()
