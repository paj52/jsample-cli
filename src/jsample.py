"""Sample and split JSONL datasets with a reproducible seed."""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

LABEL_KEYS = ("label", "labels", "target", "category")
UNLABELED = "<unlabeled>"


def iter_records(path):
    """Yield (line number, record) pairs, skipping blank lines."""
    with Path(path).open("r", encoding="utf-8") as handle:
        for lineno, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                yield lineno, json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"line {lineno}: invalid JSON ({exc.msg})") from exc


def guess_label_key(records, explicit=None):
    """Pick the label field used for the balance report."""
    if explicit:
        return explicit
    for record in records:
        if not isinstance(record, dict):
            continue
        for key in LABEL_KEYS:
            if key in record:
                return key
    return None


def label_of(record, key):
    """Normalise one record's label into a printable string."""
    if key is None or not isinstance(record, dict):
        return UNLABELED
    value = record.get(key, UNLABELED)
    if isinstance(value, list):
        return "|".join(sorted(str(item) for item in value))
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def sample_records(records, n, seed):
    """Return up to n records in a seed-stable order."""
    rng = random.Random(seed)
    pool = list(records)
    if n is None or n >= len(pool):
        rng.shuffle(pool)
        return pool
    return rng.sample(pool, n)


def split_records(records, val_ratio, seed):
    """Split records into (train, val) with a seed-stable shuffle."""
    shuffled = list(records)
    random.Random(seed).shuffle(shuffled)
    if len(shuffled) < 2 or val_ratio <= 0:
        return shuffled, []
    val_count = int(round(len(shuffled) * val_ratio))
    val_count = max(1, min(val_count, len(shuffled) - 1))
    return shuffled[val_count:], shuffled[:val_count]


def balance(records, key):
    """Count records per label."""
    return Counter(label_of(record, key) for record in records)


def format_balance(counts, total):
    """Render a small aligned table for the label counts."""
    if not counts:
        return "  (no records)"
    width = max(len(label) for label in counts)
    lines = []
    for label, count in counts.most_common():
        share = count / total if total else 0.0
        lines.append(f"  {label:<{width}}  {count:>6}  {share:6.1%}")
    return "\n".join(lines)


def write_jsonl(path, records):
    """Write records back out as JSON lines."""
    with Path(path).open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def build_parser():
    parser = argparse.ArgumentParser(
        prog="jsample",
        description="Sample a JSONL dataset with a fixed seed and report label balance.",
    )
    parser.add_argument("input", help="source .jsonl file")
    parser.add_argument("--n", type=int, default=None, help="how many records to keep")
    parser.add_argument("--seed", type=int, default=42, help="random seed (default: 42)")
    parser.add_argument("--label-key", default=None, help="field used for the balance report")
    parser.add_argument("--split", action="store_true", help="also write train and val files")
    parser.add_argument("--val-ratio", type=float, default=0.2, help="validation share (default: 0.2)")
    parser.add_argument("--out-dir", default="out", help="directory for generated files")
    parser.add_argument("--quiet", action="store_true", help="suppress the balance report")
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.n is not None and args.n < 0:
        parser.error("--n must be zero or greater")
    if not 0.0 <= args.val_ratio < 1.0:
        parser.error("--val-ratio must be at least 0 and below 1")

    try:
        records = [record for _, record in iter_records(args.input)]
    except (OSError, ValueError) as exc:
        print(f"jsample: {exc}", file=sys.stderr)
        return 2

    key = guess_label_key(records, args.label_key)
    chosen = sample_records(records, args.n, args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.split:
        train, val = split_records(chosen, args.val_ratio, args.seed)
        write_jsonl(out_dir / "train.jsonl", train)
        write_jsonl(out_dir / "val.jsonl", val)
        groups = [("train", train), ("val", val)]
    else:
        write_jsonl(out_dir / "sample.jsonl", chosen)
        groups = [("sample", chosen)]

    if not args.quiet:
        print(f"read {len(records)} records from {args.input}")
        print(f"label key: {key or 'none found'}")
        for name, rows in groups:
            print(f"{name}: {len(rows)} records")
            print(format_balance(balance(rows, key), len(rows)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
