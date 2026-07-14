# jsample-cli

A small command line tool for taking a reproducible sample out of a JSONL
dataset. Give it a seed and it always picks the same rows, which makes it
safe to compare two experiments later. It also prints a quick label balance
so you can spot a lopsided sample before training anything.

## Quick start

```
python -m src.jsample data.jsonl --n 500 --seed 42 --out-dir out
```

```
read 4210 records from data.jsonl
label key: label
sample: 500 records
  pos       268   53.6%
  neg       232   46.4%
```

## How it works

1. `iter_records` reads the file line by line and skips blank lines.
2. `guess_label_key` looks for the first known label field unless you pass one.
3. `sample_records` shuffles with `random.Random(seed)` and keeps the first n.
4. `write_jsonl` writes the chosen rows into the output directory.

## Options

| flag | default | what it does |
| --- | --- | --- |
| `--n` | all rows | how many records to keep |
| `--seed` | 42 | seed for the shuffle and the split |
| `--label-key` | auto | field used for the balance report |
| `--split` | off | also write train and val files |
| `--val-ratio` | 0.2 | share of rows sent to val |
| `--out-dir` | out | where generated files go |
| `--quiet` | off | skip the printed report |

## Output files

- `sample.jsonl` when you only sample
- `train.jsonl` and `val.jsonl` when `--split` is on
- val is never empty when there are at least two rows

## Project layout

```
src/jsample.py        cli, sampling and report helpers
tests/test_sampler.py unit tests for the helpers
tests/test_cli.py     end to end cli checks
docs/output-format.md notes on the generated files
```

## Development and tests

```
git clone https://github.com/paj52/jsample-cli
cd jsample-cli
python -m unittest discover -s tests -v
```

## Limitations

The whole file is held in memory, so very large datasets will not fit.
Labels are printed as strings; multi label lists are joined with `|`.
