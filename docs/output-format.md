# Output files

`jsample` writes plain JSONL: one object per line, in the same shape it read.

## sample.jsonl

Produced when `--split` is not set. Holds the sampled rows in seed order.

## train.jsonl and val.jsonl

Produced with `--split`. The sampled rows are shuffled once with `--seed`,
then the first `round(n * val_ratio)` rows go to `val.jsonl` and the rest to
`train.jsonl`. If only one row survives sampling, it stays in train and val
comes out empty.

## Rules worth knowing

- Blank input lines are skipped and never counted.
- A malformed line stops the run with exit code 2 and names the line number.
- Field order inside each object follows the input file.
- Unicode is written as-is, so labels stay readable.

## Balance report

The report printed on stdout uses the detected label key:

```
sample: 500 records
  pos       268   53.6%
  neg       232   46.4%
```

Rows without the label field are grouped under `<unlabeled>`.
