# Exp4.5: Strict / Hamming × IDF

Run from any directory; only Python's standard library is required:

```bash
python3 /mnt/disk1/shan/RepeatMem/src/experiments/exp4.5_hamming/main.py
```

Use `--artifacts-root`, `--output-root`, `--benchmarks beam`, or
`--baselines a_mem` to select paths or a subset. The default runs all nine
benchmark–baseline combinations.

The script reads the saved `comparison-truth-distance-idf/<baseline>/retrieval.json`
scores and `retrieval-evaluation/<baseline>/retrieval.json` oracle session IDs.
Dataset hashes and query IDs must agree. When saved `comparison-truth-distance`
results exist, the script also checks that their programs and no-IDF rankings
are exactly reproduced. No model, embedding, key generation, or query compilation
is called.

All four conditions use the same frozen program, candidate scores, and output
budget. The saved Hamming distance is the minimum distance to a satisfying
assignment, including negation. Specificity is the sum over matched positive
keys of `log((N + 1)/(df + 1)) + 1`.

| Condition | Candidates | Ranking, in order |
|---|---|---|
| Strict w/o IDF | Distance = 0 | Opaque document ID |
| Strict w/ IDF | Distance = 0 | Descending IDF sum, opaque document ID |
| Hamming w/o IDF | Saved soft-union candidates | Distance, opaque document ID |
| Hamming w/ IDF | Saved soft-union candidates | Distance, descending IDF sum, opaque document ID |

The experiment evaluates RepeatMem execution candidates directly, as in the
existing execution ablation; it does not fuse them with native rankings.
Native retrieval determines `B_q = min(10, unique native document count)` only.
To preserve the previous table's metric convention, IDCG uses
`min(B_q, gold document count)`. Questions without oracle sessions are excluded
from metric averages. Each benchmark–baseline combination receives equal weight
in the final mean, regardless of its query count.

The previous `strict_boolean` condition ranked by key coverage, then IDF,
then native rank. These Strict rows are recomputed with the ranking rules above
to isolate IDF. The Hamming rows reproduce the previous execution table.

Outputs default to `artifacts/exp4.5_hamming`:

- `overall.csv`: four rows averaged over the selected combinations.
- `summary.csv`: four conditions for each benchmark–baseline combination.
- `results.json`: sources, settings, summaries, and per-query results.
- `table.tex`: replacement LaTeX table with measured values.
