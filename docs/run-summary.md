# Run summary

One document per finished event-model or stream run with all of its own results; no
comparison with other runs or models (that is the benchmark's job, `benchmark.md`).

```bash
.venv/bin/python -m legend_optical_map_ml.run_summary RUN [--force]
```

Reads the run, never changes its results, and writes `RUN/summary.md`. Login node; seconds.
Run it after training and after every `score` stage of the run, so the score sections are in.

## What it reads

- `metrics.json`: one row per split, fidelity and checkpoint (`train/mixed`, `validation/lf`,
  stream runs also `validation/stream` and `validation/hf`; `best` and `final`).
- `score_*/score.json`: one row per scored set and checkpoint (RESUM_FLEX `score` stage).
- `experiment.json` (settings), `compute.json` (also of each score folder), the `*.png` plots.

GP runs (`mfgp`, `binomial`) have another layout and are refused.

## Sections

Findings (empty), automatic checks, run settings, rate and event metrics, overall
calibration, within design point, calibration per input feature, residual learnability test,
design-point predictive, one section per score row, best vs final checkpoint, compute, plots
(what each file shows), other results. Every result section ends with an empty
**Explanation**: the script only puts in numbers; what they mean for the run, and how the
results fit together, is written by whoever reads them (`CLAUDE.local.md` for the agent).
Metric definitions: RESUM_FLEX `docs/evaluation.md`.

Nothing is dropped: keys the script does not know go to "Other results", with json files it
does not read.

An existing `summary.md` is never overwritten, since it holds the written explanation;
`--force` replaces it (the explanation is lost).

## Automatic checks

Held-out rows only (validation and score sets; training rows are shown, not checked). Each
check lists its threshold; `flag` marks a result worth explaining, not a failed run.

| Check | Expected | Source |
|---|---|---|
| `calibration_z`, `within_point_spread_z` | \|z\| < 3 | evaluation.md |
| `calibration_chi2_per_bin`, feature `chi2_per_bin` | ≤ 2 (≈ 1 for a right model) | own: p ≈ 0.03 for 10 bins |
| feature `max_abs_z` | < 3 | own, as `calibration_z` |
| `design_point_z_mean` | 0 within 3 / √B | own: z has unit variance |
| `design_point_z2_mean` | 1 within 3 √(2/B) | own: Gaussian z |
| `log_loss_skill`, `lift` | > 0, > 1 | evaluation.md |
| `within_point_log_loss_gain`, `within_point_auc` | 95 % CI > 0, > 0.5 | evaluation.md |
| `within_point_gain_coverage` | nominal within 2 binomial SE; 3σ shown, not flagged | evaluation.md: 3σ rests on ~1.3 null draws |
| residual `gain`, `phi_gain`, `rate_gain` | 95 % CI includes 0 (flag: learnable structure left) | evaluation.md |
| predictive coverage (validation and score) | nominal within 2 binomial SE | own |

B = design points. With many checks a few flags are expected by chance (about 1 in 20 at 2 SE).
