# Run summary

One document per finished event-model or stream run with all of its own results; no
comparison with other runs or models (that is the benchmark's job, `benchmark.md`).

```bash
.venv/bin/python -m legend_optical_map_ml.run_summary RUN
```

Reads the run, never changes its results, and writes `RUN/summary.md`. Login node; seconds.
Run it after training and again after every `score` stage of the run, so the score sections
are in: the summary holds no hand-written text and is replaced on every call.

Two files per run:

- `summary.md`: generated. The template explains every metric and test; the script fills in
  the numbers.
- `interpretation.md`: written by whoever reads the results (for the agent: `CLAUDE.local.md`),
  from `summary.md`; what the results mean for this run, why checks flag, how they fit
  together. The script never writes or reads it.

## What it reads

- `metrics.json`: one row per split, fidelity and checkpoint (`train/mixed`, `validation/lf`,
  stream runs also `validation/stream` and `validation/hf`; `best` and `final`).
- `score_*/score.json`: one row per scored set and checkpoint (RESUM_FLEX `score` stage).
- `experiment.json` (settings), `compute.json` (also of each score folder), the `*.png` plots.

GP runs (`mfgp`, `binomial`) have another layout and are refused.

## Template

`legend_optical_map_ml/templates/run_summary.md`: per section a fixed text explaining what its
metrics or test measure and their thresholds (after RESUM_FLEX `docs/evaluation.md`), then one
`{{placeholder}}` the script replaces with a table. Only the best (selected) checkpoint is
shown; the final checkpoint appears in "Best vs final" alone. Sections: automatic checks (one
subsection per kind of check, each with a short text on what it shows), run settings,
rate and event metrics, overall calibration, within design point, calibration per input
feature, residual learnability test, design-point predictive, scored sets (one subsection per
score row), best vs final checkpoint, compute, plots (what each file shows), other results.
Edit the wording there without touching code; a placeholder without a value, or a value
without a placeholder, is an error.

Nothing is dropped: keys the script does not know go to "Other results", with json files it
does not read.

## Automatic checks

Held-out rows of the best checkpoint only (validation and score sets; training rows are
shown, not checked). Each check lists its threshold; `flag` marks a result worth explaining,
not a failed run. Each kind of check (`CHECK_GROUPS` in the code) has its own subsection and
placeholder `{{check_<group>}}`.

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
