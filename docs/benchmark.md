# Benchmark protocol

The quantity of interest is the hit rate per voxel (hits / photons). What is benchmarked is
the **rate model**: the model that outputs this rate, a GP or an equivalent alternative.

## Data

| Pool | Partitions | Used by |
|---|---|---|
| Rate training | `rate_unlabeled/lf` (LF2 train) + `rate_train/hf` (HF train) | every rate model |
| Support training | `evt_train/lf` (LF train), selected on `evt_validation/lf` | networks that only feed a GP |
| Benchmark | `rate_validation/hf`; `rate_test/hf` once at the end | every rate model |

1. **Rate models get the same data.** Every model that outputs the voxel rate trains on
   LF2 + HF train: the binomial GP, the MFGP, and a network with a Bayesian last layer or a
   neural field (`train_sets` in the run config). Networks select
   their checkpoint on LF validation.
2. **Support models are part of a pipeline.** A network that only supplies inputs to a GP
   (NN + GP) trains on LF train and is selected on LF validation. It predicts the LF2 voxels
   from their inputs only, so LF2 needs no extra simulation; its data and compute count as
   the pipeline's cost and are reported with it.
3. **The benchmark sets are never used for training or checkpoint selection.**
   `rate_test/hf` stays blinded until a config sets `unblind_test: true`.

## Scoring

Each rate model predicts a rate and its uncertainty for every benchmark voxel. These are
compared with the observed HF counts using the same metrics: count NLL, MAE, RMSE, CRPS,
Pearson r, bias and coverage, together with the compute of the whole pipeline (core-hours,
from each run's `compute.json`).

## Event models: donor photons

A network predicts a voxel's rate by averaging its per-photon p over a photon sample. Its own
photons would tie the prediction to the sample whose hits are scored (a favourable emission
sample raises both), which a GP, seeing only the position, cannot use. So event models are
scored with the RESUM_FLEX `score` stage and `donors: scored` (`configs/<dataset>/score.<model>.yaml`,
written to `<run>/score_<partition>_<fidelity>/`): each scored voxel is predicted from the photons
of another voxel of the same set (seeded draw, never the voxel itself; same photon count, never
trained on, the same donors for every model with the same seed), moved into the scored voxel
by the provider (`transfer_events`: absolute positions shifted by the centre difference,
cylindrical features re-encoded at the new azimuth, offsets as they are). RESUM_FLEX's default is no borrowing (own photons); donors need the
provider's rule. Earlier scores with donors from `cnp_train/lf` (now `evt_train/lf`) (1500 photons; training data
of LF-train models, `inference/best/*_events-cnp_train_lf_*`) are not comparable.

Limits: the prediction averages over n donor photons, a Monte Carlo error sqrt(Var(p)/n)
that is independent of the counts and not in the predictive uncertainty; it grows with a
model's within-voxel variation and shrinks with the donor photon count. It assumes all voxels of the set hold the same photon count and are
fully filled: with fewer donor photons, or a donor cut by a Ge detector where the target is
not (or the reverse), the donor sample no longer matches the target voxel.

## Running the benchmark

```bash
python -m legend_optical_map_ml.benchmark configs/voxel_sets_x-800-600_y+50+250_z+400+600_5mm/benchmark.yaml
```

The tool only reads finished runs, so it is cheap (fine on a login node). Each entry of
`models` names a `label`, a `kind` and the `run` directory holding its benchmark prediction:

| kind | prediction read from the run |
|---|---|
| `binomial_gp`, `mfgp` | `evaluation_<e>.npz` of the benchmark set (MFGP: target level) |
| `event_model` | `score.json` and `<partition>_<fidelity>_<checkpoint>_predictive.npz` of the `score` stage (`score`: its directory, default `<run>/score_<partition>_<fidelity>`; `checkpoint`; `event_inputs`: `donors` (default, the protocol) or `own`); score first: `core.surrogates score configs/<dataset>/score.<model>.yaml` |

`compute` lists every run of the model's pipeline (`path:`): a run directory (`compute.json`)
or a json file with a `compute` entry. Without it, the run's own records are used (event
models: run plus score stage). All models must score the same voxels in the same order: same
hits and photons, and the same voxel centres (within 1 µm) for every model that records them:
event models in the score stage's `_prediction.npz` (`coordinates`), GPs as their evaluation
`theta` mapped back with the run's `normalization.json` when the run's data view
(`model.json` `data_directory`) has cartesian theta. Models without centres are checked by
counts only and named in the report. Event models are scored with the exact mean of their rate
draws (`probability_mean`), not the mean of the sampled count fractions. `reference` names the
model for the paired NLL difference. Test partitions need `unblind_test: true`.

`output_directory` receives `report.md` (table, definitions, runs), `benchmark.csv`,
`benchmark.json` (with the resolved `config` and the `code` that wrote it, `outputs.md`) and
`benchmark.png`; the report is rewritten on every call.
