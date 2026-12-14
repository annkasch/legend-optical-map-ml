"""Benchmark report from synthetic finished runs of every supported kind."""

import json

import numpy as np
import pytest
import yaml
from pydantic import ValidationError
from scipy.stats import binom

from legend_optical_map_ml.benchmark import (
    BenchmarkConfig,
    load_benchmark_config,
    run_benchmark,
)

B, N = 40, 5000
rng = np.random.default_rng(0)
TRUE_P = rng.uniform(0.8e-3, 1.6e-3, B)
HITS = rng.binomial(N, TRUE_P)
CENTRES = rng.uniform(-0.1, 0.1, (B, 3)) + [0.4, 0.0, 0.0]  # voxel centres (m)
SCALE, OFFSET = [0.05, 0.06, 0.07], [0.4, 0.01, -0.02]
THETA = (CENTRES - OFFSET) / SCALE  # normalized GP inputs


def _arrays(mean, *, hits=True):
    sigma = np.sqrt(mean * (1 - mean) / N) * 1.2
    out = dict(
        observed=HITS / N,
        target_events=np.full(B, N),
        mean=mean,
        sigma=sigma,
        **{f"lower_{k}": mean - k * sigma for k in (1, 2, 3)},
        **{f"upper_{k}": mean + k * sigma for k in (1, 2, 3)},
    )
    if hits:
        out["hits"] = HITS
    return out


def _compute(folder, cpu_seconds, core_hours):
    record = dict(total=dict(wall_seconds=60.0, cpu_seconds=cpu_seconds, core_hours=core_hours))
    (folder / "compute.json").write_text(json.dumps(record))


def _runs(root):
    """One finished run per kind; returns {kind: run directory}."""
    runs = {k: root / k for k in ("binomial_gp", "mfgp", "event_model")}
    for run in runs.values():
        run.mkdir(parents=True)
    view = root / "view"  # the data view the binomial GP read: cartesian theta
    view.mkdir()
    (view / "view.json").write_text(json.dumps({"config": {"theta": {"coordinates": "cartesian"}}}))
    (runs["binomial_gp"] / "model.json").write_text(
        json.dumps({"config": {"data_directory": str(view)}})
    )
    (runs["binomial_gp"] / "normalization.json").write_text(
        json.dumps({"theta": {"method": "standard", "offset": OFFSET, "scale": SCALE}})
    )
    # Binomial GP: two evaluation sets, the benchmark set is the second one.
    np.savez(runs["binomial_gp"] / "evaluation_1.npz", theta=THETA, **_arrays(TRUE_P))
    (runs["binomial_gp"] / "metrics.json").write_text(
        json.dumps(
            [
                dict(evaluation=0, partition="rate_train", fidelity="hf"),
                dict(
                    evaluation=1,
                    partition="rate_validation",
                    fidelity="hf",
                    crps=3e-4,
                    predictive_nll=2.4,
                ),
            ]
        )
    )
    _compute(runs["binomial_gp"], 7200.0, 10.0)
    # MFGP: fractions only, target level 1; its density NLL must not be reported.
    np.savez(runs["mfgp"] / "evaluation_0.npz", **_arrays(TRUE_P * 1.1, hits=False))
    (runs["mfgp"] / "metrics.json").write_text(
        json.dumps(
            [
                dict(
                    evaluation=0,
                    partition="rate_validation",
                    fidelity="hf",
                    level=1,
                    crps=4e-4,
                    predictive_nll=-9.0,
                ),
            ]
        )  # fmt: skip
    )
    folder = runs["event_model"] / "score_rate_validation_hf"  # RESUM_FLEX score stage
    folder.mkdir(parents=True)
    exact = 0.5 * (TRUE_P + TRUE_P.mean())  # mean of the rate draws; "mean" is sampled
    np.savez(
        folder / "rate_validation_hf_best_predictive.npz",
        probability_mean=exact,
        **_arrays(exact * 1.01),
    )
    np.savez(folder / "rate_validation_hf_best_prediction.npz", coordinates=CENTRES)
    row = dict(
        checkpoint="best",
        partition="rate_validation",
        fidelity="hf",
        event_inputs=dict(donor_partition="rate_validation", donor_fidelity="hf", seed=0),
        crps=3.5e-4,
        predictive_nll=2.45,
    )
    (folder / "score.json").write_text(json.dumps(dict(rows=[row])))
    _compute(folder, 360.0, 0.5)
    _compute(runs["event_model"], 3600.0, 2.0)
    return runs


def _config(tmp_path, runs, **changes):
    raw = dict(
        title="Synthetic",
        output_directory=str(tmp_path / "report"),
        models=[
            {"label": "GP", "kind": "binomial_gp", "run": str(runs["binomial_gp"])},
            {"label": "MFGP", "kind": "mfgp", "run": str(runs["mfgp"])},
            {"label": "MLP + BLL", "kind": "event_model", "run": str(runs["event_model"])},
        ],
        **changes,
    )
    path = tmp_path / "benchmark.yaml"
    path.write_text(yaml.safe_dump(raw, sort_keys=False))
    return load_benchmark_config(path)


def test_report_scores_every_kind_the_same_way(tmp_path):
    runs = _runs(tmp_path / "runs")
    report = run_benchmark(_config(tmp_path, runs))
    summary = json.loads((report.parent / "benchmark.json").read_text())
    rows = {r["label"]: r for r in summary["models"]}
    assert summary["code"]["command"] and "commit" in summary["code"]
    gp = rows["GP"]["scores"]
    expected = -binom.logpmf(HITS, N, TRUE_P).mean()
    assert gp["count_nll"] == pytest.approx(expected)
    assert gp["delta_nll"] == 0 and gp["predictive_nll"] == 2.4 and gp["crps"] == 3e-4
    mfgp = rows["MFGP"]["scores"]
    assert mfgp["predictive_nll"] is None  # density NLL dropped
    assert mfgp["bias"] == pytest.approx(1.1 * TRUE_P.mean() / (HITS / N).mean() - 1)
    assert mfgp["delta_nll"] > 0
    # Compute: compute.json of the run plus that of the score stage for the event model.
    assert rows["GP"]["compute"]["cpu_hours"] == pytest.approx(2.0)
    assert rows["MLP + BLL"]["compute"]["core_hours"] == pytest.approx(2.5)
    assert rows["MFGP"]["compute"] is None
    text = report.read_text()
    assert "| GP | " in text and "| MFGP | " in text and "benchmark.png" in text
    for name in ("benchmark.csv", "benchmark.png"):
        assert (report.parent / name).is_file()
    assert len((report.parent / "benchmark.csv").read_text().splitlines()) == 4


def test_reference_and_mismatched_voxels(tmp_path):
    runs = _runs(tmp_path / "runs")
    report = run_benchmark(_config(tmp_path, runs, reference="MFGP"))
    rows = {
        r["label"]: r for r in json.loads((report.parent / "benchmark.json").read_text())["models"]
    }
    assert rows["MFGP"]["scores"]["delta_nll"] == 0
    arrays = _arrays(TRUE_P)
    arrays["hits"] = np.roll(HITS, 1)
    np.savez(runs["binomial_gp"] / "evaluation_1.npz", **arrays)
    with pytest.raises(ValueError, match="same voxels"):
        run_benchmark(_config(tmp_path, runs))


def test_missing_scoring_file_and_blinded_test(tmp_path):
    runs = _runs(tmp_path / "runs")
    report = runs["event_model"] / "score_rate_validation_hf" / "score.json"
    saved = json.loads(report.read_text())
    report.unlink()
    with pytest.raises(FileNotFoundError, match="core.surrogates score"):
        run_benchmark(_config(tmp_path, runs))
    saved["rows"][0]["event_inputs"] = "own"  # the protocol scores event models on donors
    report.write_text(json.dumps(saved))
    with pytest.raises(ValueError, match="own photons"):
        run_benchmark(_config(tmp_path, runs))
    raw = dict(title="t", output_directory="o", models=[{"label": "a", "kind": "mfgp", "run": "r"}])
    with pytest.raises(ValidationError, match="unblind_test"):
        BenchmarkConfig(**raw, partition="rate_test")
    BenchmarkConfig(**raw, partition="rate_test", unblind_test=True)
    with pytest.raises(ValidationError, match="kind"):  # countfield runs are no longer read
        BenchmarkConfig(**{**raw, "models": [{**raw["models"][0], "kind": "countfield"}]})
    with pytest.raises(ValidationError, match="unique"):
        BenchmarkConfig(**{**raw, "models": raw["models"] * 2})
    with pytest.raises(ValidationError, match="slurm_job"):  # runs record compute.json
        BenchmarkConfig(**{**raw, "models": [{**raw["models"][0], "compute": [{"slurm_job": 1}]}]})


def test_voxel_positions_and_exact_event_mean(tmp_path):
    """Same counts at other voxel positions fail; models without centres are named."""
    runs = _runs(tmp_path / "runs")
    report = run_benchmark(_config(tmp_path, runs))
    summary = json.loads((report.parent / "benchmark.json").read_text())
    assert summary["positions_unchecked"] == ["MFGP"]  # no normalization or view recorded
    assert "counts checked only): MFGP." in report.read_text()
    event = {r["label"]: r for r in summary["models"]}["MLP + BLL"]["scores"]
    exact = 0.5 * (TRUE_P + TRUE_P.mean())
    assert event["count_nll"] == pytest.approx(-binom.logpmf(HITS, N, exact).mean())
    swapped = THETA.copy()
    swapped[[3, 7]] = swapped[[7, 3]]  # two voxels exchanged, counts untouched
    np.savez(runs["binomial_gp"] / "evaluation_1.npz", theta=swapped, **_arrays(TRUE_P))
    with pytest.raises(ValueError, match="other voxel positions.*2 differ"):
        run_benchmark(_config(tmp_path, runs))
    view = tmp_path / "runs" / "view" / "view.json"  # cylindrical theta: not compared
    view.write_text(json.dumps({"config": {"theta": {"coordinates": "cylindrical"}}}))
    report = run_benchmark(_config(tmp_path, runs))
    assert json.loads((report.parent / "benchmark.json").read_text())["positions_unchecked"] == [
        "GP",
        "MFGP",
    ]
