"""Run summary: every result of a synthetic run reaches summary.md, checks flag the right ones."""

import json
from pathlib import Path

import pytest

from legend_optical_map_ml import run_summary
from legend_optical_map_ml.run_summary import (
    chi2_flag,
    fill,
    load_rows,
    render,
    row_checks,
    run_directory,
    write_summary,
)

BOX = "voxel_sets_x+300+500_y-100+100_z-100+100_5mm"
CONFIGS = Path(__file__).resolve().parents[1] / "configs" / BOX


def _validation(checkpoint, **changes):
    row = dict(
        checkpoint=checkpoint,
        step=900 if checkpoint == "best" else 1000,
        split="validation",
        fidelity="lf",
        design_points=400,
        events=400_000,
        positives=1800,
        bernoulli_log_loss=0.028,
        bernoulli_log_loss_ci95=[0.027, 0.029],
        log_loss_skill=0.02,
        lift=1.5,
        design_point_count_nll=2.4,
        calibration_z=0.5,
        calibration_chi2_per_bin=1.1,
        design_point_z_mean=0.01,
        design_point_z2_mean=1.02,
        within_point_log_loss_gain=0.12,
        within_point_log_loss_gain_ci95=[0.10, 0.14],
        within_point_auc=0.63,
        within_point_auc_ci95=[0.62, 0.64],
        within_point_spread_z=-5.0,  # spread too wide: flagged
        within_point_gain_coverage={"1sigma": 0.68, "2sigma": 0.95, "3sigma": 0.97},
        feature_calibration={
            "theta_0": {"chi2_per_bin": 1.0, "max_abs_z": 1.5},
            "phi_0": {"chi2_per_bin": 3.5, "max_abs_z": 4.2},  # both flagged
        },
        residual_test=dict(
            gain=0.004,
            gain_ci68=[0.003, 0.005],
            gain_ci95=[0.002, 0.006],  # excludes 0: flagged
            phi_gain=0.0005,
            phi_gain_ci68=[0.0001, 0.0009],
            phi_gain_ci95=[-0.0004, 0.0014],  # includes 0: ok
            rate_gain=0.0035,
            rate_gain_ci68=[0.002, 0.005],
            rate_gain_ci95=[0.001, 0.006],
            events=400_000,
            positives=1800,
            units="design_points",
            folds=5,
            trees=[10, 12, 9, 11, 10],
            skipped=None,
        ),
        design_point_predictive=dict(
            design_points=400,
            mean_observed=0.0045,
            mean_predicted=0.0046,
            calibration_slope=0.8,
            crps=0.001,
            predictive_nll=2.4,
            weighting="equal per validation design point",
            interval_metrics={
                "1": dict(nominal_probability=0.6827, inside=360, total=400, coverage=0.9),
                "2": dict(nominal_probability=0.9545, inside=382, total=400, coverage=0.955),
            },
        ),
        brand_new_metric=1.5,  # unknown to the script: must land under "Other results"
    )
    row.update(changes)
    return row


def _run(tmp_path, *, stream=False):
    run = tmp_path / "event_learning" / "model" / "v1" / "seed0"
    run.mkdir(parents=True)
    if stream:
        rows = [
            dict(
                checkpoint="best",
                step=500,
                split="validation",
                fidelity="stream",
                events=80_000,
                positives=370,
                bernoulli_log_loss=0.029,
                calibration_z=-0.4,
                feature_calibration={"phi_0": {"chi2_per_bin": 1.0, "max_abs_z": 1.2}},
                residual_test=dict(gain=0.002, gain_ci95=[-0.001, 0.005], phi_gain=None,
                                   phi_gain_ci95=None, units="events", skipped=None),
            )
        ]  # fmt: skip
    else:
        train = dict(checkpoint="best", step=900, split="train", fidelity="mixed",
                     design_points=2000, calibration_z=9.0)  # train rows are not checked
        rows = [train, _validation("best"), _validation("final", calibration_z=-3.5)]  # fmt: skip
    (run / "metrics.json").write_text(json.dumps(rows))
    config = {"model": {"kind": "field" if stream else "mlp"}, "training": {"seed": 0}}
    (run / "experiment.json").write_text(json.dumps({"resolved_config": config}))
    total = dict(wall_seconds=3600.0, cpu_seconds=7200.0, core_hours=16.0)
    (run / "compute.json").write_text(json.dumps({"total": total}))
    (run / "lf_validation_feature_calibration.png").write_bytes(b"")
    (run / "sampling_audit.json").write_text("{}")
    score = run / "score_rate_validation_hf"
    score.mkdir()
    row = dict(
        checkpoint="best",
        partition="rate_validation",
        fidelity="hf",
        design_points=100,
        predictive_nll=3.0,
        event_inputs=dict(donor_partition="rate_validation", donor_fidelity="hf", seed=0,
                          own_excluded=True),
        interval_metrics={"1": dict(nominal_probability=0.6827, inside=70, total=100,
                                    coverage=0.70)},
    )  # fmt: skip
    (score / "score.json").write_text(json.dumps({"rows": [row]}))
    return run


def _check(checks, name, evaluation="validation/lf best"):
    return next(c for c in checks if c.name == name and c.evaluation == evaluation)


def test_checks_flag_what_the_documented_thresholds_reject(tmp_path):
    checks = row_checks(_validation("best"))
    assert _check(checks, "calibration_z").ok
    assert _check(checks, "within_point_spread_z").ok is False
    assert _check(checks, "gain 95 % CI").ok is False
    assert _check(checks, "phi_gain 95 % CI").ok
    assert _check(checks, "phi_0 chi2_per_bin").ok is False
    assert _check(checks, "phi_0 max_abs_z").ok is False
    assert _check(checks, "theta_0 max_abs_z").ok
    assert _check(checks, "predictive coverage 1σ").ok is False  # 0.90 vs 0.683 ± 0.047
    assert _check(checks, "predictive coverage 2σ").ok
    assert _check(checks, "within_point_gain_coverage 3σ").ok is None  # too rough to flag
    groups = {c.name: c.group for c in checks}
    assert groups["calibration_z"] == "level" and groups["phi_0 max_abs_z"] == "feature"
    assert groups["gain 95 % CI"] == "residual" and groups["predictive coverage 1σ"] == "coverage"


def test_chi2_threshold_follows_the_number_of_bins(tmp_path):
    assert chi2_flag(10) == pytest.approx(1.99, abs=0.01)  # sum of 10 z² > 19.9: 3 %
    assert chi2_flag(20) < chi2_flag(10)  # more bins average more noise away
    row = _validation("best", feature_calibration={"phi_0": {"chi2_per_bin": 1.8}})
    assert _check(row_checks(row, feature_bins=10), "phi_0 chi2_per_bin").ok
    assert _check(row_checks(row, feature_bins=20), "phi_0 chi2_per_bin").ok is False
    run = _run(tmp_path)  # the run's own feature_calibration.bins sets the threshold
    experiment = json.loads((run / "experiment.json").read_text())
    experiment["resolved_config"]["feature_calibration"] = {"bins": 20}
    (run / "experiment.json").write_text(json.dumps(experiment))
    text = render(run)
    assert f"flag > {chi2_flag(20):.2f} (20 bins)" in text
    assert f"flag > {chi2_flag(10):.2f} (10 bins)" in text  # overall check: 10 bins


def test_summary_fills_the_template_with_every_result(tmp_path):
    text = render(_run(tmp_path))
    for section in (
        "## Automatic checks", "## Run", "## Rate and event metrics", "## Overall calibration",
        "## Within design point", "## Calibration per input feature",
        "## Residual learnability test", "## Design-point predictive", "## Scored sets",
        "### rate_validation/hf, checkpoint best", "## Best vs final checkpoint", "## Compute",
        "## Plots", "## Other results",
    ):  # fmt: skip
        assert section in text, section
    assert "{{" not in text and "Explanation" not in text and "## Findings" not in text
    assert "Whether anything learnable is left" in text  # the template's fixed text
    assert "| Column (χ² per bin / max \\|z\\|) |" in text  # header pipes escaped
    other = text.split("## Other results")[1]
    assert "`brand_new_metric`" in other and "`sampling_audit.json`" in other
    assert "\\|z\\| < 3" in text  # table cells escape the pipe
    # Best checkpoint only; the final one appears in "Best vs final" alone.
    before_best_vs_final = text.split("## Best vs final checkpoint")[0]
    assert "final" not in before_best_vs_final.split("## Automatic checks")[1]
    assert "| validation/lf | `calibration_z` | 0.5 | -3.5 | -4 |" in text
    for title in (
        "### Overall level", "### Calibration in bins of p", "### Voxel counts", "### Skill",
        "### Photon dependence within a voxel", "### Size of the photon dependence",
        "### Within-voxel gain per voxel", "### Calibration per input feature",
        "### Residual learnability", "### Predictive coverage",
    ):  # fmt: skip
        assert title in text, title
    spread = text.split("### Size of the photon dependence")[1].split("###")[0]
    assert "1 of 1 flagged." in spread and "| within_point_spread_z | -5 |" in spread
    assert "train/mixed best | calibration_z" not in text  # training rows are shown, not checked
    assert "donors from rate_validation/hf" in text
    assert "lf_validation_feature_calibration.png`: hits vs Σp" in text
    assert "| `compute.json` | 1 | 2 | 16 |" in text
    flagged = text.split("## Automatic checks (")[1].split(" of ")[0]
    assert int(flagged) == text.count("| **flag** |")


def test_stream_run_without_design_point_split(tmp_path):
    text = render(_run(tmp_path, stream=True))
    assert "validation/stream best" in text and "| field |" in text
    assert "phi_gain 95 % CI" not in text.split("## Run")[0]  # no split, no check
    assert "| validation/stream best | gain 95 % CI | [-0.001, 0.005] |" in text


def test_summary_is_replaced_on_every_call(tmp_path):
    run = _run(tmp_path)
    path = write_summary(run)
    path.write_text("stale")
    assert write_summary(run) == path
    assert path.read_text().startswith("# Run summary: model/v1/seed0")


def test_template_and_values_must_match():
    assert fill("a {{x}} b", {"x": "1"}) == "a 1 b"
    with pytest.raises(ValueError, match="without a value"):
        fill("{{x}} {{y}}", {"x": "1"})
    with pytest.raises(ValueError, match="without a placeholder"):
        fill("{{x}}", {"x": "1", "y": "2"})


def test_gp_runs_are_refused(tmp_path):
    (tmp_path / "metrics.json").write_text(json.dumps([dict(evaluation=0, partition="x")]))
    with pytest.raises(ValueError, match="GP runs are not covered"):
        load_rows(tmp_path)


def test_config_and_stage_give_the_run_folder():
    train = CONFIGS / "mlp_bll.theta_absolute.lr3e-3.yaml"
    score = CONFIGS / "score.mlp_bll.theta_absolute.lr3e-3.yaml"
    run = run_directory(train, "train")
    assert run.parts[-3:] == ("mlp_bll_theta_absolute_lr3e-3", "v2", "seed0")
    assert run_directory(train, "train", 1) == run.parent / "seed1"
    assert run_directory(score, "score") == run
    assert run_directory(score, "score", 2) == run.parent / "seed2"
    with pytest.raises(ValueError, match="train or score only"):
        run_directory(train, "mfgp")


def test_job_mode_writes_the_summary_and_skips_gp_runs(tmp_path, monkeypatch, capsys):
    run = _run(tmp_path)
    monkeypatch.setattr(run_summary, "run_directory", lambda config, stage, seed: run)
    run_summary.main(["--config", "c.yaml", "--stage", "score"])
    assert (run / "summary.md").exists()
    gp = tmp_path / "gp"
    gp.mkdir()
    (gp / "metrics.json").write_text(json.dumps([dict(evaluation=0, partition="x")]))
    monkeypatch.setattr(run_summary, "run_directory", lambda config, stage, seed: gp)
    run_summary.main(["--config", "c.yaml", "--stage", "score"])  # no error, no file
    assert "no run summary" in capsys.readouterr().out and not (gp / "summary.md").exists()
    with pytest.raises(SystemExit):
        run_summary.main(["--config", "c.yaml"])  # --stage missing
