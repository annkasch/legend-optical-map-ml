"""Run summary: every result of one finished event-model or stream run in one document.

    python -m legend_optical_map_ml.run_summary RUN [--force]

Reads the run's ``metrics.json`` (one row per split, fidelity and checkpoint), every
``score_*/score.json`` of the RESUM_FLEX ``score`` stage, ``experiment.json``,
``compute.json`` and the plot files, and writes ``RUN/summary.md``: automatic checks with
the threshold each uses, then one section per result group with its numbers and an empty
**Explanation** for whoever reads the results (the agent's rule, ``CLAUDE.local.md``), and a
findings section. The script explains nothing itself. Keys it does not know are listed under
"Other results", so nothing is dropped. It never overwrites a summary (the explanation written
into it would be lost) unless ``--force`` is given. GP runs (``mfgp``, ``binomial``) are not
covered: their results have another layout. Thresholds: ``docs/run-summary.md``.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

from legend_optical_map_ml.provenance import code_block

EXPLANATION = "**Explanation:** _to be written_"

# Result groups of a metrics row (RESUM_FLEX docs/evaluation.md); `_ci68` / `_ci95` partners
# of these keys are shown with them.
META = ("checkpoint", "step", "split", "fidelity")
RATE = (
    "design_points", "events", "positives", "prevalence", "mean_observed", "mean_predicted",
    "mean_bias", "ratio_of_means", "bernoulli_log_loss", "reference_log_loss", "log_loss_skill",
    "brier_score", "average_precision", "lift", "design_point_count_nll",
    "design_point_rate_mae", "design_point_rate_rmse", "design_point_rate_mse_denoised",
    "pearson_r", "spearman_r", "spearman_noise_ceiling",
)  # fmt: skip
CALIBRATION = (
    "calibration_z", "calibration_chi2_per_bin", "design_point_z_mean", "design_point_z2_mean",
)  # fmt: skip
WITHIN = (
    "within_point_log_loss_gain", "within_point_log_loss_skill", "within_point_auc",
    "within_point_spread_z", "within_point_gain_coverage",
)  # fmt: skip
NESTED = ("feature_calibration", "residual_test", "design_point_predictive")
PREDICTIVE = (
    "design_points", "hits", "events", "mean_observed", "mean_predicted", "mean_bias", "mae",
    "rmse", "pearson_r", "spearman_r", "calibration_slope", "calibration_intercept", "crps",
    "weighted_interval_score", "predictive_nll", "plugin_count_nll", "draws",
)  # fmt: skip
# Descriptive keys of a predictive block or score row: shown in the setup line, not as results.
DESCRIPTIVE = (
    "weighting", "response_units", "calibration_note", "predictive_distribution", "nll_measure",
    "coverage", "interval_metrics", "event_inputs", "data", "uncertainty", "normalization_check",
    "data_provider", "partition",
)  # fmt: skip
RESIDUAL_GAINS = ("gain", "phi_gain", "rate_gain")
RESIDUAL_INFO = (
    "events", "positives", "units", "folds", "trees", "skipped", "events_available",
    "positives_available", "subsample_fraction",
)  # fmt: skip
BEST_VS_FINAL = (
    "bernoulli_log_loss", "log_loss_skill", "design_point_count_nll", "calibration_z",
    "within_point_log_loss_gain", "within_point_spread_z",
)  # fmt: skip
NOMINAL = {"1": 0.682689, "2": 0.954500, "3": 0.997300}
SIGMA_KEYS = {"1sigma": "1", "2sigma": "2", "3sigma": "3"}
CHI2_FLAG = 2.0  # own choice: per-bin chi2 of 10 bins above 2 has p ≈ 0.03 for a right model
PLOTS = {
    "validation_history.png": "validation metrics over the training steps",
    "_feature_calibration.png": "hits vs Σp in bins of each input column",
    "_residual_correction.png": "where the residual-test trees change p, against the observed hits",
    "_within_point_gain.png": "within-design-point gain against its null distribution",
    "_predictive_coverage.png": "coverage of the design-point predictive intervals",
    "_zscore.png": "quantile residual z per design point",
    "_coverage.png": "observation-predictive coverage on the scored set",
    "_precision_recall_log.png": "precision-recall of the events",
    "_calibration.png": "observed hit fraction vs mean p per bin (Wilson 95 %)",
}


@dataclass
class Check:
    evaluation: str
    name: str
    value: str
    expected: str
    ok: bool | None  # None: shown without a flag (the threshold is too rough to flag on)


def _fmt(value) -> str:
    if value is None:
        return "–"
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            return str(value)
        if value != 0 and (abs(value) < 1e-3 or abs(value) >= 1e5):
            return f"{value:.3e}"
        return f"{value:.4g}"
    if (
        isinstance(value, list)
        and len(value) == 2
        and all(isinstance(v, int | float) for v in value)
    ):
        return f"[{_fmt(value[0])}, {_fmt(value[1])}]"
    if isinstance(value, list | dict):
        text = json.dumps(value)
        return text if len(text) <= 80 else text[:77] + "..."
    return str(value)


def _label(row: dict) -> str:
    where = row.get("partition") or row.get("split")
    return f"{where}/{row.get('fidelity')} {row.get('checkpoint')}"


def _table(header: list[str], rows: list[list[str]]) -> list[str]:
    def cell(text: str) -> str:
        return text.replace("|", "\\|")

    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(cell(c) for c in r) + " |" for r in rows]
    return lines


def _metric_table(rows: list[dict], keys: tuple[str, ...]) -> list[str]:
    """One line per metric, one column per evaluation; CIs next to their metric."""
    present = [k for k in keys if any(k in r for r in rows)]
    if not present:
        return ["_not reported_"]
    lines = []
    for key in present:
        cells = []
        for r in rows:
            value = r.get(key)
            if isinstance(value, dict):
                value = ", ".join(f"{k} {_fmt(v)}" for k, v in value.items())
            text = _fmt(value) if not isinstance(value, str) else value
            if f"{key}_ci95" in r:
                text += f" (95 % {_fmt(r[f'{key}_ci95'])})"
            cells.append(text)
        lines.append([f"`{key}`", *cells])
    return _table(["Metric", *[_label(r) for r in rows]], lines)


def _consumed(row: dict, keys) -> set[str]:
    used = set()
    for key in keys:
        if key in row:
            used |= {key, f"{key}_ci68", f"{key}_ci95"}
    return used


def _coverage_checks(
    label: str, name: str, coverage: dict, total: int | None, rough: tuple[str, ...] = ()
) -> list[Check]:
    """Coverage within 2 binomial standard errors of its nominal level; ``rough`` levels are
    shown without a flag."""
    checks = []
    for level, value in coverage.items():
        level = SIGMA_KEYS.get(level, str(level))
        if value is None or level not in NOMINAL or not total:
            continue
        p = NOMINAL[level]
        se = math.sqrt(p * (1 - p) / total)
        checks.append(
            Check(label, f"{name} {level}σ", _fmt(value),
                  f"{p:.3f} ± {2 * se:.3f} (2 SE)" + (", too rough to flag" if level in rough
                                                       else ""),
                  None if level in rough else abs(value - p) <= 2 * se)
        )  # fmt: skip
    return checks


def _ci_excludes_zero(ci) -> bool:
    return ci is not None and (ci[0] > 0 or ci[1] < 0)


def row_checks(row: dict) -> list[Check]:
    """Automatic checks of one held-out evaluation (thresholds: docs/run-summary.md)."""
    label, out = _label(row), []

    def add(name, value, expected, ok):
        out.append(Check(label, name, value, expected, ok))

    if (z := row.get("calibration_z")) is not None:
        add("calibration_z", _fmt(z), "|z| < 3", abs(z) < 3)
    if (c := row.get("calibration_chi2_per_bin")) is not None:
        add("calibration_chi2_per_bin", _fmt(c), f"≈ 1, flag > {CHI2_FLAG:g}", c <= CHI2_FLAG)
    points = row.get("design_points")
    if (m := row.get("design_point_z_mean")) is not None and points:
        limit = 3 / math.sqrt(points)
        add("design_point_z_mean", _fmt(m), f"0 ± {limit:.3f} (3 SE)", abs(m) <= limit)
    if (m := row.get("design_point_z2_mean")) is not None and points:
        limit = 3 * math.sqrt(2 / points)
        add("design_point_z2_mean", _fmt(m), f"1 ± {limit:.3f} (3 SE)", abs(m - 1) <= limit)
    if (s := row.get("log_loss_skill")) is not None:
        add("log_loss_skill", _fmt(s), "> 0", s > 0)
    if (lift := row.get("lift")) is not None:
        add("lift", _fmt(lift), "> 1", lift > 1)
    if (ci := row.get("within_point_log_loss_gain_ci95")) is not None:
        add("within_point_log_loss_gain 95 % CI", _fmt(ci), "> 0", ci[0] > 0)
    if (ci := row.get("within_point_auc_ci95")) is not None:
        add("within_point_auc 95 % CI", _fmt(ci), "> 0.5", ci[0] > 0.5)
    if (z := row.get("within_point_spread_z")) is not None:
        add("within_point_spread_z", _fmt(z), "|z| < 3", abs(z) < 3)
    if (cov := row.get("within_point_gain_coverage")) is not None:
        # docs/evaluation.md: the 3σ band edge rests on ~1.3 null draws at 1000 draws.
        out += _coverage_checks(label, "within_point_gain_coverage", cov, points, rough=("3",))
    for column, values in (row.get("feature_calibration") or {}).items():
        chi2, z = values.get("chi2_per_bin"), values.get("max_abs_z")
        if chi2 is not None:
            add(f"feature {column} chi2_per_bin", _fmt(chi2), f"flag > {CHI2_FLAG:g}",
                chi2 <= CHI2_FLAG)  # fmt: skip
        if z is not None:
            add(f"feature {column} max_abs_z", _fmt(z), "< 3", z < 3)
    residual = row.get("residual_test") or {}
    if residual.get("skipped"):
        add("residual_test", "skipped", "run", False)
    for gain in RESIDUAL_GAINS:
        if (ci := residual.get(f"{gain}_ci95")) is not None:
            add(f"residual {gain} 95 % CI", _fmt(ci), "includes 0", not _ci_excludes_zero(ci))
    predictive = row.get("design_point_predictive") or row
    for level, block in (predictive.get("interval_metrics") or {}).items():
        out += _coverage_checks(
            label, "predictive coverage", {level: block.get("coverage")}, block.get("total")
        )
    return out


def _held_out(row: dict) -> bool:
    return row.get("split") != "train"


def _sections_for_rows(rows: list[dict]) -> list[str]:
    lines = ["## Rate and event metrics", ""]
    lines += _metric_table(rows, RATE)
    lines += ["", EXPLANATION, "", "## Overall calibration", ""]
    lines += _metric_table(rows, CALIBRATION)
    lines += ["", EXPLANATION, "", "## Within design point", ""]
    lines += _metric_table(rows, WITHIN)
    lines += ["", EXPLANATION, "", "## Calibration per input feature", ""]
    featured = [r for r in rows if r.get("feature_calibration")]
    if featured:
        columns = list(dict.fromkeys(c for r in featured for c in r["feature_calibration"]))
        table = []
        for column in columns:
            cells = []
            for r in featured:
                v = r["feature_calibration"].get(column) or {}
                cells.append(f"{_fmt(v.get('chi2_per_bin'))} / {_fmt(v.get('max_abs_z'))}")
            table.append([f"`{column}`", *cells])
        lines += ["chi2 per bin / max |z| per input column.", ""]
        lines += _table(["Column", *[_label(r) for r in featured]], table)
    else:
        lines.append("_not reported_")
    lines += ["", EXPLANATION, "", "## Residual learnability test", ""]
    tested = [r for r in rows if r.get("residual_test")]
    if tested:
        table = []
        for gain in RESIDUAL_GAINS:
            cells = []
            for r in tested:
                t = r["residual_test"]
                cells.append(
                    f"{_fmt(t.get(gain))} (68 % {_fmt(t.get(f'{gain}_ci68'))}, "
                    f"95 % {_fmt(t.get(f'{gain}_ci95'))})"
                )
            table.append([f"`{gain}`", *cells])
        for key in RESIDUAL_INFO:
            if any(key in r["residual_test"] for r in tested):
                table.append([f"`{key}`", *[_fmt(r["residual_test"].get(key)) for r in tested]])
        lines += ["Gains in nats per positive.", ""]
        lines += _table(["Result", *[_label(r) for r in tested]], table)
    else:
        lines.append("_not reported (no `residual_test:` in the run config)_")
    lines += ["", EXPLANATION, "", "## Design-point predictive", ""]
    predictive = [r for r in rows if r.get("design_point_predictive")]
    if predictive:
        blocks = [{**r["design_point_predictive"], **{k: r[k] for k in META if k in r}}
                  for r in predictive]  # fmt: skip
        lines += _metric_table(blocks, PREDICTIVE)
        lines += ["", *_interval_lines(blocks)]
    else:
        lines.append("_not reported_")
    lines += ["", EXPLANATION, ""]
    return lines


def _interval_lines(blocks: list[dict]) -> list[str]:
    table = []
    for b in blocks:
        for level, m in (b.get("interval_metrics") or {}).items():
            table.append([
                _label(b), f"{level}σ", _fmt(m.get("nominal_probability")), _fmt(m.get("coverage")),
                f"{m.get('inside')} / {m.get('total')}", _fmt(m.get("mean_width")),
                _fmt(m.get("interval_score")),
            ])  # fmt: skip
    if not table:
        return []
    header = ["Evaluation", "Level", "Nominal", "Coverage", "Inside", "Mean width", "Int. score"]
    return _table(header, table)


def _best_vs_final(rows: list[dict]) -> list[str]:
    lines = ["## Best vs final checkpoint", ""]
    pairs = {}
    for r in rows:
        pairs.setdefault((r.get("split"), r.get("fidelity")), {})[r.get("checkpoint")] = r
    table = []
    for (split, fidelity), by in pairs.items():
        best, final = by.get("best"), by.get("final")
        if not best or not final:
            continue
        for key in BEST_VS_FINAL:
            if key in best and key in final and None not in (best[key], final[key]):
                table.append([
                    f"{split}/{fidelity}", f"`{key}`", _fmt(best[key]), _fmt(final[key]),
                    _fmt(final[key] - best[key]),
                ])  # fmt: skip
    if table:
        steps = sorted({(r.get("checkpoint"), r.get("step")) for r in rows}, key=str)
        lines += ["Steps: " + ", ".join(f"{c} {s}" for c, s in steps) + ".", ""]
        lines += _table(["Evaluation", "Metric", "Best", "Final", "Final − best"], table)
    else:
        lines.append("_only one checkpoint evaluated_")
    return [*lines, "", EXPLANATION, ""]


def _score_sections(run: Path) -> tuple[list[str], list[dict]]:
    lines, rows = [], []
    for folder in sorted(run.glob("score_*")):
        report = folder / "score.json"
        if not report.is_file():
            continue
        record = json.loads(report.read_text())
        for row in record.get("rows", []):
            rows.append(row)
            inputs = row.get("event_inputs") or {}
            donors = (
                f"donors from {inputs.get('donor_partition')}/{inputs.get('donor_fidelity')} "
                f"(seed {inputs.get('seed')}, own excluded: {inputs.get('own_excluded')})"
                if isinstance(inputs, dict) and inputs.get("donor_partition")
                else f"event inputs: {_fmt(inputs)}"
            )
            lines += [
                f"## Score: {row.get('partition')}/{row.get('fidelity')}, "
                f"checkpoint {row.get('checkpoint')}",
                "",
                f"`{folder.name}/`; {row.get('design_points')} design points, {donors}; "
                f"{row.get('predictive_distribution')}.",
                "",
            ]
            lines += _metric_table([row], PREDICTIVE)
            lines += ["", *_interval_lines([row]), "", EXPLANATION, ""]
    return lines, rows


def _setup(run: Path, rows: list[dict]) -> list[str]:
    experiment_path = run / "experiment.json"
    experiment = json.loads(experiment_path.read_text()) if experiment_path.is_file() else {}
    config = experiment.get("resolved_config") or {}
    model, training = config.get("model") or {}, config.get("training") or {}
    items = [
        ("model", model.get("kind")),
        ("architecture", model.get("architecture")),
        ("encoding", model.get("encoding")),
        ("last layer", model.get("last_layer")),
        ("loss", training.get("loss")),
        ("learning rate", training.get("learning_rate")),
        ("schedule", training.get("lr_schedule")),
        ("weight decay", training.get("weight_decay")),
        ("passes", training.get("n_passes")),
        ("batch size", training.get("batch_size")),
        ("events per design point", training.get("n_events")),
        ("seed", training.get("seed")),
        ("selection", config.get("selection") or experiment.get("selection")),
        ("data", config.get("data_directory") or experiment.get("event_store")),
        ("train sets", config.get("train_sets")),
        ("parameters", experiment.get("parameter_count")),
        ("training events", experiment.get("training_events")),
        ("selection design points", experiment.get("selection_design_points")),
        ("steps", experiment.get("steps")),
    ]
    configs = sorted(p.name for p in run.glob("*.yaml"))
    lines = ["## Run", "", f"Config copy: {', '.join(f'`{c}`' for c in configs) or '–'}.", ""]
    lines += _table(["Setting", "Value"], [[k, _fmt(v)] for k, v in items if v is not None])
    evaluated = ", ".join(sorted({_label(r) for r in rows}))
    return [*lines, "", f"Evaluations in `metrics.json`: {evaluated}.", "", EXPLANATION, ""]


def _compute(run: Path) -> list[str]:
    lines = ["## Compute", ""]
    table = []
    for path in [run / "compute.json", *sorted(run.glob("score_*/compute.json"))]:
        if not path.is_file():
            continue
        total = json.loads(path.read_text()).get("total") or {}
        table.append([
            f"`{path.relative_to(run)}`", _fmt(total.get("wall_seconds", 0) / 3600),
            _fmt(total.get("cpu_seconds", 0) / 3600), _fmt(total.get("core_hours")),
        ])  # fmt: skip
    lines += _table(["Record", "Wall h", "CPU h", "Core h"], table) if table else ["_none_"]
    return [*lines, ""]


def _plots(run: Path) -> list[str]:
    lines = ["## Plots", ""]
    files = sorted(p.relative_to(run) for p in run.glob("*.png"))
    files += sorted(p.relative_to(run) for p in run.glob("score_*/*.png"))
    for path in files:
        meaning = next((v for k, v in PLOTS.items() if path.name.endswith(k)), "no description")
        lines.append(f"- `{path}`: {meaning}")
    return [*(lines if files else [*lines, "_none_"]), ""]


def _other(rows: list[dict], score_rows: list[dict], run: Path) -> list[str]:
    known_row = set(META) | set(NESTED)
    for keys in (RATE, CALIBRATION, WITHIN):
        known_row |= {k for r in rows for k in _consumed(r, keys)}
    table = []
    for r in rows:
        for key, value in r.items():
            if key not in known_row and not (key.endswith(("_ci68", "_ci95"))
                                             and key[:-5] in known_row):  # fmt: skip
                table.append([_label(r), f"`{key}`", _fmt(value)])
        predictive = r.get("design_point_predictive") or {}
        for key, value in predictive.items():
            if key not in PREDICTIVE and key not in DESCRIPTIVE:
                table.append([_label(r), f"`design_point_predictive.{key}`", _fmt(value)])
        residual = r.get("residual_test") or {}
        known_residual = set(RESIDUAL_INFO) | {
            f"{g}{s}" for g in RESIDUAL_GAINS for s in ("", "_ci68", "_ci95")
        }
        for key, value in residual.items():
            if key not in known_residual:
                table.append([_label(r), f"`residual_test.{key}`", _fmt(value)])
    for r in score_rows:
        for key, value in r.items():
            if key not in PREDICTIVE and key not in DESCRIPTIVE and key not in META:
                table.append([_label(r), f"`{key}`", _fmt(value)])
    read = {"metrics.json", "experiment.json", "compute.json", "history.json"}
    unread = sorted(p.name for p in run.glob("*.json") if p.name not in read)
    lines = ["## Other results", ""]
    lines += _table(["Evaluation", "Key", "Value"], table) if table else ["_none_"]
    if unread:
        lines += ["", "Result files not summarized: " + ", ".join(f"`{n}`" for n in unread) + "."]
    return [*lines, "", EXPLANATION, ""]


def load_rows(run: Path) -> list[dict]:
    path = run / "metrics.json"
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found; is {run} a finished run?")
    rows = json.loads(path.read_text())
    if not isinstance(rows, list) or not all(isinstance(r, dict) and "split" in r for r in rows):
        raise ValueError(
            f"{path}: not the metrics of an event-model or stream run (GP runs are not covered)"
        )
    return rows


def render(run: Path) -> str:
    run = Path(run)
    rows = load_rows(run)
    score_lines, score_rows = _score_sections(run)
    checks = [c for r in rows if _held_out(r) for c in row_checks(r)]
    checks += [c for r in score_rows for c in row_checks(r)]
    code = code_block()
    flagged = sum(c.ok is False for c in checks)
    lines = [
        f"# Run summary: {run.parent.parent.name}/{run.parent.name}/{run.name}",
        "",
        f"Run: `{run}`. Numbers from the run's files (`legend_optical_map_ml.run_summary`, "
        f"commit {code.get('commit', '?')}, RESUM_FLEX "
        f"{(code.get('resum_flex') or {}).get('commit', '?')}); meanings and thresholds: "
        "RESUM_FLEX `docs/evaluation.md`, `docs/run-summary.md`. The explanations are written "
        "by whoever reads the results, not by the script.",
        "",
        "## Findings",
        "",
        "_to be written: what this run's results say, in a few lines; no comparison with "
        "other runs_",
        "",
        f"## Automatic checks ({flagged} of {len(checks)} flagged)",
        "",
    ]
    result = {True: "ok", False: "**flag**", None: "shown"}
    table = [[c.evaluation, c.name, c.value, c.expected, result[c.ok]] for c in checks]
    lines += _table(["Evaluation", "Check", "Value", "Expected", "Result"], table)
    lines += ["", EXPLANATION, ""]
    lines += _setup(run, rows)
    lines += _sections_for_rows(rows)
    lines += score_lines
    lines += _best_vs_final(rows)
    lines += _compute(run)
    lines += _plots(run)
    lines += _other(rows, score_rows, run)
    return "\n".join(lines)


def write_summary(run, *, force: bool = False) -> Path:
    path = Path(run) / "summary.md"
    if path.exists() and not force:
        raise FileExistsError(
            f"{path} exists and may hold written explanations; pass --force to replace it"
        )
    text = render(Path(run))
    path.write_text(text)
    return path


def main(argv=None):
    import argparse

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("run", help="finished run directory (event model or stream)")
    parser.add_argument("--force", action="store_true", help="replace an existing summary.md")
    args = parser.parse_args(argv)
    print(write_summary(args.run, force=args.force), flush=True)


if __name__ == "__main__":
    main()
