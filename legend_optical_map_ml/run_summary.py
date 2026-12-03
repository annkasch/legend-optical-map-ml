"""Run summary: every result of one finished event-model or stream run in one document.

    python -m legend_optical_map_ml.run_summary RUN

Fills the template ``templates/run_summary.md`` (fixed text explaining each metric and test,
one ``{{placeholder}}`` per table) with the numbers of the run's ``metrics.json`` (one row per
split, fidelity and checkpoint), every ``score_*/score.json`` of the RESUM_FLEX ``score``
stage, ``experiment.json``, ``compute.json`` and its plot files, and writes ``RUN/summary.md``:
automatic checks with the threshold each uses, then one table per result group. Keys the
script does not know are listed under "Other results", so nothing is dropped. The summary
holds no hand-written text and is replaced on every call. GP runs (``mfgp``, ``binomial``)
are not covered: their results have another layout. Thresholds: ``docs/run-summary.md``.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

from core.surrogates.evaluation import CALIBRATION_BINS
from scipy.stats import chi2 as chi2_distribution

from legend_optical_map_ml.provenance import code_block

TEMPLATE = Path(__file__).parent / "templates" / "run_summary.md"
PLACEHOLDER = re.compile(r"\{\{(\w+)\}\}")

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
CHECK_GROUPS = (
    "level", "binned", "voxel_z", "skill", "within_signal", "within_spread", "within_coverage",
    "feature", "residual", "coverage",
)  # fmt: skip
BEST_VS_FINAL = (
    "bernoulli_log_loss", "log_loss_skill", "design_point_count_nll", "calibration_z",
    "within_point_log_loss_gain", "within_point_spread_z",
)  # fmt: skip
NOMINAL = {"1": 0.682689, "2": 0.954500, "3": 0.997300}
SIGMA_KEYS = {"1sigma": "1", "2sigma": "2", "3sigma": "3"}
CHI2_TAIL = 0.03  # own choice: a right model flags a chi2-per-bin check in 3 % of cases


def chi2_flag(bins: int) -> float:
    """Flag threshold of a mean per-bin chi2 over ``bins`` independent bins: the value a right
    model exceeds with probability ``CHI2_TAIL`` (chi2 with ``bins`` degrees of freedom / bins;
    1.99 for 10 bins, 1.70 for 20)."""
    return float(chi2_distribution.isf(CHI2_TAIL, bins) / bins)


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
    group: str  # one of CHECK_GROUPS: its subsection in the summary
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

    lines = ["| " + " | ".join(cell(h) for h in header) + " |", "|" + "---|" * len(header)]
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
    group: str,
    label: str,
    name: str,
    coverage: dict,
    total: int | None,
    rough: tuple[str, ...] = (),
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
            Check(group, label, f"{name} {level}σ", _fmt(value),
                  f"{p:.3f} ± {2 * se:.3f} (2 SE)" + (", too rough to flag" if level in rough
                                                       else ""),
                  None if level in rough else abs(value - p) <= 2 * se)
        )  # fmt: skip
    return checks


def _ci_excludes_zero(ci) -> bool:
    return ci is not None and (ci[0] > 0 or ci[1] < 0)


def row_checks(row: dict, *, feature_bins: int = 10) -> list[Check]:
    """Automatic checks of one held-out evaluation (thresholds: docs/run-summary.md)."""
    label, out = _label(row), []

    def add(group, name, value, expected, ok):
        out.append(Check(group, label, name, value, expected, ok))

    if (z := row.get("calibration_z")) is not None:
        add("level", "calibration_z", _fmt(z), "|z| < 3", abs(z) < 3)
    if (c := row.get("calibration_chi2_per_bin")) is not None:
        limit = chi2_flag(CALIBRATION_BINS)
        add("binned", "calibration_chi2_per_bin", _fmt(c),
            f"≈ 1, flag > {limit:.2f} ({CALIBRATION_BINS} bins)", c <= limit)  # fmt: skip
    points = row.get("design_points")
    if (m := row.get("design_point_z_mean")) is not None and points:
        limit = 3 / math.sqrt(points)
        add("voxel_z", "design_point_z_mean", _fmt(m), f"0 ± {limit:.3f} (3 SE)",
            abs(m) <= limit)  # fmt: skip
    if (m := row.get("design_point_z2_mean")) is not None and points:
        limit = 3 * math.sqrt(2 / points)
        add("voxel_z", "design_point_z2_mean", _fmt(m), f"1 ± {limit:.3f} (3 SE)",
            abs(m - 1) <= limit)  # fmt: skip
    if (s := row.get("log_loss_skill")) is not None:
        add("skill", "log_loss_skill", _fmt(s), "> 0", s > 0)
    if (lift := row.get("lift")) is not None:
        add("skill", "lift", _fmt(lift), "> 1", lift > 1)
    if (ci := row.get("within_point_log_loss_gain_ci95")) is not None:
        add("within_signal", "within_point_log_loss_gain 95 % CI", _fmt(ci), "> 0", ci[0] > 0)
    if (ci := row.get("within_point_auc_ci95")) is not None:
        add("within_signal", "within_point_auc 95 % CI", _fmt(ci), "> 0.5", ci[0] > 0.5)
    if (z := row.get("within_point_spread_z")) is not None:
        add("within_spread", "within_point_spread_z", _fmt(z), "|z| < 3", abs(z) < 3)
    if (cov := row.get("within_point_gain_coverage")) is not None:
        # docs/evaluation.md: the 3σ band edge rests on ~1.3 null draws at 1000 draws.
        out += _coverage_checks(
            "within_coverage", label, "within_point_gain_coverage", cov, points, rough=("3",)
        )
    for column, values in (row.get("feature_calibration") or {}).items():
        chi2, z = values.get("chi2_per_bin"), values.get("max_abs_z")
        if chi2 is not None:
            limit = chi2_flag(feature_bins)
            add("feature", f"{column} chi2_per_bin", _fmt(chi2),
                f"flag > {limit:.2f} ({feature_bins} bins)", chi2 <= limit)  # fmt: skip
        if z is not None:
            add("feature", f"{column} max_abs_z", _fmt(z), "< 3", z < 3)
    residual = row.get("residual_test") or {}
    if residual.get("skipped"):
        add("residual", "residual_test", "skipped", "run", False)
    for gain in RESIDUAL_GAINS:
        if (ci := residual.get(f"{gain}_ci95")) is not None:
            add("residual", f"{gain} 95 % CI", _fmt(ci), "includes 0",
                not _ci_excludes_zero(ci))  # fmt: skip
    predictive = row.get("design_point_predictive") or row
    for level, block in (predictive.get("interval_metrics") or {}).items():
        out += _coverage_checks(
            "coverage", label, "predictive coverage", {level: block.get("coverage")},
            block.get("total"),
        )  # fmt: skip
    return out


def _held_out(row: dict) -> bool:
    return row.get("split") != "train"


def _feature_table(rows: list[dict]) -> list[str]:
    featured = [r for r in rows if r.get("feature_calibration")]
    if not featured:
        return ["_not reported_"]
    columns = list(dict.fromkeys(c for r in featured for c in r["feature_calibration"]))
    table = []
    for column in columns:
        cells = []
        for r in featured:
            v = r["feature_calibration"].get(column) or {}
            cells.append(f"{_fmt(v.get('chi2_per_bin'))} / {_fmt(v.get('max_abs_z'))}")
        table.append([f"`{column}`", *cells])
    header = ["Column (χ² per bin / max |z|)", *[_label(r) for r in featured]]
    return _table(header, table)


def _residual_table(rows: list[dict]) -> list[str]:
    tested = [r for r in rows if r.get("residual_test")]
    if not tested:
        return ["_not reported (no `residual_test:` in the run config)_"]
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
    return _table(["Result", *[_label(r) for r in tested]], table)


def _predictive_table(rows: list[dict]) -> list[str]:
    predictive = [r for r in rows if r.get("design_point_predictive")]
    if not predictive:
        return ["_not reported_"]
    blocks = [{**r["design_point_predictive"], **{k: r[k] for k in META if k in r}}
              for r in predictive]  # fmt: skip
    return [*_metric_table(blocks, PREDICTIVE), "", *_interval_lines(blocks)]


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
    if not table:
        return ["_only one checkpoint evaluated_"]
    steps = sorted({(r.get("checkpoint"), r.get("step")) for r in rows}, key=str)
    lines = ["Steps: " + ", ".join(f"{c} {s}" for c, s in steps) + ".", ""]
    return lines + _table(["Evaluation", "Metric", "Best", "Final", "Final − best"], table)


def _score_sections(run: Path) -> tuple[list[str], list[dict]]:
    lines, rows = [], []
    for folder in sorted(run.glob("score_*")):
        report = folder / "score.json"
        if not report.is_file():
            continue
        record = json.loads(report.read_text())
        for row in _best(record.get("rows", [])):
            rows.append(row)
            inputs = row.get("event_inputs") or {}
            donors = (
                f"donors from {inputs.get('donor_partition')}/{inputs.get('donor_fidelity')} "
                f"(seed {inputs.get('seed')}, own excluded: {inputs.get('own_excluded')})"
                if isinstance(inputs, dict) and inputs.get("donor_partition")
                else f"event inputs: {_fmt(inputs)}"
            )
            lines += [
                f"### {row.get('partition')}/{row.get('fidelity')}, "
                f"checkpoint {row.get('checkpoint')}",
                "",
                f"`{folder.name}/`; {row.get('design_points')} design points, {donors}; "
                f"{row.get('predictive_distribution')}.",
                "",
                *_metric_table([row], PREDICTIVE),
                "",
                *_interval_lines([row]),
                "",
            ]
    return (lines or ["_no score stage run yet_"]), rows


def _run_table(run: Path) -> list[str]:
    experiment_path = run / "experiment.json"
    experiment = json.loads(experiment_path.read_text()) if experiment_path.is_file() else {}
    config = experiment.get("resolved_config") or {}
    model, training = config.get("model") or {}, config.get("training") or {}
    items = [
        ("config copy", ", ".join(sorted(p.name for p in run.glob("*.yaml"))) or None),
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
    return _table(["Setting", "Value"], [[k, _fmt(v)] for k, v in items if v is not None])


def _compute_table(run: Path) -> list[str]:
    table = []
    for path in [run / "compute.json", *sorted(run.glob("score_*/compute.json"))]:
        if not path.is_file():
            continue
        total = json.loads(path.read_text()).get("total") or {}
        table.append([
            f"`{path.relative_to(run)}`", _fmt(total.get("wall_seconds", 0) / 3600),
            _fmt(total.get("cpu_seconds", 0) / 3600), _fmt(total.get("core_hours")),
        ])  # fmt: skip
    return _table(["Record", "Wall h", "CPU h", "Core h"], table) if table else ["_none_"]


def _plots_list(run: Path) -> list[str]:
    files = sorted(p.relative_to(run) for p in run.glob("*.png"))
    files += sorted(p.relative_to(run) for p in run.glob("score_*/*.png"))
    lines = []
    for path in files:
        meaning = next((v for k, v in PLOTS.items() if path.name.endswith(k)), "no description")
        lines.append(f"- `{path}`: {meaning}")
    return lines or ["_none_"]


def _other_table(rows: list[dict], score_rows: list[dict], run: Path) -> list[str]:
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
    lines = _table(["Evaluation", "Key", "Value"], table) if table else ["_none_"]
    if unread:
        lines += ["", "Result files not summarized: " + ", ".join(f"`{n}`" for n in unread) + "."]
    return lines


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


def fill(template: str, values: dict[str, str]) -> str:
    """Replace every ``{{name}}``; a placeholder without a value, or a value without its
    placeholder, is an error (template and script must stay in step)."""
    names = set(PLACEHOLDER.findall(template))
    if missing := sorted(names - set(values)):
        raise ValueError(f"template placeholders without a value: {missing}")
    if unused := sorted(set(values) - names):
        raise ValueError(f"values without a placeholder in the template: {unused}")
    return PLACEHOLDER.sub(lambda m: values[m.group(1)], template)


def _feature_bins(run: Path) -> int:
    """Bins of the run's feature calibration (RESUM_FLEX default 10)."""
    path = run / "experiment.json"
    config = json.loads(path.read_text()).get("resolved_config") or {} if path.is_file() else {}
    return int((config.get("feature_calibration") or {}).get("bins", 10))


def _best(rows: list[dict]) -> list[dict]:
    """The selected checkpoint's rows: the summary shows only those (length)."""
    return [r for r in rows if r.get("checkpoint") == "best"]


def render(run: Path, template: Path = TEMPLATE) -> str:
    run = Path(run)
    all_rows = load_rows(run)
    rows = _best(all_rows)
    score_lines, score_rows = _score_sections(run)
    bins = _feature_bins(run)
    checks = [c for r in rows if _held_out(r) for c in row_checks(r, feature_bins=bins)]
    checks += [c for r in score_rows for c in row_checks(r, feature_bins=bins)]
    code = code_block()
    result = {True: "ok", False: "**flag**", None: "shown"}
    check_tables = {}
    for group in CHECK_GROUPS:
        members = [c for c in checks if c.group == group]
        flagged = sum(c.ok is False for c in members)
        table = [[c.evaluation, c.name, c.value, c.expected, result[c.ok]] for c in members]
        check_tables[f"check_{group}"] = (
            [f"{flagged} of {len(members)} flagged.", "",
             *_table(["Evaluation", "Check", "Value", "Expected", "Result"], table)]
            if members
            else ["_not reported_"]
        )  # fmt: skip
    evaluated = ", ".join(_label(r) for r in rows)
    tables = {
        "title": f"{run.parent.parent.name}/{run.parent.name}/{run.name}",
        "run": str(run),
        "code": f"commit {code.get('commit', '?')}, RESUM_FLEX "
        f"{(code.get('resum_flex') or {}).get('commit', '?')}",
        "flagged": str(sum(c.ok is False for c in checks)),
        "checks": str(len(checks)),
        **check_tables,
        "run_table": _run_table(run),
        "evaluations": f"Evaluations in `metrics.json`: {evaluated}.",
        "rate_table": _metric_table(rows, RATE),
        "calibration_table": _metric_table(rows, CALIBRATION),
        "within_table": _metric_table(rows, WITHIN),
        "feature_table": _feature_table(rows),
        "residual_table": _residual_table(rows),
        "predictive_table": _predictive_table(rows),
        "score_sections": score_lines,
        "best_vs_final_table": _best_vs_final(all_rows),
        "compute_table": _compute_table(run),
        "plots_list": _plots_list(run),
        "other_table": _other_table(rows, score_rows, run),
    }
    values = {k: v if isinstance(v, str) else "\n".join(v).rstrip() for k, v in tables.items()}
    return fill(Path(template).read_text(), values)


def write_summary(run) -> Path:
    """Write ``RUN/summary.md`` (replaced on every call)."""
    path = Path(run) / "summary.md"
    path.write_text(render(Path(run)))
    return path


def run_directory(config: Path, stage: str, run_seed: int | None = None) -> Path:
    """The run folder a ``train`` or ``score`` config (with ``--run-seed``) works on, resolved
    with RESUM_FLEX's own loaders: ``output_directory`` of a training run, ``run`` of a score."""
    from schemas.surrogates import (
        load_score_config,
        load_surrogate_config,
        score_with_run_seed,
        with_run_seed,
    )

    if stage == "train":
        loaded = load_surrogate_config(config)
        if run_seed is not None:
            loaded = with_run_seed(loaded, run_seed)
        return Path(loaded.output_directory)
    if stage == "score":
        loaded = load_score_config(config)
        if run_seed is not None:
            loaded = score_with_run_seed(loaded, run_seed)
        return Path(loaded.run)
    raise ValueError(f"no run summary after the {stage!r} stage (train or score only)")


def main(argv=None):
    import argparse

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("run", nargs="?", help="finished run directory (event model or stream)")
    parser.add_argument("--config", help="instead of RUN: the train or score config of the job")
    parser.add_argument("--stage", choices=["train", "score"], help="with --config")
    parser.add_argument("--run-seed", type=int, help="with --config, as given to the stage")
    args = parser.parse_args(argv)
    if (args.run is None) == (args.config is None) or (args.config and not args.stage):
        parser.error("give RUN, or --config with --stage")
    if args.run is not None:
        print(write_summary(args.run), flush=True)
        return
    run = run_directory(Path(args.config), args.stage, args.run_seed)
    try:
        load_rows(run)
    except ValueError as error:  # e.g. a scored MFGP run: nothing to summarize
        print(f"no run summary: {error}", flush=True)
        return
    print(write_summary(run), flush=True)


if __name__ == "__main__":
    main()
