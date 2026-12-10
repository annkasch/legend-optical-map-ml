"""Stream field configs on the box photon store: the base field and its input twins.

`field_raw_mom.cos_lr3e-3_p40_b16384.yaml` is the field (raw position + raw momentum); a twin
appends store sidecar columns (`_los_mesh`: line of sight with the mesh geometry,
docs/line-of-sight.md; `_stage`: end_stage, docs/photon-store.md) and changes nothing else that
the model learns.
"""

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "configs" / "photon_x+300+500_y-100+100_z-100+100"
VOXEL = ROOT / "configs" / "voxel_sets_x+300+500_y-100+100_z-100+100_5mm"
BASE = "field_raw_mom.cos_lr3e-3_p40_b16384"
TWIN_ALLOWED = {  # what a run with extra columns may change against the base
    ("event_source_options",), ("dim_phi",), ("dim_theta",), ("data_provider",),
    ("data_directory",), ("data_config",), ("evaluation",), ("history_design_points",),
    ("output_directory",),
}


def _changed(a, b, path=()):
    """Paths of the leaves that differ between two nested dicts."""
    if isinstance(a, dict) and isinstance(b, dict):
        return [p for k in a.keys() | b.keys() for p in _changed(a.get(k), b.get(k), (*path, k))]
    return [] if a == b else [path]


def _load(path: Path):
    from schemas.surrogates import load_stream_config, load_surrogate_config

    stream = "event_store" in yaml.safe_load(path.read_text())
    return (load_stream_config if stream else load_surrogate_config)(path)


def _columns(config) -> list[str]:
    extra = config.event_source_options.get("extra_columns")
    return [] if extra is None else [extra] if isinstance(extra, str) else list(extra)


def test_changed_lists_nested_leaves():
    # synthetic: the comparison helper alone
    a = {"x": 1, "t": {"lr": 1e-3, "p": 40}}
    b = {"x": 1, "t": {"lr": 3e-3, "p": 40}, "y": 2}
    assert sorted(_changed(a, b)) == [("t", "lr"), ("y",)]


def test_base_field_is_raw_raw_with_a_score():
    from schemas.surrogates import load_score_config

    base = _load(FOLDER / f"{BASE}.yaml")
    assert base.model.kind == "field" and base.model.encoding.kind == "none"
    assert base.model.direction.encoding == "momentum"
    assert base.training.lr_schedule.kind == "cosine" and base.training.learning_rate == 3e-3
    assert (base.training.n_passes, base.training.batch_size) == (40, 16384)
    score = load_score_config(FOLDER / f"score.{BASE}.yaml")
    assert score.run == base.output_directory
    assert score.output_directory == base.output_directory / "score_rate_validation_hf"
    assert score.sets == ["rate_validation/hf"]


def test_mesh_twin_adds_the_line_of_sight_columns_and_scores_on_their_view():
    """_los_mesh = base + extra_columns los_mesh (10 columns), selected on the store's
    validation photons; its score is the base score on the view theta_absolute_los_mesh."""
    from schemas.surrogates import load_score_config

    from legend_optical_map_ml.config import load_optical_config
    from legend_optical_map_ml.line_of_sight import COLUMNS, column_names

    base = _load(FOLDER / f"{BASE}.yaml")
    twin = _load(FOLDER / f"{BASE}_los_mesh.yaml")
    changed = _changed(base.model_dump(mode="json"), twin.model_dump(mode="json"))
    assert ("output_directory",) in changed
    assert all(c[:1] in TWIN_ALLOWED for c in changed), changed
    assert _columns(twin) == [*_columns(base), "los_mesh"]
    assert twin.event_source_options["in_memory"] is True
    assert twin.dim_phi == base.dim_phi + len(COLUMNS) + 1  # + pen with the mesh geometry
    assert getattr(twin, "data_directory", None) is None and not twin.evaluation
    assert twin.output_directory.parts[-3:] == (f"{BASE.replace('.', '_')}_los_mesh",
                                                "v1", "seed0")
    geometry = ROOT / "outputs/repeat_box_x+300+500_y-100+100_z-100+100/geometry_near_box_mesh.json"
    if geometry.is_file():  # outputs are not in the repository
        names, _ = column_names(geometry)
        assert len(names) == len(COLUMNS) + 1
    score = load_score_config(FOLDER / f"score.{BASE}_los_mesh.yaml")
    plain = load_score_config(FOLDER / f"score.{BASE}.yaml")
    assert score.run == twin.output_directory
    assert score.output_directory == twin.output_directory / "score_rate_validation_hf"
    a, b = score.model_dump(mode="json"), plain.model_dump(mode="json")
    assert {k for k in a if a[k] != b[k]} == {
        "run", "output_directory", "data_provider", "data_directory"}
    view = load_optical_config(VOXEL / "data.yaml").view_configs()["theta_absolute_los_mesh"]
    assert score.data_directory == view.output_directory
    assert view.phi.line_of_sight.geometry.name == "geometry_near_box_mesh.json"


def test_stage_twin_adds_the_stage_columns_without_a_score():
    """_stage = base + the sidecar `stage` (2 columns), no voxel evaluation and no score config
    (the stage is known only for simulated photons)."""
    from legend_optical_map_ml.photon_path import COLUMNS

    base = _load(FOLDER / f"{BASE}.yaml")
    twin = _load(FOLDER / f"{BASE}_stage.yaml")
    changed = _changed(base.model_dump(mode="json"), twin.model_dump(mode="json"))
    assert ("output_directory",) in changed
    assert all(c[:1] in TWIN_ALLOWED for c in changed), changed
    assert _columns(twin) == [*_columns(base), "stage"]
    assert twin.dim_phi == base.dim_phi + len(COLUMNS)
    assert getattr(twin, "data_directory", None) is None and not twin.evaluation
    assert not (FOLDER / f"score.{BASE}_stage.yaml").exists()
