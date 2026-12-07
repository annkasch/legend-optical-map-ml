"""Field training-setting variants field_f2.<parts>.yaml change exactly the fields their name lists.

Parts are joined by `_` (`cos_lr3e-3_p40`): `cos` = cosine learning-rate decay, `lr<x>` = learning
rate, `p<n>` = n_passes, `wd<x>` = weight decay. The base `field_f2.yaml` of each box folder is
the old setting (constant rate 1e-3, 10 passes); each variant and the base have a score config on
rate_validation/hf.
"""

import re
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
FOLDERS = (
    "photon_x+300+500_y-100+100_z-100+100",  # stream field on the photon store
    "voxel_sets_x+300+500_y-100+100_z-100+100_5mm",  # field on the voxel campaign
)
FIELDS = {
    "cos": ("training", "lr_schedule"),
    "lr": ("training", "learning_rate"),
    "p": ("training", "n_passes"),
    "wd": ("training", "weight_decay"),
    "b": ("training", "batch_size"),
}
VARIANTS = sorted(p for f in FOLDERS for p in (ROOT / "configs" / f).glob("field_f2.*.yaml"))


def _part_field(part: str):
    return FIELDS[re.match(r"cos$|[a-z]+", part).group()]


def _changed(a, b, path=()):
    """Paths of the leaves that differ between two nested dicts."""
    if isinstance(a, dict) and isinstance(b, dict):
        return [p for k in a.keys() | b.keys() for p in _changed(a.get(k), b.get(k), (*path, k))]
    return [] if a == b else [path]


def _load(path: Path):
    from schemas.surrogates import load_stream_config, load_surrogate_config

    stream = "event_store" in yaml.safe_load(path.read_text())
    return (load_stream_config if stream else load_surrogate_config)(path)


def _variant(path: Path) -> str:
    return path.name.removeprefix("field_f2.").removesuffix(".yaml")


def test_part_names_resolve_to_distinct_fields():
    # synthetic: the name parsing alone, no config files
    assert [_part_field(p) for p in "cos_lr3e-3_p40".split("_")] == [
        FIELDS["cos"],
        FIELDS["lr"],
        FIELDS["p"],
    ]


def test_both_box_folders_have_variants():
    assert {p.parent.name for p in VARIANTS} == set(FOLDERS)


@pytest.mark.parametrize("folder", FOLDERS)
def test_base_is_the_old_constant_setting_with_a_score(folder):
    from schemas.surrogates import load_score_config

    base = _load(ROOT / "configs" / folder / "field_f2.yaml")
    assert base.model.kind == "field" and base.model.encoding.max_frequency == 2.0
    assert base.training.lr_schedule.kind == "constant"
    assert (base.training.learning_rate, base.training.n_passes) == (1e-3, 10)
    path = ROOT / "configs" / folder / "score.field_f2.yaml"
    assert load_score_config(path).run == base.output_directory
    assert yaml.safe_load(path.read_text())["sets"] == ["rate_validation/hf"]


@pytest.mark.parametrize("path", VARIANTS, ids=lambda p: f"{p.parent.name[:10]}/{_variant(p)}")
def test_variant_changes_its_fields_and_has_its_own_run_and_score(path):
    from schemas.surrogates import load_score_config

    variant = _variant(path)
    fields = [_part_field(part) for part in variant.split("_")]
    assert len(set(fields)) == len(fields), "two parts change the same field"
    base = _load(path.parent / "field_f2.yaml")
    config = _load(path)
    changed = _changed(base.model_dump(mode="json"), config.model_dump(mode="json"))
    changed = {c[:2] if c[:2] == FIELDS["cos"] else c for c in changed}  # schedule sub-keys
    assert sorted(changed) == sorted([("output_directory",), *fields])
    if "cos" in variant:
        assert config.training.lr_schedule.kind == "cosine"
    assert config.output_directory.parts[-3:] == (f"field_f2_{variant}", "v1", "seed0")

    score = load_score_config(path.parent / f"score.{path.name}")
    base_score = load_score_config(path.parent / "score.field_f2.yaml")
    assert score.run == config.output_directory
    assert score.output_directory == config.output_directory / "score_rate_validation_hf"
    changed = _changed(base_score.model_dump(mode="json"), score.model_dump(mode="json"))
    assert sorted(changed) == [("output_directory",), ("run",)]


ENCODING_VARIANTS = sorted((ROOT / "configs" / FOLDERS[0]).glob("field_*.*.yaml"))
ENCODING_VARIANTS = [p for p in ENCODING_VARIANTS if not p.name.startswith("field_f2.")]
# `_los` (last part) = the twin without it plus the line-of-sight columns (docs/line-of-sight.md)
LOS_VARIANTS = [p for p in ENCODING_VARIANTS if p.stem.endswith("_los")]
# `_los_mesh` = its `_los` twin with the columns of the mesh geometry (options E1)
MESH_VARIANTS = [p for p in ENCODING_VARIANTS if p.stem.endswith("_los_mesh")]
# `_stage` (last part) = its twin plus the end_stage sidecar columns (options E2)
STAGE_VARIANTS = [p for p in ENCODING_VARIANTS if p.stem.endswith("_stage")]
ENCODING_VARIANTS = [
    p for p in ENCODING_VARIANTS if p not in LOS_VARIANTS + MESH_VARIANTS + STAGE_VARIANTS]
LOS_ALLOWED = {  # what a line-of-sight run may change against its twin
    ("event_source_options",), ("dim_phi",), ("dim_theta",), ("data_provider",),
    ("data_directory",), ("data_config",), ("evaluation",), ("history_design_points",),
    ("output_directory",),
}


def test_line_of_sight_variants_exist():
    assert {p.name for p in LOS_VARIANTS} >= {"field_raw_mom.cos_lr3e-3_p40_b16384_los.yaml"}


@pytest.mark.parametrize("path", LOS_VARIANTS, ids=lambda p: p.name)
def test_line_of_sight_variant_differs_from_its_twin_only_in_the_inputs(path):
    """field_<enc>.<parts>_los.yaml = field_<enc>.<parts>.yaml + extra_columns: los (9 columns,
    dim_phi + 9), without voxel evaluation (selected on the store's validation photons). Its
    score config is the twin's on the voxel view theta_absolute_los, which builds the same
    columns (the run has no data_directory of its own)."""
    from legend_optical_map_ml.line_of_sight import COLUMNS

    config = _load(path)
    twin = _load(path.with_name(path.name.replace("_los.yaml", ".yaml")))
    changed = _changed(twin.model_dump(mode="json"), config.model_dump(mode="json"))
    assert ("output_directory",) in changed
    assert all(c[:1] in LOS_ALLOWED for c in changed), changed
    assert config.event_source_options == {**twin.event_source_options, "extra_columns": "los"}
    assert config.event_source_options["in_memory"] is True
    assert config.dim_phi == twin.dim_phi + len(COLUMNS)
    assert getattr(config, "data_directory", None) is None and not config.evaluation
    name = path.name.removeprefix("field_").removesuffix(".yaml").replace(".", "_")
    assert config.output_directory.parts[-3:] == (f"field_{name}", "v1", "seed0")
    from schemas.surrogates import load_score_config

    from legend_optical_map_ml.config import load_optical_config
    from legend_optical_map_ml.features import feature_info

    score = load_score_config(path.parent / f"score.{path.name}")
    base = load_score_config(path.parent / f"score.{path.name.replace('_los.yaml', '.yaml')}")
    assert score.run == config.output_directory
    assert score.output_directory == config.output_directory / "score_rate_validation_hf"
    a, b = score.model_dump(mode="json"), base.model_dump(mode="json")
    assert {k for k in a if a[k] != b[k]} == {
        "run", "output_directory", "data_provider", "data_directory"}
    assert score.data_provider == "legend_optical_map_ml.provider:OpticalDataset"
    voxel = ROOT / "configs" / "voxel_sets_x+300+500_y-100+100_z-100+100_5mm"
    view = load_optical_config(voxel / "data.yaml").view_configs()["theta_absolute_los"]
    assert score.data_directory == view.output_directory
    # the view's phi columns are the run's loader columns, in the same order
    raw = ["x", "y", "z", "px", "py", "pz"]
    assert config.event_source_options.get("transform") is None
    assert feature_info(view)["phi"]["names"] == [*raw, *COLUMNS]
    assert len(raw) + len(COLUMNS) == config.dim_phi


def test_mesh_variants_exist():
    assert {p.name for p in MESH_VARIANTS} >= {"field_raw_mom.cos_lr3e-3_p40_b16384_los_mesh.yaml"}


@pytest.mark.parametrize("path", MESH_VARIANTS, ids=lambda p: p.name)
def test_mesh_variant_differs_from_its_los_twin_only_in_the_columns(path):
    """field_<enc>.<parts>_los_mesh.yaml = its _los twin with extra_columns: los_mesh, the
    sidecars of the mesh geometry (one column more: pen), and its own run."""
    from legend_optical_map_ml.line_of_sight import COLUMNS, column_names

    config = _load(path)
    twin = _load(path.with_name(path.name.replace("_los_mesh.yaml", "_los.yaml")))
    changed = _changed(twin.model_dump(mode="json"), config.model_dump(mode="json"))
    assert set(changed) == {("event_source_options", "extra_columns"), ("dim_phi",),
                            ("output_directory",)}, changed
    assert config.event_source_options["extra_columns"] == "los_mesh"
    geometry = ROOT / "outputs/repeat_box_x+300+500_y-100+100_z-100+100/geometry_near_box_mesh.json"
    if geometry.is_file():  # outputs are not in the repository
        names, _ = column_names(geometry)
        assert len(names) == len(COLUMNS) + 1
    assert config.dim_phi == twin.dim_phi + 1
    name = path.name.removeprefix("field_").removesuffix(".yaml").replace(".", "_")
    assert config.output_directory.parts[-3:] == (f"field_{name}", "v1", "seed0")
    # score config: the _los twin's, on the view theta_absolute_los_mesh (same geometry file)
    from schemas.surrogates import load_score_config

    from legend_optical_map_ml.config import load_optical_config

    score = load_score_config(path.parent / f"score.{path.name}")
    base = load_score_config(path.parent / f"score.{path.name.replace('_los_mesh', '_los')}")
    assert score.run == config.output_directory
    assert score.output_directory == config.output_directory / "score_rate_validation_hf"
    a, b = score.model_dump(mode="json"), base.model_dump(mode="json")
    assert {k for k in a if a[k] != b[k]} == {"run", "output_directory", "data_directory"}
    voxel = ROOT / "configs" / "voxel_sets_x+300+500_y-100+100_z-100+100_5mm"
    view = load_optical_config(voxel / "data.yaml").view_configs()["theta_absolute_los_mesh"]
    assert score.data_directory == view.output_directory
    assert view.phi.line_of_sight.geometry.name == "geometry_near_box_mesh.json"


def test_encoding_variants_exist():
    names = {p.name for p in ENCODING_VARIANTS}
    assert {"field_raw.cos_lr3e-3.yaml", "field_f2_mom.cos_lr3e-3.yaml"} <= names
    # frequency scan (options G1): lower max_frequency at the raw + raw recipe
    assert {f"field_{f}.cos_lr3e-3_p40_b16384.yaml" for f in ("f1", "f0p5")} <= names


def test_frequency_part_parses_the_decimal_point():
    # synthetic: the name parsing alone, as in the encoding test
    assert [float(p[1:].replace("p", ".")) for p in ("f2", "f1", "f0p5")] == [2.0, 1.0, 0.5]


@pytest.mark.parametrize("path", ENCODING_VARIANTS, ids=lambda p: p.name)
def test_encoding_variant_differs_from_its_fourier_twin_only_in_the_encodings(path):
    """field_<enc>.<parts>.yaml = field_f2.<parts>.yaml with other position / direction encodings:
    `raw` = position unencoded, `f<x>` = Fourier max_frequency x (`p` = decimal point, `f0p5` =
    0.5), `_mom` = raw momentum direction. Without a field_f2 twin, the
    run is compared with field_<enc>.cos_lr3e-3.yaml and may change the fields of its further
    parts (e.g. `p200`, `b8192`)."""
    from schemas.surrogates import load_score_config

    encoding, variant = path.name.removeprefix("field_").removesuffix(".yaml").split(".", 1)
    config = _load(path)
    position, _, direction = encoding.partition("_")
    assert config.model.encoding.kind == ("none" if position == "raw" else "fourier")
    if position != "raw":
        assert config.model.encoding.max_frequency == float(position[1:].replace("p", "."))
    assert config.model.direction.encoding == ("momentum" if direction == "mom" else "harmonics")
    twin_path = path.parent / f"field_f2.{variant}.yaml"
    if twin_path.exists():
        twin = _load(twin_path)
        allowed = {("model", "encoding"), ("model", "direction")}
    else:
        base = "cos_lr3e-3"
        assert variant.startswith(base + "_"), variant
        twin = _load(path.parent / f"field_{encoding}.{base}.yaml")
        allowed = {_part_field(part) for part in variant.removeprefix(base + "_").split("_")}
    changed = _changed(twin.model_dump(mode="json"), config.model_dump(mode="json"))
    assert ("output_directory",) in changed
    assert all(c == ("output_directory",) or c[:2] in allowed for c in changed)
    assert config.output_directory.parts[-3:] == (f"field_{encoding}_{variant}", "v1", "seed0")
    score = load_score_config(path.parent / f"score.{path.name}")
    assert score.run == config.output_directory
    assert score.output_directory == config.output_directory / "score_rate_validation_hf"


def test_stage_variants_exist():
    assert {p.name for p in STAGE_VARIANTS} >= {
        "field_raw_mom.cos_lr3e-3_p40_b16384_stage.yaml",
        "field_raw_mom.cos_lr3e-3_p40_b16384_los_mesh_stage.yaml"}


@pytest.mark.parametrize("path", STAGE_VARIANTS, ids=lambda p: p.name)
def test_stage_variant_is_its_twin_plus_the_stage_columns(path):
    """field_<...>_stage.yaml = field_<...>.yaml with the sidecar `stage` appended to its extra
    columns (dim_phi + 2), without voxel evaluation and score config (voxel views have no
    end_stage), and its own run."""
    from legend_optical_map_ml.photon_path import COLUMNS

    config = _load(path)
    twin = _load(path.with_name(path.name.replace("_stage.yaml", ".yaml")))
    changed = _changed(twin.model_dump(mode="json"), config.model_dump(mode="json"))
    assert ("output_directory",) in changed
    assert all(c[:1] in LOS_ALLOWED for c in changed), changed
    before = twin.event_source_options.get("extra_columns")
    before = [] if before is None else [before] if isinstance(before, str) else list(before)
    after = config.event_source_options["extra_columns"]
    assert ([after] if isinstance(after, str) else list(after)) == [*before, "stage"]
    assert {k: v for k, v in config.event_source_options.items() if k != "extra_columns"} == {
        k: v for k, v in twin.event_source_options.items() if k != "extra_columns"}
    assert config.event_source_options["in_memory"] is True
    assert config.dim_phi == twin.dim_phi + len(COLUMNS)
    assert getattr(config, "data_directory", None) is None and not config.evaluation
    assert not (path.parent / f"score.{path.name}").exists()
    name = path.name.removeprefix("field_").removesuffix(".yaml").replace(".", "_")
    assert config.output_directory.parts[-3:] == (f"field_{name}", "v1", "seed0")
