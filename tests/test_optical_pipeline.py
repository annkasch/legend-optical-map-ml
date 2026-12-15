"""Optical fixtures verify event alignment, leakage prevention and integration."""

import csv
import json
from dataclasses import replace

import numpy as np
import pytest

from legend_optical_map_ml.config import ANOMALOUS_FILE, OpticalDataConfig
from legend_optical_map_ml.features import (
    AffineTransform,
    cylindrical,
    decode_absolute_phi,
    make_features,
    make_labels,
)
from legend_optical_map_ml.pipeline import load_partition, prepare_optical_data
from legend_optical_map_ml.reader import read_optical_runs, read_run
from legend_optical_map_ml.split import assign_splits, integer_targets, save_manifest

h5py = pytest.importorskip("h5py")


def load(out, partition, fidelity="lf"):
    return load_partition(out, partition, fidelity)[0]


def has(out, partition, fidelity="lf"):
    from legend_optical_map_ml.view import OpticalView

    return (partition, fidelity) in OpticalView(out).available()


def fixture_file(
    root,
    fidelity="lf",
    run=1,
    center=(0.1, 0.2, 0.3),
    n=8,
    hit_ids=(3, 3, 1),
    detectors=(10, 11, 10),
):
    x, y, z = center
    path = root / fidelity / f"run{run:03}_x{x:+.3f}_y{y:+.3f}_z{z:+.3f}.stp.lh5"
    path.parent.mkdir(parents=True, exist_ok=True)
    ids = np.arange(n, dtype=np.int32)[::-1]
    with h5py.File(path, "w") as h:
        h["number_of_simulated_events"] = n

        def ds(name, values, units=None):
            d = h.create_dataset(name, data=values)
            if units:
                d.attrs["units"] = units

        ds("vtx/evtid", ids)
        for i, axis in enumerate("xyz"):
            ds(f"vtx/{axis}loc", np.full(n, center[i]) + np.linspace(-0.002, 0.002, n), "m")
            ds(f"vtx/p{axis}", np.arange(n) * 1e-6 + (i + 1) * 1e-5, "MeV")
        ds("vtx/time", np.zeros(n), "ns")
        ds("vtx/n_part", np.ones(n, dtype=np.int32))
        ds("stp/optical/evtid", np.array(hit_ids, dtype=np.int32))
        ds("stp/optical/det_uid", np.array(detectors, dtype=np.int32))
        ds("stp/optical/time", np.arange(len(hit_ids), dtype=float), "ns")
        ds("stp/optical/wavelength", np.full(len(hit_ids), 500.0), "nm")
    return path


def config(tmp_path, **updates):
    return OpticalDataConfig.model_validate(
        {
            "source": {"directory": str(tmp_path / "source")},
            "output_directory": str(tmp_path / "output"),
            "split": {"manifest": str(tmp_path / "manifest.json")},
            **updates,
        }
    )


def dataset(tmp_path, number=10):
    c = config(tmp_path)
    for i in range(number):
        for fidelity in ("lf", "hf"):
            fixture_file(
                c.source.directory,
                fidelity,
                i,
                (0.05 * i, 0.01 * i, 0.2),
                n=8 if fidelity == "lf" else 12,
            )
    return c


def test_reader_preserves_event_pairs_and_collapses_hits(tmp_path):
    c = config(tmp_path)
    p = fixture_file(c.source.directory)
    r = read_run(p, c.source.directory)
    assert r.hit_event_ids.tolist() == [3, 3, 1]
    assert make_labels(r, c).tolist() == [0, 0, 0, 0, 1, 0, 1, 0]
    c.target.kind = "single_channel"
    c.target.detector_id = 11
    assert make_labels(r, c).sum() == 1
    assert make_labels(r, c)[4] == 1
    zero = read_run(
        fixture_file(c.source.directory, run=2, hit_ids=(), detectors=()), c.source.directory
    )
    assert make_labels(zero, c).sum() == 0


def test_reader_accepts_voxel_index_in_filename(tmp_path):
    c = config(tmp_path)
    src = fixture_file(c.source.directory, center=(0.385, 0.425, 0.3425))
    p = src.with_name("run00001_v00003913_x+0.3850_y+0.4250_z+0.3425.stp.lh5")
    src.rename(p)
    r = read_run(p, c.source.directory)
    assert r.file == f"lf/{p.name}"
    assert np.allclose(r.nominal_center, [0.385, 0.425, 0.3425])
    bad = p.with_name("run00002_vx_x+0.3850_y+0.4250_z+0.3425.stp.lh5")
    p.rename(bad)
    with pytest.raises(ValueError, match="filename must encode"):
        read_run(bad, c.source.directory)


@pytest.mark.parametrize(
    "corruption", ["missing", "units", "length", "nan", "duplicate", "unknown"]
)
def test_reader_rejects_invalid_input_with_filename(tmp_path, corruption):
    c = config(tmp_path)
    p = fixture_file(c.source.directory)
    with h5py.File(p, "a") as h:
        if corruption == "missing":
            del h["vtx/px"]
        elif corruption == "units":
            h["vtx/xloc"].attrs["units"] = "mm"
        elif corruption == "length":
            del h["vtx/time"]
            d = h.create_dataset("vtx/time", data=[0.0])
            d.attrs["units"] = "ns"
        elif corruption == "nan":
            h["vtx/xloc"][0] = np.nan
        elif corruption == "duplicate":
            h["vtx/evtid"][0] = 0
        elif corruption == "unknown":
            h["stp/optical/evtid"][0] = 99
    with pytest.raises(ValueError) as error:
        read_run(p, c.source.directory)
    assert p.name in str(error.value)


def test_anomaly_always_excluded(tmp_path):
    c = config(tmp_path)
    fixture_file(c.source.directory)
    path = c.source.directory / ANOMALOUS_FILE
    path.write_text("Excluded before opening, even if corrupt")
    c.source.exclude_files = []
    runs, excluded = read_optical_runs(c.source)
    assert len(runs) == 1 and excluded[0]["file"] == ANOMALOUS_FILE


def test_split_shared_voxels_reuse_and_explicit_update(tmp_path):
    c = dataset(tmp_path)
    runs, _ = read_optical_runs(c.source)
    # Simulated range midpoints differ; identity still uses nominal centers.
    runs[0] = replace(runs[0], measured_center=runs[0].measured_center + 0.001)
    assignments, payload = assign_splits(runs, c)
    assert assignments == assign_splits(runs, c)[0]
    assert payload["actual_counts"] == [[7, 7], [2, 2], [1, 1]]
    for a in runs:
        for b in runs:
            if np.array_equal(a.nominal_center, b.nominal_center):
                assert assignments[a.file] == assignments[b.file]
    save_manifest(c.split.manifest, payload)
    assert assignments == assign_splits(runs, c)[0]
    changed = [replace(runs[0], fingerprint="changed"), *runs[1:]]
    with pytest.raises(ValueError, match="Source files changed"):
        assign_splits(changed, c)
    assert assignments == assign_splits(changed, c, update=True)[0]
    extra_path = fixture_file(c.source.directory, "lf", 99, (9.0, 0.0, 0.0))
    extra = read_run(extra_path, c.source.directory)
    with pytest.raises(ValueError, match="Source files changed"):
        assign_splits([*runs, extra], c)
    updated, _ = assign_splits([*runs, extra], c, update=True)
    assert all(updated[k] == v for k, v in assignments.items())


def test_azimuth_free_groups_and_rejects_leaky_manifest(tmp_path):
    c = config(tmp_path)
    a = read_run(fixture_file(c.source.directory, center=(1.0, 0.0, 0.2)), c.source.directory)
    b = read_run(
        fixture_file(c.source.directory, run=2, center=(0.0, 1.0, 0.2)), c.source.directory
    )
    _, payload = assign_splits([a, b], c)
    payload["files"][0]["split"] = "train"
    payload["files"][1]["split"] = "test"
    save_manifest(c.split.manifest, payload)
    c.theta.coordinates = "cylindrical"
    c.theta.cylindrical.include_azimuth = False
    with pytest.raises(ValueError, match="Equivalent voxel"):
        assign_splits([a, b], c)
    c.split.manifest = tmp_path / "new_manifest.json"
    assignments, _ = assign_splits([a, b], c)
    assert assignments[a.file] == assignments[b.file]
    near = replace(b, nominal_center=np.array([0, 1 + 5e-7, 0.2]))
    assert len(set(assign_splits([a, near], c)[0].values())) == 1


def test_features_offsets_angles_and_momentum(tmp_path):
    c = config(tmp_path)
    r = read_run(fixture_file(c.source.directory, center=(0, 1, 0.2)), c.source.directory)
    theta, phi, info = make_features(r, c)
    np.testing.assert_allclose(phi[:, :3], r.positions - theta)
    assert phi[0, 0] < 0 < phi[-1, 0]
    assert info["phi"]["dimension"] == 6
    c.phi.vertex.coordinates = "cylindrical"
    _, local, _ = make_features(r, c)
    delta = r.positions - r.nominal_center
    np.testing.assert_allclose(local[:, 0], delta[:, 1], atol=1e-12)
    np.testing.assert_allclose(local[:, 1], -delta[:, 0], atol=1e-12)
    a, _, _ = cylindrical(np.array([[-1, 1e-10, 0], [-1, -1e-10, 0], [0, 0, 0]]))
    np.testing.assert_allclose(a[0], a[1], atol=1e-9)
    np.testing.assert_array_equal(a[2], [0, 0, 1, 0])
    c.theta.coordinates = "cylindrical"
    assert len(make_features(r, c)[0]) == 4
    c.theta.cylindrical.angle_encoding = "radians"
    assert len(make_features(r, c)[0]) == 3
    c.phi.vertex.representation = "absolute"
    _, absolute, _ = make_features(r, c)
    np.testing.assert_allclose(absolute[:, 0], np.hypot(*r.positions[:, :2].T))
    c.phi.momentum.representation = "direction_and_magnitude"
    _, phi, _ = make_features(r, c)
    np.testing.assert_allclose(np.linalg.norm(phi[:, -4:-1], axis=1), 1)
    with pytest.raises(ValueError, match="zero momentum"):
        make_features(replace(r, momenta=np.zeros_like(r.momenta)), c)


def test_cylindrical_momentum_rotates_into_local_frame_and_decodes(tmp_path):
    c = config(tmp_path)
    r = read_run(fixture_file(c.source.directory, center=(0, 1, 0.2)), c.source.directory)
    c.phi.momentum.coordinates = "cylindrical"
    _, phi, info = make_features(r, c)
    # Offset view: frame at the centre azimuth (90 deg): p_r = py, p_t = -px.
    np.testing.assert_allclose(phi[:, 3], r.momenta[:, 1], atol=1e-12)
    np.testing.assert_allclose(phi[:, 4], -r.momenta[:, 0], atol=1e-12)
    assert info["phi"]["names"][3:] == ["p_r_local", "p_t_local", "pz"]
    # Absolute view: frame at each vertex azimuth; decoding recovers positions and momenta.
    c.phi.vertex.representation = "absolute"
    for vertex in ("cartesian", "cylindrical"):
        for momentum in ("components", "direction_and_magnitude"):
            for encoding in ("sin_cos", "radians"):
                c.phi.vertex.coordinates = vertex
                c.phi.momentum.representation = momentum
                c.theta.cylindrical.angle_encoding = encoding
                _, phi, _ = make_features(r, c)
                pos, mom = decode_absolute_phi(phi, c)
                np.testing.assert_allclose(pos, r.positions, atol=1e-12)
                np.testing.assert_allclose(mom, r.momenta, atol=1e-9)


def test_radius_weighted_angles_are_continuous_on_the_axis_and_decode(tmp_path):
    c = config(tmp_path)
    r = read_run(fixture_file(c.source.directory, center=(-0.7, 0.15, 0.5)), c.source.directory)
    c.theta.coordinates = "cylindrical"
    c.theta.cylindrical.rotational_symmetry = 6
    c.theta.cylindrical.angle_weighting = "radius"
    c.phi.vertex.representation = "absolute"
    c.phi.vertex.coordinates = "cylindrical"
    c.phi.momentum.coordinates = "cylindrical"
    theta, phi, info = make_features(r, c)
    assert info["theta"]["names"] == ["r", "r_sin_azimuth", "r_cos_azimuth", "z"]
    radius = np.hypot(*r.positions[:, :2].T)
    np.testing.assert_allclose(np.hypot(phi[:, 1], phi[:, 2]), radius, rtol=1e-12)
    near = np.broadcast_to(r.nominal_center, r.positions.shape)
    pos, mom = decode_absolute_phi(phi, c, near=near)
    np.testing.assert_allclose(pos, r.positions, atol=1e-12)
    np.testing.assert_allclose(mom, r.momenta, atol=1e-9)
    # Near the axis the weighted angle terms go to 0 from every direction.
    tiny = cylindrical(np.array([[1e-9, 0, 0], [-1e-9, 0, 0]]), symmetry=6, weighting="radius")[0]
    np.testing.assert_allclose(tiny[:, 1:3], 0, atol=1e-8)
    with pytest.raises(ValueError, match="sin_cos"):
        type(c.theta.cylindrical).model_validate(
            {"angle_encoding": "radians", "angle_weighting": "radius"}
        )


def rotated(xyz, degrees):
    a = np.radians(degrees)
    rotation = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    return np.asarray(xyz) @ rotation.T


@pytest.mark.parametrize("vertex", ["offset", "absolute"])
def test_six_fold_symmetry_features_repeat_every_60_degrees(tmp_path, vertex):
    c = config(tmp_path)
    r = read_run(fixture_file(c.source.directory, center=(-0.7, 0.15, 0.5)), c.source.directory)
    c.theta.coordinates = "cylindrical"
    c.theta.cylindrical.rotational_symmetry = 6
    c.phi.vertex.representation = vertex
    c.phi.vertex.coordinates = "cylindrical"
    c.phi.momentum.coordinates = "cylindrical"
    theta, phi, info = make_features(r, c)
    assert info["theta"]["names"] == ["r", "sin_azimuth", "cos_azimuth", "z"]
    for degrees in (60, 120, -60, 180):
        turned = replace(
            r,
            positions=rotated(r.positions, degrees),
            momenta=rotated(r.momenta, degrees),
            nominal_center=rotated(r.nominal_center, degrees),
        )
        theta_turned, phi_turned, _ = make_features(turned, c)
        np.testing.assert_allclose(theta_turned, theta, atol=1e-12)
        np.testing.assert_allclose(phi_turned, phi, atol=1e-9)
    # Other rotations change the features.
    turned = replace(r, nominal_center=rotated(r.nominal_center, 30))
    assert not np.allclose(make_features(turned, c)[0], theta)
    if vertex == "absolute":  # the azimuth is decoded as the copy nearest the reference
        c.theta.cylindrical.angle_encoding = "sin_cos"
        with pytest.raises(ValueError, match="reference positions"):
            decode_absolute_phi(phi, c)
        near = np.broadcast_to(r.nominal_center, r.positions.shape)
        pos, mom = decode_absolute_phi(phi, c, near=near)
        np.testing.assert_allclose(pos, r.positions, atol=1e-12)
        np.testing.assert_allclose(mom, r.momenta, atol=1e-9)
        pos, _ = decode_absolute_phi(phi, c, near=rotated(near, 60))
        np.testing.assert_allclose(pos, rotated(r.positions, 60), atol=1e-12)


@pytest.mark.parametrize("method", ["standard", "minmax", "none"])
def test_normalization_constant_and_serialization(method):
    train = np.array([[1.0, 5.0], [3.0, 5.0]])
    t = AffineTransform.fit(train, method)
    saved = AffineTransform(**json.loads(json.dumps(t.to_dict())))
    np.testing.assert_array_equal(t.transform(train), saved.transform(train))
    assert t.scale[1] == 1
    assert saved.transform(np.array([[100.0, 5.0]]))[0, 0] > 1


def test_prepare_roundtrip_training_only_and_reports(tmp_path):
    c = dataset(tmp_path)
    result = prepare_optical_data(c)
    assert sum(
        result.batch(p, f).batch_size for p in result.partitions for f in result.available(p)
    ) == 20
    train_files = {name for meta in result.metadata["train"].values() for name in meta["files"]}
    assert train_files == set(result.normalization["fit_files"])
    runs, _ = read_optical_runs(c.source)
    expected = np.array([r.nominal_center for r in runs if r.file in train_files]).mean(0)
    np.testing.assert_allclose(result.normalization["theta"]["offset"], expected)
    expected_phi = np.concatenate(
        [make_features(r, c)[1] for r in runs if r.file in train_files]
    ).mean(0)
    # Events are cached in float32 (offsets of ~1e-9 m remain).
    np.testing.assert_allclose(result.normalization["phi"]["offset"], expected_phi, atol=1e-8)
    loaded = load(c.output_directory, "train")
    np.testing.assert_array_equal(loaded.phi, result.batch("train", "lf").phi)
    # The view gives the features of the original per-file path, in float32.
    train_runs = [r for r in runs if r.file in result.metadata["train"]["lf"]["files"]]
    expected = AffineTransform(**result.normalization["phi"]).transform(
        np.stack([make_features(r, c)[1] for r in train_runs])
    )
    np.testing.assert_allclose(loaded.phi, expected, atol=1e-4)
    np.testing.assert_array_equal(loaded.labels, [make_labels(r, c) for r in train_runs])
    source = result.training_source()
    probe = source.generate(2, 8, seed=1)
    assert all(len(np.unique(trial, axis=0)) == 8 for trial in probe.phi)
    assert (c.output_directory / "reports/test/lf_channels.csv").exists()
    assert (c.output_directory / "reports/development/train/lf_coverage.png").exists()
    code = json.loads((c.output_directory / "code.json").read_text())
    assert code["source"].endswith("legend_optical_map_ml") and "commit" in code["resum_flex"]
    assert "code" not in json.loads((c.output_directory / "view.json").read_text())
    before = c.split.manifest.read_text()
    c.phi.vertex.representation = "absolute"
    prepare_optical_data(c)
    assert before == c.split.manifest.read_text()


def test_design_only_and_unequal_event_counts(tmp_path):
    c = dataset(tmp_path)
    c.phi.vertex.representation = c.phi.momentum.representation = "omit"
    result = prepare_optical_data(c)
    assert result.batch("train", "lf").phi is None
    assert result.batch("train", "lf").mode.value == "design_only"
    # A repeated run must share the voxel split, exposing ragged input.
    fixture_file(c.source.directory, "lf", 98, (0.0, 0.0, 0.2), n=9)
    result = prepare_optical_data(c, update_manifest=True)
    files = result.metadata["train"]["lf"]["files"]
    batch = result.batch("train", "lf")
    counts = batch.events_per_design_point
    assert batch.is_ragged and batch.n_events == 9 and sorted(set(counts)) == [8, 9]
    assert result.metadata["train"]["lf"]["event_counts"] == counts.tolist()
    # Padding is zero and excluded; reloading preserves counts.
    assert not batch.labels[~batch.event_mask].any()
    np.testing.assert_array_equal(load(c.output_directory, "train").event_counts, counts)
    row = next(i for i, f in enumerate(files) if f.startswith("lf/run098"))
    run = read_run(c.source.directory / files[row], c.source.directory)
    np.testing.assert_array_equal(batch.labels[row, : counts[row]], make_labels(run, c))


def test_configs_and_integer_targets(tmp_path):
    assert integer_targets(85, (0.7, 0.15, 0.15)).tolist() == [59, 13, 13]
    assert integer_targets(22, (0.7, 0.15, 0.15)).tolist() == [16, 3, 3]
    with pytest.raises(ValueError, match="detector_id"):
        config(tmp_path, target={"kind": "single_channel"})
    with pytest.raises(ValueError, match="sum to 1"):
        config(tmp_path, split={"train_fraction": 0.8})


def test_cnp_context_target_and_training_smoke(tmp_path):
    import torch
    from core.surrogate_cnp import build_cnp, split_context_target
    from core.training import train_cnp
    from data.batch_source import FixedBatchSource
    from schemas.config import CNPConfig, EncoderConfig, TrainingConfig
    from schemas.data_models import InputMode, StandardBatch

    torch.set_num_threads(1)
    c = config(tmp_path)
    r = read_run(fixture_file(c.source.directory), c.source.directory)
    theta, phi, _ = make_features(r, c)
    transform = AffineTransform.fit(phi, "standard")
    batch = StandardBatch(
        mode=InputMode.FULL,
        theta=theta[None, :],
        phi=transform.transform(phi)[None, :, :],
        labels=make_labels(r, c)[None, :],
    )
    ctx, tgt = split_context_target(batch, n_context=3, seed=3)
    assert set(map(tuple, ctx.phi[0])).isdisjoint(set(map(tuple, tgt.phi[0])))
    model = build_cnp(EncoderConfig(latent_dim=8, hidden_dims=[16]), dim_theta=3, dim_phi=6)
    hist = train_cnp(
        model,
        FixedBatchSource(batch),
        cnp_config=CNPConfig(n_context_min=2, n_context_max=4),
        training_config=TrainingConfig(n_steps=2, batch_size=1, n_events_per_trial=8, eval_every=0),
    )
    assert np.isfinite(hist["loss"]).all()


def test_multiple_input_folders_deduplicate_and_keep_identities(tmp_path):
    from legend_optical_map_ml.config import SourceConfig

    first = fixture_file(tmp_path / "a", "lf", run=1)
    second = fixture_file(tmp_path / "b", "lf", run=2, center=(.4, .5, .6))
    high = fixture_file(tmp_path / "c", "hf", run=3)
    alias = tmp_path / "alias"
    alias.mkdir()
    (alias / first.name).symlink_to(first)
    source = SourceConfig(
        directories={"lf": [first.parent, second.parent, alias], "hf": [high.parent]}
    )
    runs, excluded = read_optical_runs(source)
    assert len(runs) == 3 and not excluded
    assert {r.file for r in runs} == {f"lf/{first.name}", f"lf/{second.name}", f"hf/{high.name}"}
    source.exclude_files = [f"lf/{second.name}"]
    runs, excluded = read_optical_runs(source)
    assert len(runs) == 2 and len(excluded) == 1


def test_folder_lists_reject_ambiguous_sources(tmp_path):
    import shutil

    from legend_optical_map_ml.config import SourceConfig

    with pytest.raises(ValueError, match="either directory"):
        SourceConfig(directory=tmp_path, directories={"lf": [tmp_path]})
    with pytest.raises(ValueError, match="either directory"):
        SourceConfig()
    with pytest.raises(ValueError, match="at least one folder"):
        SourceConfig(directories={"lf": []})
    first = fixture_file(tmp_path / "a")
    other = tmp_path / "other"
    other.mkdir()
    shutil.copyfile(first, other / first.name)
    with pytest.raises(ValueError, match="Ambiguous"):
        read_optical_runs(SourceConfig(directories={"lf": [first.parent, other]}))
    with pytest.raises(ValueError, match="LF and HF"):
        read_optical_runs(SourceConfig(directories={"lf": [first.parent], "hf": [first.parent]}))
    with pytest.raises(FileNotFoundError):
        read_optical_runs(SourceConfig(directories={"lf": [tmp_path / "missing"]}))


def test_preparation_config_resolves_folder_lists(tmp_path):
    from legend_optical_map_ml.config import load_optical_config

    path = tmp_path / "data.yaml"
    path.write_text(
        "source:\n  directories:\n    lf: [lf1, lf2]\n    hf: [hf]\n"
        "output_directory: prepared\nsplit:\n  manifest: split.json\n"
    )
    c = load_optical_config(path)
    assert c.source.directories['lf'] == [tmp_path / 'lf1', tmp_path / 'lf2']
    assert c.output_directory == tmp_path / 'prepared'
    assert c.split.manifest == tmp_path / 'split.json'


def test_automatic_preparation_recovers_batches_and_keeps_split(tmp_path):
    from legend_optical_map_ml.pipeline import ensure_prepared_optical_data

    c = config(tmp_path)
    for i in range(4):
        fixture_file(c.source.directory, 'lf', i, center=(float(i), 0., 0.))
    for i in range(5):
        fixture_file(c.source.directory, 'hf', i, center=(float(i), 1., 0.))
    c.split.lf_train_only = True
    c.split.hf_train_count = 2
    out = ensure_prepared_optical_data(c)
    manifest = json.loads(c.split.manifest.read_text())
    assert all(r['split'] == 'train' for r in manifest['files'] if r['fidelity'] == 'lf')
    assert sum(r['split'] == 'train' and r['fidelity'] == 'hf' for r in manifest['files']) == 2
    assert not has(out, 'validation')
    path = out / 'view.json'
    before = path.stat().st_mtime_ns
    ensure_prepared_optical_data(c)
    assert path.stat().st_mtime_ns == before
    path.unlink()
    ensure_prepared_optical_data(c)
    assert path.exists()
    assert json.loads(c.split.manifest.read_text()) == manifest
    # Rebuilding after losing the manifest also reproduces the explicit policy.
    c.split.manifest.unlink()
    ensure_prepared_optical_data(c)
    assert json.loads(c.split.manifest.read_text()) == manifest


def test_automatic_preparation_updates_changed_sources_and_policy(tmp_path):
    from legend_optical_map_ml.pipeline import ensure_prepared_optical_data

    c = config(tmp_path)
    lf = [fixture_file(c.source.directory, "lf", i, center=(float(i), 0., 0.))
          for i in range(4)]
    for i in range(5):
        fixture_file(c.source.directory, "hf", i, center=(float(i), 1., 0.))
    c.split.lf_train_only = True
    c.split.hf_train_count = 2
    out = ensure_prepared_optical_data(c)
    old = json.loads(c.split.manifest.read_text())
    old_hf = {r["file"]: r["split"] for r in old["files"] if r["fidelity"] == "hf"}
    lf[-1].unlink()
    ensure_prepared_optical_data(c)
    new = json.loads(c.split.manifest.read_text())
    assert len(new["files"]) == len(old["files"]) - 1
    assert {r["file"]: r["split"] for r in new["files"] if r["fidelity"] == "hf"} == old_hf
    assert load(out, "train").batch_size == 3
    assert len(json.loads((out / "normalization.json").read_text())["fit_files"]) == 5
    # Changed file contents also trigger rebuilding, not just changed membership.
    with h5py.File(lf[0], "r+") as h:
        h["stp/optical/evtid"][:] = [2, 2, 2]
    ensure_prepared_optical_data(c)
    assert load(out, "train").labels.sum() == 5
    fixture_file(c.source.directory, "lf", 9, center=(9., 0., 0.))
    c.split.hf_train_count = 3
    ensure_prepared_optical_data(c)
    assert load(out, "train").batch_size == 4
    assert load(out, "train", "hf").batch_size == 3
    assert load(out, "validation", "hf").batch_size == 2
    manifest = json.loads(c.split.manifest.read_text())
    assert json.loads((out / "manifest_snapshot.json").read_text()) == manifest
    path = out / "view.json"
    before = path.stat().st_mtime_ns
    ensure_prepared_optical_data(c)
    assert path.stat().st_mtime_ns == before


def role_config(tmp_path, sources, **updates):
    return OpticalDataConfig.model_validate(
        {
            "source": {"sources": sources},
            "output_directory": str(tmp_path / "output"),
            "split": {"manifest": str(tmp_path / "manifest.json"), "seed": 3},
            **updates,
        }
    )


def role_folder(root, number, offset=0.0, first_run=0):
    for i in range(number):
        path = fixture_file(root, "x", first_run + i, center=(offset + 0.05 * i, 0.1, 0.2))
        path.rename(root / path.name)
    (root / "x").rmdir()
    return root


def test_role_sources_split_by_fraction_count_and_whole_folder(tmp_path):
    from collections import Counter

    shared = role_folder(tmp_path / "shared", 10)
    counted = role_folder(tmp_path / "counted", 6, offset=1.0)
    whole = role_folder(tmp_path / "whole", 3, offset=2.0)
    c = role_config(tmp_path, [
        {"path": str(shared), "fractions": {"evt_train": 0.6, "evt_validation": 0.1,
                                           "evt_test": 0.0, "rate_train": 0.3}},
        {"path": str(counted), "counts": {"evt_train": 2, "rate_train": "rest"}},
        {"path": str(whole), "fractions": {"evt_validation": 1.0}},
    ])
    runs, _ = read_optical_runs(c.source)
    assert all(r.fidelity == "lf" for r in runs) and {r.source for r in runs} == {0, 1, 2}
    assignments, payload = assign_splits(runs, c)
    by_source = Counter((r.source, assignments[r.file]) for r in runs)
    assert by_source == {(0, "evt_train"): 6, (0, "evt_validation"): 1, (0, "rate_train"): 3,
                         (1, "evt_train"): 2, (1, "rate_train"): 4, (2, "evt_validation"): 3}
    assert assign_splits(runs, c)[0] == assignments
    result = prepare_optical_data(c)
    assert set(result.normalization["fit_files"]) == {
        f for f, role in assignments.items() if role == "evt_train"}
    for role, n in [("evt_train", 8), ("evt_validation", 4), ("rate_train", 7)]:
        assert load(c.output_directory, role).batch_size == n
    assert not has(c.output_directory, "evt_test")
    assert (c.output_directory / "reports/development/rate_train/lf_voxels.csv").exists()
    assert result.training_source().generate(1, 4, seed=0).labels.shape == (1, 4)
    assert payload["split_order"][:3] == ["evt_train", "evt_validation", "evt_test"]


def test_role_sources_reject_invalid_splits(tmp_path):
    from legend_optical_map_ml.config import RoleSource, SourceConfig

    with pytest.raises(ValueError, match="sum to 1"):
        RoleSource(path=tmp_path, fractions={"evt_train": 0.5})
    with pytest.raises(ValueError, match="either fractions or counts"):
        RoleSource(path=tmp_path)
    with pytest.raises(ValueError, match="only one role"):
        RoleSource(path=tmp_path, counts={"evt_train": "rest", "rate_train": "rest"})
    with pytest.raises(ValueError, match="only once"):
        SourceConfig(sources=[{"path": tmp_path, "fractions": {"evt_train": 1}}] * 2)
    with pytest.raises(ValueError, match="either directory"):
        SourceConfig(
            directory=tmp_path, sources=[{"path": tmp_path, "fractions": {"rate_train": 1}}]
        )
    folder = role_folder(tmp_path / "a", 4)
    with pytest.raises(ValueError, match="only split.seed"):
        role_config(tmp_path, [{"path": str(folder), "fractions": {"evt_train": 1}}],
                    split={"train_fraction": 0.5, "validation_fraction": 0.5,
                           "test_fraction": 0.0})
    c = role_config(tmp_path, [{"path": str(folder), "counts": {"evt_train": 3}}])
    runs, _ = read_optical_runs(c.source)
    with pytest.raises(ValueError, match="do not match its 4 files"):
        assign_splits(runs, c)
    # A position shared by CNP training and GP training would leak into the GP.
    twin = role_folder(tmp_path / "b", 1, first_run=50)
    c = role_config(tmp_path, [{"path": str(folder), "fractions": {"evt_train": 1}},
                               {"path": str(twin), "fractions": {"rate_train": 1}}])
    runs, _ = read_optical_runs(c.source)
    with pytest.raises(ValueError, match="shared by roles"):
        assign_splits(runs, c)


def test_role_manifest_keeps_assignments_and_detects_changes(tmp_path):
    from legend_optical_map_ml.pipeline import ensure_prepared_optical_data

    folder = role_folder(tmp_path / "a", 8)
    sources = [{"path": str(folder), "fractions": {"evt_train": 0.5, "rate_train": 0.5}}]
    c = role_config(tmp_path, sources)
    ensure_prepared_optical_data(c)
    first = json.loads(c.split.manifest.read_text())
    runs, _ = read_optical_runs(c.source)
    (folder / runs[0].file.split("/")[1]).unlink()
    runs, _ = read_optical_runs(c.source)
    with pytest.raises(ValueError, match="explicit manifest update"):
        assign_splits(runs, c)
    ensure_prepared_optical_data(c)
    kept = {r["file"]: r["split"] for r in json.loads(c.split.manifest.read_text())["files"]}
    assert kept == {r["file"]: r["split"] for r in first["files"] if r["file"] in kept}


def test_csv_file_lists_prepare_roles_and_run_mlp(tmp_path):
    from core.surrogates.experiment import run_experiment
    from schemas.surrogates import SurrogateRunConfig

    from legend_optical_map_ml.config import OpticalDataConfig
    from legend_optical_map_ml.view import OpticalView

    root = tmp_path / "inputs"
    centers = {
        "evt_train": (0.1, 0.2, 0.3),
        "evt_validation": (0.2, 0.2, 0.3),
        "rate_unlabeled": (0.3, 0.2, 0.3),
        "rate_train": (0.3, 0.2, 0.3),
        "rate_validation": (0.2, 0.2, 0.3),
    }
    files = {
        "evt_train": fixture_file(root, "lf", 1, centers["evt_train"]),
        "evt_validation": fixture_file(root, "lf", 2, centers["evt_validation"]),
        "rate_unlabeled": fixture_file(root, "lf", 3, centers["rate_unlabeled"]),
        "rate_train": fixture_file(root, "hf", 3, centers["rate_train"]),
        "rate_validation": fixture_file(root, "hf", 2, centers["rate_validation"]),
    }
    manifests = []
    for role, file in files.items():
        manifest = tmp_path / f"{role}.csv"
        exact_center = np.asarray(centers[role]) + [0.00025, 0, 0]
        with manifest.open("w", newline="") as stream:
            writer = csv.DictWriter(
                stream, fieldnames=["stp_file", "tier", "x_mm", "y_mm", "z_mm"]
            )
            writer.writeheader()
            writer.writerow(
                {
                    "stp_file": file.relative_to(tmp_path).as_posix(),
                    "tier": file.parent.name,
                    "x_mm": exact_center[0] * 1000,
                    "y_mm": exact_center[1] * 1000,
                    "z_mm": exact_center[2] * 1000,
                }
            )
        manifests.append({"path": manifest, "role": role})

    data = OpticalDataConfig.model_validate(
        {
            "source": {"manifests": manifests},
            "output_directory": tmp_path / "prepared",
            "split": {"manifest": tmp_path / "split.json"},
        }
    )
    prepare_optical_data(data, workers=1)
    view = OpticalView(data.output_directory)
    assert {r["split"] for r in json.loads(data.split.manifest.read_text())["files"]} == set(files)
    assert view.available() == {
        ("evt_train", "lf"),
        ("evt_validation", "lf"),
        ("rate_unlabeled", "lf"),
        ("rate_train", "hf"),
        ("rate_validation", "hf"),
    }
    np.testing.assert_allclose(
        view.centers(view.select("evt_train", "lf"))[0],
        np.asarray(centers["evt_train"]) + [0.00025, 0, 0],
    )

    run_config = yaml_safe_config(data.output_directory, tmp_path / "run")
    run_config["model"] = {
        "kind": "mlp",
        "architecture": {"hidden_dims": [8]},
        "last_layer": {"draws": 100},
    }
    for key in ("n_context_min", "n_context_max"):  # context-free: scores all n_events events
        del run_config["training"][key]
    run_config["hf_validation"] = False
    run_config["test_fidelities"] = []
    result = run_experiment(SurrogateRunConfig.model_validate(run_config))
    assert (result / "checkpoints/best/model.json").is_file()

    # RESUM_FLEX score stage on HF validation: donors from evt_train/lf moved by the provider.
    from core.surrogates.score_stage import run_score
    from schemas.surrogates import ScoreRunConfig

    scored = run_score(ScoreRunConfig(
        run=result, sets=["rate_validation/hf"], donors="evt_train/lf",
        output_directory=result / "score_rate_validation_hf",
    ))
    (row,) = json.loads((scored / "score.json").read_text())["rows"]
    assert np.isfinite(row["plugin_count_nll"])
    assert row["event_inputs"]["donor_partition"] == "evt_train"
    assert (scored / "rate_validation_hf_best_coverage.png").is_file()
    # Donors from the scored set itself: one voxel has no other voxel to borrow from.
    with pytest.raises(ValueError, match="another design point"):
        run_score(ScoreRunConfig(run=result, sets=["rate_validation/hf"], donors="scored",
                                 output_directory=tmp_path / "scored_self"))


def test_cnp_run_on_role_data_rejects_missing_hf(tmp_path):
    from core.surrogates.experiment import run_experiment
    from schemas.surrogates import SurrogateRunConfig

    folder = role_folder(tmp_path / "a", 6)
    c = role_config(tmp_path, [{"path": str(folder), "fractions": {
        "evt_train": 0.5, "evt_validation": 0.25, "evt_test": 0.25}}])
    prepare_optical_data(c)
    root = c.output_directory
    base = yaml_safe_config(root, tmp_path / "run")
    with pytest.raises(FileNotFoundError, match="no hf files in evt_validation"):
        run_experiment(SurrogateRunConfig.model_validate({**base, "hf_validation": True}))


def yaml_safe_config(data, output):
    return {
        "model": {"kind": "cnp", "encoder": {"type": "mlp", "latent_dim": 4,
                                             "hidden_dims": [8]}},
        "training": {"backend": "neural", "n_steps": 1, "eval_every": 1, "batch_size": 1,
                     "n_events": 4, "n_context_min": 1, "n_context_max": 2},
        "data_directory": str(data),
        "data_provider": "legend_optical_map_ml.provider:OpticalDataset",
        "partitions": {"train": "evt_train", "validation": "evt_validation", "test": "evt_test"},
        "output_directory": str(output),
        "validation_context_events": 2,
    }


def test_fast_check_skips_reading_and_detects_config_and_file_changes(tmp_path, monkeypatch):
    import legend_optical_map_ml.pipeline as pipeline

    a = role_folder(tmp_path / "a", 6)
    b = role_folder(tmp_path / "b", 4, offset=1.0, first_run=20)
    sources = [{"path": str(a), "fractions": {"evt_train": 0.5, "evt_test": 0.5}}]
    c = role_config(tmp_path, sources)
    out = pipeline.ensure_prepared_optical_data(c)
    assert (out / "source_stamp.json").is_file()
    calls = []
    real = pipeline.cached_runs
    monkeypatch.setattr(pipeline, "cached_runs", lambda *a, **k: calls.append(1) or real(*a, **k))
    pipeline.ensure_prepared_optical_data(c)
    assert not calls  # unchanged settings and files: neither raw files nor cache are read
    # Changed ratio, same everything else: data is regenerated with the new split.
    c = role_config(tmp_path, [{**sources[0], "fractions": {"evt_train": 1.0}}])
    pipeline.ensure_prepared_optical_data(c)
    assert load(out, "evt_train").batch_size == 6
    assert not has(out, "evt_test")
    # Changed input folder: regenerated from the new files.
    c = role_config(tmp_path, [{"path": str(b), "fractions": {"evt_train": 1.0}}])
    pipeline.ensure_prepared_optical_data(c)
    assert load(out, "evt_train").batch_size == 4
    # A file added to the folder changes the stamp and is picked up.
    role_folder(tmp_path / "b2", 1, offset=3.0, first_run=40)
    new_file = next((tmp_path / "b2").iterdir())
    new_file.rename(b / new_file.name)
    pipeline.ensure_prepared_optical_data(c)
    assert load(out, "evt_train").batch_size == 5


def test_cnp_run_regenerates_stale_data_from_data_config(tmp_path):
    import yaml
    from schemas.surrogates import load_surrogate_config

    from legend_optical_map_ml.provider import OpticalDataset

    ensure_matching_data = OpticalDataset.prepare

    folder = role_folder(tmp_path / "a", 6)
    data_yaml = tmp_path / "data.yaml"

    def write_data(fractions):
        data_yaml.write_text(yaml.safe_dump({
            "source": {"sources": [{"path": str(folder), "fractions": fractions}]},
            "output_directory": "prepared",
            "split": {"manifest": "prepared/split.json"},
        }))

    write_data({"evt_train": 0.5, "evt_validation": 0.5})
    run_yaml = tmp_path / "run.yaml"
    run_yaml.write_text(yaml.safe_dump({**yaml_safe_config("prepared", "run"),
                                        "data_config": "data.yaml"}))
    run = load_surrogate_config(run_yaml)
    assert run.data_config == data_yaml
    assert ensure_matching_data(run.data_config, run.data_directory)["regenerated"]
    assert not ensure_matching_data(run.data_config, run.data_directory)["regenerated"]
    write_data({"evt_train": 1.0})
    assert ensure_matching_data(run.data_config, run.data_directory)["regenerated"]
    assert load(tmp_path / "prepared", "evt_train").batch_size == 6
    with pytest.raises(ValueError, match="none of the views"):
        ensure_matching_data(run.data_config, tmp_path / "elsewhere")


def test_cnp_selection_subset_and_evaluation_threads(tmp_path):
    import torch
    from core.surrogates.evaluation import evaluation_threads
    from core.surrogates.experiment import run_experiment
    from schemas.surrogates import SurrogateRunConfig

    folder = role_folder(tmp_path / "a", 12)
    c = role_config(tmp_path, [{"path": str(folder), "fractions": {
        "evt_train": 0.5, "evt_validation": 0.5}}])
    prepare_optical_data(c)
    torch.set_num_threads(1)
    with evaluation_threads(3):
        assert torch.get_num_threads() == 1  # only evaluation calls switch threads
    config = SurrogateRunConfig.model_validate({
        **yaml_safe_config(c.output_directory, tmp_path / "run"),
        "hf_validation": False, "selection_max_design_points": 2, "evaluation_threads": 2,
    })
    output = run_experiment(config)
    experiment = json.loads((output / "experiment.json").read_text())
    assert experiment["selection_design_points"] == {"available": 6, "used": 2}
    metrics = json.loads((output / "metrics.json").read_text())
    # The final evaluation still covers every validation voxel.
    assert {m["design_points"] for m in metrics if m["split"] == "validation"} == {6}
    assert torch.get_num_threads() == 1


def test_scale_check_once_per_view(tmp_path):
    """Preparation checks the normalized column spreads once and records them; raw columns
    (vertex offsets in m next to momenta in MeV) warn, standardized columns do not."""
    import warnings

    from schemas.data_models import ScaleImbalanceWarning

    def prepare(folder, method):
        c = dataset(folder, number=6)
        c.normalization.method = method
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            prepare_optical_data(c)
        norm = json.loads((c.output_directory / "normalization.json").read_text())
        found = [w for w in caught if issubclass(w.category, ScaleImbalanceWarning)]
        return norm["scale_check"], found

    checks, found = prepare(tmp_path / "standard", "standard")
    assert not found and set(checks) == {"theta", "phi"}
    assert not checks["phi"]["imbalanced"] and checks["phi"]["ratio"] == pytest.approx(1)
    checks, found = prepare(tmp_path / "raw", "none")
    assert checks["phi"]["imbalanced"] and checks["phi"]["ratio"] > 10
    assert len([w for w in found if "phi" in str(w.message)]) == 1
