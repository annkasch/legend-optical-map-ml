"""end_stage sidecars from a PhotonPath rerun, on synthetic chunks of the photon store tests."""

import shutil

import numpy as np
import pytest

from legend_optical_map_ml.line_of_sight import read_sidecar
from legend_optical_map_ml.photon_loader import PhotonStream
from legend_optical_map_ml.photon_path import COLUMNS, write_store
from legend_optical_map_ml.photon_store import build, load_manifest, shards
from tests.test_photon_store import chunk, store_config

h5py = pytest.importorskip("h5py")


def stage_of(px):
    """Synthetic end_stage of a photon from its unique id (px = 1000 * chunk + id)."""
    return (np.asarray(px).astype(np.int64) * 7) % 3


def rerun(tmp_path, n_chunks=12):
    """Copies of the chunks with a photon_path table (rows in reversed vertex order)."""
    out = tmp_path / "rerun"
    out.mkdir()
    for source in sorted((tmp_path / "box" / "results").glob("chunk*.stp.lh5"))[:n_chunks]:
        target = out / source.name
        shutil.copy(source, target)
        with h5py.File(target, "a") as h:
            pev, px = h["particles/evtid"][:], h["particles/px"][:]
            ids = h["vtx/evtid"][:][::-1]
            h["photon_path/evtid"] = ids
            h["photon_path/end_stage"] = stage_of(px[np.argsort(pev)][ids]).astype(np.int32)
    return out


@pytest.fixture
def store(tmp_path):
    for i in range(12):
        chunk(tmp_path / "box" / "results", i)
    config = store_config(tmp_path)
    build(config, workers=1)
    return config.store, rerun(tmp_path)


def test_sidecars_follow_the_shard_order(store):
    store, results = store
    write_store(store, results)
    manifest = load_manifest(store)
    for split in ("train", "validation", "test"):
        for shard in shards(manifest, split):
            values, meta = read_sidecar(store, shard, "stage")
            rec = np.fromfile(store / shard["records"], dtype=np.float32).reshape(-1, 7)
            stage = stage_of(rec[:, 3])
            np.testing.assert_array_equal(values[:, 0], stage == 1)
            np.testing.assert_array_equal(values[:, 1], stage == 2)
            assert meta["columns"] == list(COLUMNS) and meta["split"] == split


def test_loader_appends_stage_columns(store):
    store, results = store
    write_store(store, results)
    stream = PhotonStream(store, "train", in_memory=True, extra_columns="stage")
    assert stream.columns[0] == ["x", "y", "z", "px", "py", "pz", *COLUMNS]
    loaded = stream.load()  # raw inputs in shard order, then the stage columns, label last
    stage = stage_of(loaded[:, 3])
    np.testing.assert_array_equal(loaded[:, 6:8], np.column_stack([stage == 1, stage == 2]))


def test_changed_or_missing_rerun_is_an_error(store, tmp_path):
    store, results = store
    first = sorted(results.glob("*.lh5"))[0]
    with h5py.File(first, "a") as h:
        h["vtx/xloc"][0] += 1.0
    with pytest.raises(ValueError, match="differ"):
        write_store(store, results)
    with h5py.File(first, "a") as h:
        h["vtx/xloc"][0] -= 1.0
        del h["photon_path"]
    with pytest.raises(ValueError, match="no photon_path"):
        write_store(store, results)


def test_loader_reads_several_sidecars_in_list_order(store):
    store, results = store
    write_store(store, results, "stage")
    write_store(store, results, "copy")  # same columns under another sidecar name
    stream = PhotonStream(store, "train", in_memory=True, extra_columns=["stage"])
    one = stream.load()
    with pytest.raises(ValueError, match="repeat a column"):
        PhotonStream(store, "train", in_memory=True, extra_columns=["stage", "copy"])
    with pytest.raises(ValueError, match="twice"):
        PhotonStream(store, "train", in_memory=True, extra_columns=["stage", "stage"])
    with pytest.raises(FileNotFoundError):
        PhotonStream(store, "train", in_memory=True, extra_columns=["stage", "other"])
    # rename the copy's columns: two sidecars, appended in list order
    for meta in store.rglob("*.copy.json"):
        meta.write_text(meta.read_text().replace('"stage_', '"copy_'))
    stream = PhotonStream(store, "train", in_memory=True, extra_columns=["copy", "stage"])
    names = stream.columns[0]
    assert names == ["x", "y", "z", "px", "py", "pz", "copy_blue", "copy_green", *COLUMNS]
    both = stream.load()
    np.testing.assert_array_equal(both[:, :6], one[:, :6])
    np.testing.assert_array_equal(both[:, 6:8], one[:, 6:8])
    np.testing.assert_array_equal(both[:, 8:10], one[:, 6:8])
    np.testing.assert_array_equal(both[:, -1].view(np.uint32), one[:, -1].view(np.uint32))
    norm = stream.normalization()
    assert norm["columns"] == names and norm["extra_columns"] == ["copy", "stage"]


# -- voxel views: event-cache columns, phi.photon_path -------------------------------------------


def voxel_rerun(source, out):
    """Copies of the voxel files (same fidelity folders) with a photon_path table; returns
    {(file name, evtid): end_stage}."""
    truth = {}
    for path in sorted(source.rglob("*.lh5")):
        target = out / path.relative_to(source)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(path, target)
        with h5py.File(target, "a") as h:
            ids = h["vtx/evtid"][:][::-1]
            stage = ((ids * 7 + len(truth)) % 3).astype(np.int32)
            h["photon_path/evtid"] = ids
            h["photon_path/end_stage"] = stage
            truth.update({(path.name, int(i)): int(s) for i, s in zip(ids, stage, strict=True)})
    return truth


def stage_views(tmp_path):
    from tests.test_optical_pipeline import dataset
    from tests.test_views import ABSOLUTE, with_views

    base = with_views(dataset(tmp_path), {"absolute": ABSOLUTE})
    stage = {"phi": {**ABSOLUTE["phi"], "photon_path": {"name": "stage"}}}
    both = with_views(base, {"absolute": ABSOLUTE, "stage": stage})
    truth = voxel_rerun(base.source.directory, tmp_path / "rerun")
    return base, both, truth


def test_voxel_view_reads_cached_stage_columns(tmp_path):
    from legend_optical_map_ml.features import feature_info
    from legend_optical_map_ml.photon_path import cached_columns, write_cache
    from legend_optical_map_ml.pipeline import ensure_prepared_optical_data, load_partition
    from legend_optical_map_ml.view import OpticalView

    base, both, truth = stage_views(tmp_path)
    ensure_prepared_optical_data(base)
    with pytest.raises(FileNotFoundError, match="photon_path cache"):
        ensure_prepared_optical_data(both)  # no cached columns yet
    absolute = OpticalView(base.view_directory("absolute"))
    cache = absolute.cache
    rows = cache.locate(absolute.paths(absolute.rows))
    results = tmp_path / "rerun"
    assert write_cache(cache, rows[:5], results) == 5
    with pytest.raises(ValueError, match="No 'stage' photon_path columns"):
        cached_columns(cache, rows, "stage")  # NaN rows: not written
    assert write_cache(cache, rows, results, workers=2) == len(rows) - 5
    assert write_cache(cache, rows, results) == 0  # all present
    # Columns follow the cached events: one-hot of the rerun's end_stage, by vertex id.
    for r in rows:
        name = cache.path(r).rsplit("/", 1)[-1]
        with h5py.File(results / cache.path(r).rsplit("/", 2)[-2] / name) as h:
            ids = h["vtx/evtid"][:]
        stage = np.array([truth[(name, int(i))] for i in ids])
        expected = np.column_stack([stage == 1, stage == 2]).astype(np.float32)
        assert np.array_equal(cached_columns(cache, [r], "stage"), expected)
    ensure_prepared_optical_data(both)
    view = OpticalView(both.view_directory("stage"))
    assert np.array_equal(view.rows, absolute.rows)
    names = feature_info(both.view_configs()["stage"])["phi"]["names"]
    assert names == ["x", "y", "z", "px", "py", "pz", *COLUMNS]
    for partition, fidelity in sorted(view.available()):
        batch = load_partition(both.view_directory("stage"), partition, fidelity)[0]
        plain = load_partition(both.view_directory("absolute"), partition, fidelity)[0]
        norm = view.meta["normalization"]["phi"]
        raw = batch.phi * np.asarray(norm["scale"]) + np.asarray(norm["offset"])
        valid = np.arange(raw.shape[1]) < batch.events_per_design_point[:, None]
        selected = view.cache.locate(view.paths(view.select(partition, fidelity)))
        expected = cached_columns(view.cache, selected, "stage")
        np.testing.assert_allclose(raw[valid][:, 6:], expected, atol=1e-5)
        plain_norm = OpticalView(both.view_directory("absolute")).meta["normalization"]["phi"]
        plain_raw = plain.phi * np.asarray(plain_norm["scale"]) + np.asarray(plain_norm["offset"])
        np.testing.assert_allclose(raw[valid][:, :6], plain_raw[valid], atol=1e-5)
        assert np.array_equal(batch.labels, plain.labels)
    # Columns of other rerun results are an error.
    with pytest.raises(ValueError, match="other rerun results"):
        write_cache(cache, rows, tmp_path / "elsewhere")


def test_rerun_with_other_photons_is_an_error(tmp_path):
    from legend_optical_map_ml.photon_path import write_cache
    from legend_optical_map_ml.pipeline import ensure_prepared_optical_data
    from legend_optical_map_ml.view import OpticalView

    base, _, _ = stage_views(tmp_path)
    ensure_prepared_optical_data(base)
    absolute = OpticalView(base.view_directory("absolute"))
    rows = absolute.cache.locate(absolute.paths(absolute.rows))
    changed = tmp_path / "rerun" / absolute.cache.path(rows[0]).rsplit("/", 2)[-2] / \
        absolute.cache.path(rows[0]).rsplit("/", 1)[-1]
    with h5py.File(changed, "a") as h:
        x = h["vtx/xloc"][:]
        x[0] += 1e-6
        h["vtx/xloc"][...] = x
    with pytest.raises(ValueError, match="differ from the cached"):
        write_cache(absolute.cache, rows, tmp_path / "rerun")


def test_stage_inputs_are_refused_for_moved_donors_and_streams(tmp_path):
    from legend_optical_map_ml.config import StreamTransformConfig
    from legend_optical_map_ml.photon_path import write_cache
    from legend_optical_map_ml.pipeline import ensure_prepared_optical_data
    from legend_optical_map_ml.provider import OpticalDataset
    from legend_optical_map_ml.view import OpticalView

    with pytest.raises(ValueError, match="extra_columns"):
        StreamTransformConfig.model_validate(
            {"phi": {"vertex": {"representation": "absolute"}, "photon_path": {"name": "stage"}}})
    base, both, _ = stage_views(tmp_path)
    ensure_prepared_optical_data(base)
    absolute = OpticalView(base.view_directory("absolute"))
    write_cache(absolute.cache, absolute.cache.locate(absolute.paths(absolute.rows)),
                tmp_path / "rerun")
    ensure_prepared_optical_data(both)
    stage = OpticalDataset(both.view_directory("stage"))
    donors = stage.load("train", "lf")[0]
    rows = np.zeros(stage.load("validation", "lf")[0].batch_size, dtype=int)
    with pytest.raises(ValueError, match="cannot be moved"):
        stage.transfer_events(donors.phi[rows], ("train", "lf"), rows, ("validation", "lf"))
