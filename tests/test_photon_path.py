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
