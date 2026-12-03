"""Line-of-sight columns on a hand-made geometry, store sidecars and the loader's extra columns."""

import json

import numpy as np
import pytest

from legend_optical_map_ml.line_of_sight import (
    CLASSES,
    COLUMNS,
    Geometry,
    columns,
    read_sidecar,
    sidecar_paths,
    write_store,
)
from legend_optical_map_ml.photon_loader import PhotonStream, labels
from legend_optical_map_ml.photon_store import build, load_manifest, shards
from tests.test_photon_store import chunk, store_config, stored

torch = pytest.importorskip("torch")

AXIS = (500.0, 0.0)  # mm
SHROUD_R, CRYSTAL_R = 60.0, 40.0


def geometry_file(tmp_path):
    """One string at x = 500 mm: crystal r 40, z -50..50; shroud r 60 with a 30° gap around
    azimuth 90°; a copper box at x 700..720, y 100..120; re-entrance tube r 1000."""
    az = np.radians(np.arange(0, 360, 0.5))
    az = az[np.abs(np.degrees(az) - 90) > 15]
    fibres = [[AXIS[0] + SHROUD_R * np.cos(a), AXIS[1] + SHROUD_R * np.sin(a), -1000, 1000]
              for a in az]
    geo = dict(
        units="mm",
        fibres=fibres,
        crystals=[dict(name="V1", x=AXIS[0], y=AXIS[1], z0=-50, z1=50, r=CRYSTAL_R)],
        solids=[
            dict(name="box", material="metal_copper", lo=[700, 100, -500], hi=[720, 120, 500]),
            dict(name="reentrance_tube_copper", material="metal_copper",
                 lo=[-1000, -1000, -3000], hi=[1000, 1000, 3000]),
        ],
    )
    path = tmp_path / "geometry.json"
    path.write_text(json.dumps(geo))
    return path


def one(path, position_mm, direction):
    return columns(np.array([position_mm]) / 1e3, np.array([direction], dtype=float), path)[0]


def first(row):
    return CLASSES[int(np.argmax(row[:5]))], float(row[5])


def test_hand_checked_rays(tmp_path):
    path = geometry_file(tmp_path)
    between = (550.0, 0.0, 0.0)  # between crystal (r 40) and shroud (r 60)
    assert first(one(path, between, (1, 0, 0))) == ("fibre_near", pytest.approx(0.010, abs=1e-6))
    assert first(one(path, between, (-1, 0, 0))) == ("ge", pytest.approx(0.010, abs=1e-6))
    # Through the gap at azimuth 90° (straight up in y from the axis line): on to the wall.
    cls, dist = first(one(path, (500.0, 45.0, 0.0), (0, 1, 0)))
    assert cls == "wall" and dist == pytest.approx((np.sqrt(1000**2 - 500**2) - 45) / 1e3)
    # Outside the shroud, towards the copper box (no fibre on the way).
    row = one(path, (710.0, 0.0, 0.0), (0, 1, 0))
    assert first(row) == ("solid", pytest.approx(0.100, abs=1e-6))
    # Above the crystal, looking down: its top cap at z = 50.
    assert first(one(path, (500.0, 0.0, 80.0), (0, 0, -1))) == ("ge", pytest.approx(0.030))
    # Straight up: meets nothing -> wall class, distance capped.
    assert first(one(path, (600.0, 0.0, 0.0), (0, 0, 1))) == ("wall", pytest.approx(3.0))
    # Radial cosine and axis distance: from the nearest axis, horizontal direction only.
    row = one(path, between, (1, 0, 0))
    assert row[COLUMNS.index("los_axis_distance")] == pytest.approx(0.050)
    assert row[COLUMNS.index("los_axis_cos")] == pytest.approx(1.0)
    assert one(path, between, (0, 1, 0))[COLUMNS.index("los_axis_cos")] == pytest.approx(0.0)
    # Momentum length does not matter; zero momentum is an error.
    np.testing.assert_array_equal(one(path, between, (5, 0, 0)), one(path, between, (1, 0, 0)))
    with pytest.raises(ValueError):
        one(path, between, (0, 0, 0))


def test_fibre_from_outside_and_other_shroud_class(tmp_path):
    path = geometry_file(tmp_path)
    # Vertex far from the string (nearest axis is still the only one): fibre_near.
    row = one(path, (400.0, 0.0, 0.0), (1, 0, 0))
    assert first(row) == ("fibre_near", pytest.approx(0.040, abs=1e-6))
    assert row[COLUMNS.index("los_fibre_distance")] == pytest.approx(0.040, abs=1e-6)
    g = Geometry(path)
    assert len(g.shrouds) == 1 and g.r_wall == pytest.approx(1000)


@pytest.fixture
def store_with_los(tmp_path):
    for i in range(12):
        chunk(tmp_path / "box" / "results", i)
    config = store_config(tmp_path)
    build(config, workers=1)
    geometry = geometry_file(tmp_path)
    write_store(config.store, geometry, "los", workers=1)
    return config, geometry


def test_sidecars_equal_direct_columns(store_with_los):
    config, geometry = store_with_los
    manifest = load_manifest(config.store)
    for split in ("train", "validation", "test"):
        for shard in shards(manifest, split):
            values, meta = read_sidecar(config.store, shard, "los")
            rec = np.fromfile(config.store / shard["records"], dtype=np.float32).reshape(-1, 7)
            np.testing.assert_array_equal(values, columns(rec[:, :3], rec[:, 3:6], geometry))
            assert meta["columns"] == list(COLUMNS) and meta["n_photons"] == len(rec)


def test_loader_appends_extra_columns(store_with_los):
    config, geometry = store_with_los
    stream = PhotonStream(config.store, "train", block_photons=7, buffer_photons=20,
                          in_memory=True, extra_columns="los")
    names, units = stream.columns
    assert names == ["x", "y", "z", "px", "py", "pz", *COLUMNS] and len(units) == len(names)
    # batches: every row's extras are the columns of its own raw inputs, label unchanged
    rows = torch.cat(list(stream.batches(16, 1))).numpy()
    assert rows.shape[1] == len(names) + 1 and len(rows) == stream.n_photons
    np.testing.assert_array_equal(rows[:, 6:-1], columns(rows[:, :3], rows[:, 3:6], geometry))
    raw = stored(config.store, "train")
    assert sorted(labels(rows).tolist()) == sorted(labels(raw).tolist())
    # load(): same rows in shard order
    loaded = stream.load()
    np.testing.assert_array_equal(loaded[:, :6], raw[:, :6])
    np.testing.assert_array_equal(loaded[:, 6:-1], columns(raw[:, :3], raw[:, 3:6], geometry))
    np.testing.assert_array_equal(labels(loaded), labels(raw))
    # normalization: moments of inputs + extras of the train photons (sample > store)
    norm = stream.normalization()
    values = loaded[:, :-1].astype(float)
    assert norm["columns"] == names and norm["extra_columns"] == "los"
    np.testing.assert_allclose(norm["offset"], values.mean(0), rtol=1e-6, atol=1e-9)


def test_loader_extra_columns_with_transform(store_with_los):
    config, geometry = store_with_los
    transform = {"phi": {"vertex": {"representation": "absolute", "coordinates": "cylindrical"},
                         "momentum": {"representation": "components"}}}
    stream = PhotonStream(config.store, "train", block_photons=7, buffer_photons=20,
                          in_memory=True, extra_columns="los", transform=transform)
    rows = torch.cat(list(stream.batches(16, 0))).numpy()
    width = len(stream.columns[0]) - len(COLUMNS)
    assert rows.shape[1] == width + len(COLUMNS) + 1
    loaded = stream.load()
    raw = stored(config.store, "train")
    np.testing.assert_array_equal(loaded[:, width:-1], columns(raw[:, :3], raw[:, 3:6], geometry))


def test_missing_or_mismatched_sidecars_are_errors(store_with_los):
    config, _ = store_with_los
    with pytest.raises(ValueError, match="in_memory"):
        PhotonStream(config.store, "train", extra_columns="los")
    with pytest.raises(FileNotFoundError):
        PhotonStream(config.store, "train", in_memory=True, extra_columns="other")
    shard = shards(load_manifest(config.store), "train")[0]
    npy, _ = sidecar_paths(config.store, shard, "los")
    np.save(npy, np.zeros((1, len(COLUMNS)), dtype=np.float32))
    with pytest.raises(ValueError, match="do not match"):
        PhotonStream(config.store, "train", in_memory=True, extra_columns="los")
