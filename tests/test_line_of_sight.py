"""Line-of-sight columns on a hand-made geometry, store sidecars and the loader's extra columns."""

import hashlib
import json

import numpy as np
import pytest

from legend_optical_map_ml.line_of_sight import (
    CLASSES,
    COLUMNS,
    MESH_CLASSES,
    Geometry,
    column_names,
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


def mesh_geometry_file(tmp_path, *, sha=None, extra_offset=False):
    """geometry_file + two solids with exact shapes (``meshes``):
    - "cable" (copper): box x 800..900, y -50..50, z -50..50, but its mesh is only the half
      plate x = 850, y 0..50, z -50..50;
    - "plate" (PEN): horizontal plate z = 200.5 over x 800..900, y -50..50 (box z 200..201).
    The other solids have no triangles."""
    geo = json.loads(geometry_file(tmp_path).read_text())
    geo["solids"] += [
        dict(name="cable", material="metal_copper", lo=[800, -50, -50], hi=[900, 50, 50]),
        dict(name="plate", material="pen", lo=[800, -50, 200], hi=[900, 50, 201]),
    ]
    half = [[[850, 0, -50], [850, 50, -50], [850, 50, 50]],
            [[850, 0, -50], [850, 50, 50], [850, 0, 50]]]
    plate = [[[800, -50, 200.5], [900, -50, 200.5], [900, 50, 200.5]],
             [[800, -50, 200.5], [900, 50, 200.5], [800, 50, 200.5]]]
    triangles = np.array(half + plate, dtype=np.float32)
    offsets = np.array([0, 0, 0, 2, 4] + ([4] if extra_offset else []), dtype=np.int64)
    npz = tmp_path / "geometry_mesh.meshes.npz"
    with npz.open("wb") as stream:
        np.savez(stream, triangles=triangles, offsets=offsets)
    geo["meshes"] = dict(file=npz.name, sha256=sha or hashlib.sha256(npz.read_bytes()).hexdigest())
    box = tmp_path / "geometry_boxes.json"  # the same solids without meshes
    box.write_text(json.dumps({k: v for k, v in geo.items() if k != "meshes"}))
    path = tmp_path / "geometry_mesh.json"
    path.write_text(json.dumps(geo))
    return path, box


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


def test_meshes_trace_exact_shapes_and_pen_class(tmp_path):
    mesh, box = mesh_geometry_file(tmp_path)
    names, _ = column_names(mesh)
    assert len(names) == 10 and names[:6] == tuple(f"los_{c}" for c in MESH_CLASSES)
    assert column_names(box) == (COLUMNS, tuple(Geometry(box).units))

    def hit(path, position, direction):
        row = one(path, position, direction)
        classes = Geometry(path).classes
        return classes[int(np.argmax(row[: len(classes)]))], float(row[len(classes)])

    wall = (np.sqrt(1000**2 - 25**2) - 780) / 1e3
    # Through the cable's box beside its half plate: the box blocks, the exact shape does not.
    assert hit(box, (780, -25, 0), (1, 0, 0)) == ("solid", pytest.approx(0.020))
    assert hit(mesh, (780, -25, 0), (1, 0, 0)) == ("wall", pytest.approx(wall))
    # Onto the half plate: a solid at its surface, not at the box face.
    assert hit(mesh, (780, 25, 0), (1, 0, 0)) == ("solid", pytest.approx(0.070))
    # From inside the box (the box test ignores it, the mesh is still in the way).
    assert hit(box, (820, 25, 0), (1, 0, 0))[0] == "wall"
    assert hit(mesh, (820, 25, 0), (1, 0, 0)) == ("solid", pytest.approx(0.030))
    # The PEN plate is its own class with meshes, a plain solid with boxes.
    assert hit(mesh, (870, 0, 100), (0, 0, 1)) == ("pen", pytest.approx(0.1005))
    assert hit(box, (870, 0, 100), (0, 0, 1)) == ("solid", pytest.approx(0.100))
    # Away from both: the same columns, one class column more.
    a, b = one(box, (550, 0, 0), (1, 0, 0)), one(mesh, (550, 0, 0), (1, 0, 0))
    np.testing.assert_array_equal(np.delete(b, MESH_CLASSES.index("pen")), a)


def test_mesh_file_must_match_the_geometry(tmp_path):
    with pytest.raises(ValueError, match="sha256"):
        Geometry(mesh_geometry_file(tmp_path, sha="0" * 64)[0])
    with pytest.raises(ValueError, match="offsets"):
        Geometry(mesh_geometry_file(tmp_path, extra_offset=True)[0])


def test_mesh_geometry_columns_reach_sidecars_and_views(tmp_path):
    from legend_optical_map_ml.features import feature_info

    for i in range(12):
        chunk(tmp_path / "box" / "results", i)
    config = store_config(tmp_path)
    build(config, workers=1)
    mesh, _ = mesh_geometry_file(tmp_path)
    write_store(config.store, mesh, "los_mesh", workers=1)
    names, _ = column_names(mesh)
    shard = shards(load_manifest(config.store), "train")[0]
    values, meta = read_sidecar(config.store, shard, "los_mesh")
    assert meta["columns"] == list(names) and values.shape[1] == 10
    stream = PhotonStream(config.store, "train", in_memory=True, extra_columns="los_mesh")
    assert stream.columns[0] == ["x", "y", "z", "px", "py", "pz", *names]
    _, both = los_views(tmp_path, mesh)
    assert feature_info(both.view_configs()["los"])["phi"]["names"] == [
        "x", "y", "z", "px", "py", "pz", *names]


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


# -- voxel views: event-cache columns, phi.line_of_sight, moved donors ---------------------------


def los_views(tmp_path, geometry):
    from tests.test_optical_pipeline import dataset
    from tests.test_views import ABSOLUTE, with_views

    base = with_views(dataset(tmp_path), {"absolute": ABSOLUTE})
    los = {"phi": {**ABSOLUTE["phi"], "line_of_sight": {"name": "los", "geometry": geometry}}}
    return base, with_views(base, {"absolute": ABSOLUTE, "los": los})


def view_events(view, partition, fidelity):
    rows = view.cache.locate(view.paths(view.select(partition, fidelity)))
    return np.concatenate([view.cache.events(r) for r in rows]).astype(float)


def test_voxel_view_reads_cached_columns(tmp_path):
    pytest.importorskip("h5py")
    from legend_optical_map_ml.features import feature_info
    from legend_optical_map_ml.line_of_sight import cached_columns, write_cache
    from legend_optical_map_ml.pipeline import ensure_prepared_optical_data, load_partition
    from legend_optical_map_ml.view import OpticalView

    geometry = geometry_file(tmp_path)
    base, both = los_views(tmp_path, geometry)
    ensure_prepared_optical_data(base)
    with pytest.raises(FileNotFoundError, match="line_of_sight cache"):
        ensure_prepared_optical_data(both)  # no cached columns yet
    absolute = OpticalView(base.view_directory("absolute"))
    rows = absolute.cache.locate(absolute.paths(absolute.rows))
    assert write_cache(absolute.cache, rows[:5], geometry, "los") == 5
    with pytest.raises(ValueError, match="No 'los' line-of-sight columns"):
        cached_columns(absolute.cache, rows, "los", geometry)  # NaN rows: not computed
    assert write_cache(absolute.cache, rows, geometry, "los", workers=2) == len(rows) - 5
    assert write_cache(absolute.cache, rows, geometry, "los") == 0  # all present
    ensure_prepared_optical_data(both)
    los = OpticalView(both.view_directory("los"))
    assert np.array_equal(los.rows, absolute.rows)
    names = feature_info(both.view_configs()["los"])["phi"]["names"]
    assert names == ["x", "y", "z", "px", "py", "pz", *COLUMNS]
    for partition, fidelity in sorted(los.available()):
        batch = load_partition(both.view_directory("los"), partition, fidelity)[0]
        plain = load_partition(both.view_directory("absolute"), partition, fidelity)[0]
        norm = los.meta["normalization"]["phi"]
        raw = batch.phi * np.asarray(norm["scale"]) + np.asarray(norm["offset"])
        valid = np.arange(raw.shape[1]) < batch.events_per_design_point[:, None]
        events = view_events(los, partition, fidelity)
        expected = columns(events[:, :3], events[:, 3:], geometry)
        np.testing.assert_allclose(raw[valid][:, 6:], expected, atol=1e-5)
        assert np.array_equal(batch.labels, plain.labels)
    # Normalization: moments of the fit files' events, line-of-sight columns included.
    norm = los.meta["normalization"]
    fit = [p for p in los.paths(los.rows) if any(p.endswith("/" + f) for f in norm["fit_files"])]
    events = np.concatenate([los.cache.events(r) for r in los.cache.locate(fit)]).astype(float)
    expected = columns(events[:, :3], events[:, 3:], geometry).mean(0)
    np.testing.assert_allclose(norm["phi"]["offset"][6:], expected, atol=1e-5)
    # Another geometry is an error for reading and for adding rows.
    other = tmp_path / "other.json"
    other.write_text(geometry.read_text().replace('"units"', '"note": 1, "units"'))
    with pytest.raises(ValueError, match="another geometry"):
        write_cache(absolute.cache, rows, other, "los")
    with pytest.raises(ValueError, match="another geometry"):
        cached_columns(absolute.cache, rows, "los", other)


def test_moved_donors_are_traced_at_their_new_positions(tmp_path):
    pytest.importorskip("h5py")
    from legend_optical_map_ml.features import decode_absolute_phi
    from legend_optical_map_ml.line_of_sight import write_cache
    from legend_optical_map_ml.pipeline import ensure_prepared_optical_data
    from legend_optical_map_ml.provider import OpticalDataset
    from legend_optical_map_ml.view import OpticalView

    geometry = geometry_file(tmp_path)
    base, both = los_views(tmp_path, geometry)
    ensure_prepared_optical_data(base)
    absolute = OpticalView(base.view_directory("absolute"))
    write_cache(absolute.cache, absolute.cache.locate(absolute.paths(absolute.rows)), geometry)
    ensure_prepared_optical_data(both)
    plain, los = (OpticalDataset(both.view_directory(n)) for n in ("absolute", "los"))
    source, target = ("train", "lf"), ("validation", "lf")
    donors = los.load(*source)[0]
    rows = np.arange(los.load(*target)[0].batch_size) % donors.batch_size
    moved = los.transfer_events(donors.phi[rows], source, rows, target)
    moved_plain = plain.transfer_events(plain.load(*source)[0].phi[rows], source, rows, target)
    valid = np.arange(moved.shape[1]) < donors.events_per_design_point[rows][:, None]

    def raw(provider, phi):
        norm = provider.normalization()["phi"]
        return phi * np.asarray(norm["scale"]) + np.asarray(norm["offset"])

    r, rp = raw(los, moved)[valid], raw(plain, moved_plain)[valid]
    np.testing.assert_allclose(r[:, :6], rp, atol=1e-5)  # vertex moved as without line of sight
    positions, momenta = decode_absolute_phi(r, los.view.config)
    np.testing.assert_allclose(r[:, 6:], columns(positions, momenta, geometry), atol=1e-4)
    assert not np.allclose(r[:, 6:], raw(los, donors.phi[rows])[valid][:, 6:])  # columns changed


def test_line_of_sight_config_rules(tmp_path):
    import yaml

    from legend_optical_map_ml.config import (
        OpticalDataConfig,
        StreamTransformConfig,
        load_optical_config,
    )

    los = {"name": "los", "geometry": "geometry.json"}
    with pytest.raises(ValueError, match="extra_columns"):
        StreamTransformConfig.model_validate(
            {"phi": {"vertex": {"representation": "absolute"}, "line_of_sight": los}})
    base, _ = los_views(tmp_path, geometry_file(tmp_path))
    data = base.model_dump(mode="json")
    with pytest.raises(ValueError, match="needs vertex absolute"):
        OpticalDataConfig.model_validate({**data, "views": {"x": {"phi": {"line_of_sight": los}}}})
    # Geometry paths resolve relative to the data YAML, in the top level and in views.
    data["phi"] = {"vertex": {"representation": "absolute"}, "line_of_sight": los}
    data["views"] = {"v": {"phi": data["phi"]}}
    path = tmp_path / "configs" / "data.yaml"
    path.parent.mkdir()
    path.write_text(yaml.safe_dump(data))
    loaded = load_optical_config(path)
    for config in loaded.view_configs().values():
        assert config.phi.line_of_sight.geometry == path.parent / "geometry.json"
    # Stored configs without the key read as no line of sight (no re-preparation).
    stored = base.stored()
    stored["phi"].pop("line_of_sight")
    assert OpticalDataConfig.model_validate(stored) == base.model_copy(update={"views": {}})
