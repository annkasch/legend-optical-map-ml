"""Line-of-sight inputs: what a photon's straight ray meets first in the detector geometry.

Geometry: a JSON file from ``scripts/extract_geometry.py`` (mm, world frame = photon frame):
``fibres`` [x, y, z_bottom, z_top] (vertical TPB fibres, grouped into shrouds around the
strings), ``crystals`` (HPGe as vertical cylinders: x, y, z0, z1, r) and ``solids`` (other
string parts as axis-aligned bounding boxes; the re-entrance tube is used as the outer wall
of radius ``r_wall`` about the z axis, not as a box). A file with ``meshes`` (``extract_geometry.py
--meshes``) also names an npz of the solids' world-frame triangles: rays are then traced against
the exact shapes (boxes only preselect), and PEN parts (wavelength shifting in the simulation)
are their own class ``pen``, so such a geometry has 10 columns (``Geometry.columns``).

The ray from the vertex along the momentum is traced to the first of: a fibre (a shroud is a
cylinder of fibres; a ray crossing it in a gap between fibres goes on), a crystal, a solid,
the wall. Columns per photon (``COLUMNS``):

- ``los_fibre_near`` / ``los_fibre_other`` / ``los_ge`` / ``los_solid`` (/ ``los_pen`` with
  meshes) / ``los_wall``: one-hot class of the first hit; ``near`` = the shroud whose axis is
  nearest the vertex;
- ``los_distance``: distance to the first hit (m, at most ``MAX_DISTANCE``);
- ``los_fibre_distance``: distance to the first fibre hit (m, ``MAX_DISTANCE`` if none);
- ``los_axis_distance``: distance of the vertex from the nearest string axis (m);
- ``los_axis_cos``: cosine between the horizontal direction and the outward radial vector
  from that axis (0 for a vertical ray or a vertex on the axis).

Approximations: straight rays (no scattering or reflection), solids as bounding boxes (or
their GDML meshes), crystals as plain cylinders, only the parts in the geometry file.

Stores: ``write_store`` computes the columns for every shard of a photon store into a sidecar
``<shard>.<name>.npy`` (float32 [N, 9]) with ``<shard>.<name>.json`` (columns, units,
n_photons, geometry path and sha256, code provenance), read by ``photon_loader`` with
``extra_columns: <name>``.

    python -m legend_optical_map_ml.line_of_sight store STORE --geometry GEOMETRY.json \
        --name los --workers 32

Voxel views: ``write_cache`` computes the columns of the events of event-cache files into
``<event_cache>/line_of_sight/<name>/<shard>.npy`` (float32 [events of the shard, 9], NaN for
files not computed) with ``<shard>.json``; a view with ``phi.line_of_sight`` reads them
(``cached_columns``). Photons that are no cached file (donor photons moved to another voxel)
are traced directly (``parallel_columns``).

    python -m legend_optical_map_ml.line_of_sight cache VIEW_DIR... --geometry GEOMETRY.json \
        --name los --workers 32
"""

import argparse
import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from legend_optical_map_ml.photon_store import load_manifest, shards
from legend_optical_map_ml.provenance import code_block

CLASSES = ("fibre_near", "fibre_other", "ge", "solid", "wall")  # box geometry
MESH_CLASSES = ("fibre_near", "fibre_other", "ge", "solid", "pen", "wall")  # with meshes
PEN_MATERIALS = {"pen"}


def class_columns(classes) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """(column names, units) for the first-hit classes ``classes``."""
    names = (*(f"los_{c}" for c in classes), "los_distance", "los_fibre_distance",
             "los_axis_distance", "los_axis_cos")
    return names, ("1",) * len(classes) + ("m", "m", "m", "1")


COLUMNS, UNITS = class_columns(CLASSES)  # columns of a geometry without meshes
MAX_DISTANCE = 3.0  # m
SHROUD_RADIUS_MAX = 80.0  # mm: fibres within this distance of a string axis form its shroud
CHUNK = 1000  # photons per vectorized step (memory ~ CHUNK x solids)
TASK_PHOTONS = 100_000
PAIRS = 200_000  # ray-triangle pairs per vectorized mesh test (memory ~ 30 doubles each)
EPS = 1e-9  # mm
INF = np.inf


class Geometry:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        raw = self.path.read_bytes()
        self.sha256 = hashlib.sha256(raw).hexdigest()
        g = json.loads(raw)
        if g.get("units", "mm") != "mm":
            raise ValueError(f"{path}: geometry units must be mm")
        fibres = np.asarray(g["fibres"], dtype=float).reshape(-1, 4)
        crystals = g["crystals"]
        if not crystals:
            raise ValueError(f"{path}: no crystals, so no string axes")
        self.crystals = np.array([[c["x"], c["y"], c["z0"], c["z1"], c["r"]] for c in crystals])
        self.axes = np.unique(np.round(self.crystals[:, :2], 3), axis=0)
        self.shrouds = []  # (axis xy, radius, sorted fibre azimuths, half angular width, z range)
        for axis in self.axes:
            d = fibres[:, :2] - axis
            s = np.hypot(d[:, 0], d[:, 1]) < SHROUD_RADIUS_MAX
            if s.any():
                r = float(np.hypot(d[s, 0], d[s, 1]).mean())
                az = np.sort(np.arctan2(d[s, 1], d[s, 0]))
                z = (fibres[s, 2].min(), fibres[s, 3].max())
                self.shrouds.append((axis, r, az, 0.5 / r, z))
        boxes = [s for s in g["solids"] if "reentrance" not in s["name"]]
        tube = [s for s in g["solids"] if "reentrance" in s["name"]]
        self.lo = np.array([s["lo"] for s in boxes], dtype=float).reshape(-1, 3)
        self.hi = np.array([s["hi"] for s in boxes], dtype=float).reshape(-1, 3)
        self.r_wall = (float(min((t["hi"][0] - t["lo"][0]) / 2 for t in tube)) if tube
                       else float(g.get("r_wall", 1000.0)))
        self.meshes = None  # per box: (v0, e1, e2) [T, 3] each, mm
        if "meshes" in g:
            self.meshes, self.pen = self._load_meshes(g, boxes)
        self.classes = MESH_CLASSES if self.meshes is not None else CLASSES
        self.columns, self.units = class_columns(self.classes)
        # Region the file covers (extract_geometry.py): x-y radius about centre, z range (mm).
        self.region = ((np.asarray(g["center"], dtype=float), float(g["radius"]),
                        tuple(g["z_range"])) if "center" in g else None)

    def _load_meshes(self, g, boxes):
        path = self.path.parent / g["meshes"]["file"]
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != g["meshes"]["sha256"]:
            raise ValueError(f"{path} does not match the sha256 recorded in {self.path}")
        with np.load(path) as arrays:
            triangles, offsets = arrays["triangles"].astype(float), arrays["offsets"]
        if len(offsets) != len(g["solids"]) + 1:
            raise ValueError(f"{path}: offsets do not match the solids of {self.path}")
        meshes = []
        for i, s in enumerate(g["solids"]):
            if "reentrance" not in s["name"]:  # the same selection as ``boxes``
                tri = triangles[offsets[i] : offsets[i + 1]]
                meshes.append((tri[:, 0], tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]))
        return meshes, np.array([s.get("material") in PEN_MATERIALS for s in boxes], bool)

    def outside(self, p) -> np.ndarray:
        """Vertices p [M, 3] (mm) outside the region the geometry file covers."""
        if self.region is None:
            return np.zeros(len(p), dtype=bool)
        center, radius, (z0, z1) = self.region
        return (np.hypot(*(p[:, :2] - center).T) > radius) | (p[:, 2] < z0) | (p[:, 2] > z1)

    # -- ray tests (p [M, 3] mm, u [M, 3] unit vectors) ------------------------------------------

    @staticmethod
    def _circle(p, u, axis, r):
        """Ray (xy) vs circle: the two roots t, nan where missed."""
        d = p[:, :2] - axis
        a = (u[:, :2] ** 2).sum(1)
        b = 2 * (d * u[:, :2]).sum(1)
        c = (d**2).sum(1) - r * r
        disc = b * b - 4 * a * c
        with np.errstate(invalid="ignore", divide="ignore"):
            sq = np.sqrt(np.where((disc > 0) & (a > 0), disc, np.nan))
            return (-b - sq) / (2 * a), (-b + sq) / (2 * a)

    def _fibres(self, p, u, near):
        """Distance to the first fibre and whether it belongs to the nearest shroud."""
        best, is_near = np.full(len(p), INF), np.zeros(len(p), bool)
        for index, (axis, r, az, half, (z0, z1)) in enumerate(self.shrouds):
            for t in self._circle(p, u, axis, r):
                t = np.nan_to_num(t, nan=-1.0)
                hit = p + t[:, None] * u
                phi = np.arctan2(hit[:, 1] - axis[1], hit[:, 0] - axis[0])
                i = np.searchsorted(az, phi)
                gap = np.minimum(np.abs(phi - az[(i - 1) % len(az)]),
                                 np.abs(phi - az[i % len(az)]))
                gap = np.minimum(gap, 2 * np.pi - gap)
                ok = (t > 1e-9) & (gap < half) & (hit[:, 2] >= z0) & (hit[:, 2] <= z1)
                better = ok & (t < best)
                best[better] = t[better]
                is_near[better] = near[better] == index
        return best, is_near

    def _crystals(self, p, u):
        best = np.full(len(p), INF)
        for x, y, z0, z1, r in self.crystals:
            t1, _ = self._circle(p, u, np.array([x, y]), r)
            z = p[:, 2] + t1 * u[:, 2]
            side = (t1 > 0) & (z >= z0) & (z <= z1)
            best = np.where(side & (t1 < best), t1, best)
            for zc in (z0, z1):
                with np.errstate(divide="ignore", invalid="ignore"):
                    t = (zc - p[:, 2]) / u[:, 2]
                    q = p[:, :2] + t[:, None] * u[:, :2]
                    cap = (t > 0) & (np.hypot(q[:, 0] - x, q[:, 1] - y) <= r)
                best = np.where(cap & (t < best), t, best)
        return best

    def _boxes(self, p, u):
        """Entry and exit distances [M, S] of each ray through each box (empty: tmax < tmin)."""
        with np.errstate(divide="ignore", invalid="ignore"):
            inv = 1 / u
            t1 = (self.lo[None] - p[:, None]) * inv[:, None]
            t2 = (self.hi[None] - p[:, None]) * inv[:, None]
            # a ray parallel to a slab: inside it -> (-inf, inf), outside -> empty
            low, high = np.fmin(t1, t2), np.fmax(t1, t2)
            beside = (p[:, None] < self.lo[None]) | (p[:, None] > self.hi[None])
            outside = (u[:, None] == 0) & beside
            low = np.where(u[:, None] == 0, -INF, low)
            high = np.where(u[:, None] == 0, np.where(outside, -INF, INF), high)
        return low.max(2), high.min(2)

    def _solids(self, p, u):
        """Distance to the first solid: [M] (boxes), or (other solids, PEN) [M] each (meshes)."""
        if not len(self.lo):
            return np.full(len(p), INF) if self.meshes is None else (np.full(len(p), INF),) * 2
        tmin, tmax = self._boxes(p, u)
        if self.meshes is None:
            return np.where((tmax >= tmin) & (tmin > 0), tmin, INF).min(1)
        # Exact shapes: test the triangles of every box the ray passes through (also from
        # inside the box), nearest boxes first, skipping boxes beyond the best hit so far.
        enter = np.where((tmax >= tmin) & (tmax > 0), np.maximum(tmin, 0.0), INF)
        best, pen = np.full(len(p), INF), np.zeros(len(p), bool)
        candidates = np.flatnonzero(np.isfinite(enter).any(0))
        for s in candidates[np.argsort(np.nanmin(enter[:, candidates], 0))]:
            rays = np.flatnonzero(enter[:, s] < best)
            if not len(rays):
                continue
            t = self._triangles(p[rays], u[rays], *self.meshes[s])
            better = t < best[rays]
            best[rays[better]] = t[better]
            pen[rays[better]] = self.pen[s]
        return np.where(pen, INF, best), np.where(pen, best, INF)

    @staticmethod
    def _triangles(p, u, v0, e1, e2):
        """Nearest hit t > 0 of rays [r, 3] on triangles (Möller-Trumbore), INF if none."""
        out = np.full(len(p), INF)
        if not len(v0):
            return out
        step = max(1, PAIRS // len(v0))
        for a in range(0, len(p), step):
            ps, us = p[a : a + step, None], u[a : a + step, None]  # [r, 1, 3]
            h = np.cross(us, e2)  # [r, T, 3]
            det = (e1 * h).sum(-1)
            with np.errstate(divide="ignore", invalid="ignore"):
                inv = 1.0 / det
                s = ps - v0
                bu = (s * h).sum(-1) * inv
                q = np.cross(s, e1)
                bv = (us * q).sum(-1) * inv
                t = (e2 * q).sum(-1) * inv
                hit = (np.abs(det) > 1e-12) & (bu >= 0) & (bv >= 0) & (bu + bv <= 1) & (t > EPS)
            out[a : a + step] = np.where(hit, t, INF).min(1)
        return out

    def _wall(self, p, u):
        return np.nan_to_num(self._circle(p, u, np.zeros(2), self.r_wall)[1], nan=INF)

    def nearest_axis(self, p):
        """Index of the string axis nearest each vertex (xy), and its distance (mm)."""
        d = np.hypot(p[:, None, 0] - self.axes[None, :, 0], p[:, None, 1] - self.axes[None, :, 1])
        i = d.argmin(1)
        return i, d[np.arange(len(p)), i]

    def trace(self, p, u):
        """Per photon: first-hit class (index into ``classes``), distances to it and to the
        first fibre."""
        out = np.zeros((len(p), 3))
        shroud_of_axis = {tuple(a): i for i, (a, *_) in enumerate(self.shrouds)}
        for s in range(0, len(p), CHUNK):
            ps, us = p[s : s + CHUNK], u[s : s + CHUNK]
            axis, _ = self.nearest_axis(ps)
            near = np.array([shroud_of_axis.get(tuple(self.axes[a]), -1) for a in axis])
            tf, is_near = self._fibres(ps, us, near)
            solids = self._solids(ps, us)
            d = np.stack([np.where(is_near, tf, INF), np.where(is_near, INF, tf),
                          self._crystals(ps, us),
                          *(solids if self.meshes is not None else (solids,)),
                          self._wall(ps, us)], 1)
            cls = d.argmin(1)
            first = d[np.arange(len(cls)), cls]
            wall = self.classes.index("wall")
            cls = np.where(np.isinf(first), wall, cls)  # meets nothing: escapes
            out[s : s + CHUNK] = np.c_[cls, first, tf]
        return out


@lru_cache(maxsize=4)
def load_geometry(path: str) -> Geometry:
    return Geometry(path)


def geometry_of(geometry: Geometry | str | Path) -> Geometry:
    if isinstance(geometry, Geometry):
        return geometry
    return load_geometry(str(Path(geometry).resolve()))


def column_names(geometry: Geometry | str | Path) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """(names, units) of the columns of a geometry file: 9 with boxes, 10 with meshes."""
    g = geometry_of(geometry)
    return g.columns, g.units


def columns(positions, momenta, geometry: Geometry | str | Path) -> np.ndarray:
    """Line-of-sight columns float32 [N, K] (``column_names``) for vertices (m) and momenta
    (any length)."""
    geometry = geometry_of(geometry)
    p = np.asarray(positions, dtype=float) * 1e3
    m = np.asarray(momenta, dtype=float)
    norm = np.linalg.norm(m, axis=1, keepdims=True)
    if np.any(norm == 0):
        raise ValueError("zero momentum has no direction")
    if geometry.outside(p).any():
        raise ValueError(f"vertices outside the region of {geometry.path}")
    u = m / norm
    tr = geometry.trace(p, u)
    axis, rho = geometry.nearest_axis(p)
    radial = p[:, :2] - geometry.axes[axis]
    horizontal = np.hypot(u[:, 0], u[:, 1])
    with np.errstate(invalid="ignore", divide="ignore"):
        cos = (radial * u[:, :2]).sum(1) / (rho * horizontal)
    cos = np.where((rho > 0) & (horizontal > 0), cos, 0.0)
    onehot = np.eye(len(geometry.classes))[tr[:, 0].astype(int)]
    cap = MAX_DISTANCE * 1e3
    return np.column_stack([onehot, np.minimum(tr[:, 1], cap) / 1e3,
                            np.minimum(tr[:, 2], cap) / 1e3, rho / 1e3, cos]).astype(np.float32)


# -- photon store sidecars ---------------------------------------------------------------------


def _chunk(args):
    positions, momenta, geometry_path = args
    return columns(positions, momenta, geometry_path)


def parallel_columns(positions, momenta, geometry_path, workers: int | None = None):
    """``columns`` in ``workers`` spawned processes (default: all CPUs of this process)."""
    workers = workers or len(os.sched_getaffinity(0))
    n = len(positions)
    if workers <= 1 or n <= TASK_PHOTONS:
        return columns(positions, momenta, geometry_path)
    path = str(Path(geometry_path).resolve())
    step = max(CHUNK, -(-n // (4 * workers)))
    tasks = [(positions[a : a + step], momenta[a : a + step], path) for a in range(0, n, step)]
    with ProcessPoolExecutor(min(workers, len(tasks)), mp_context=get_context("spawn")) as pool:
        return np.concatenate(list(pool.map(_chunk, tasks)))


# -- event-cache columns (voxel views) -----------------------------------------------------------


def cache_paths(cache, shard: int, name: str) -> tuple[Path, Path]:
    """Columns [n_events of the shard, K] and metadata of event-cache shard ``shard``."""
    folder = Path(cache.directory) / "line_of_sight" / name
    return folder / f"{cache.shards[shard]}.npy", folder / f"{cache.shards[shard]}.json"


def _cache_task(args):
    directory, rows, geometry_path = args
    from legend_optical_map_ml.event_cache import EventCache

    cache = EventCache(directory)
    events = np.concatenate([cache.events(r) for r in rows])
    try:
        return rows, columns(events[:, :3], events[:, 3:6], geometry_path)
    except ValueError as exc:
        raise ValueError(f"{cache.path(rows[0])} or a following file: {exc}") from exc


def write_cache(cache, rows, geometry_path, name: str = "los", *, workers: int = 1) -> int:
    """Columns of the events of event-cache ``rows`` into ``<cache>/line_of_sight/<name>/``.

    One float32 array per shard (NaN for events not computed); rows already computed with the
    same geometry are kept, a different geometry is an error. Returns the rows computed.
    Arrays are filled in memory and replaced whole (no writable memory maps: not supported on
    every file system, e.g. NERSC CFS).
    """
    geometry_path = Path(geometry_path).resolve()
    geometry = load_geometry(str(geometry_path))
    index = cache.index
    rows = np.unique(np.asarray(rows, dtype=np.int64))
    arrays, todo = {}, []
    for shard in map(int, np.unique(index["shard"][rows])):
        npy, meta_path = cache_paths(cache, shard, name)
        if meta_path.is_file():
            meta = json.loads(meta_path.read_text())
            if meta["geometry_sha256"] != geometry.sha256:
                raise ValueError(f"{npy} holds columns of another geometry ({meta['geometry']})")
            values = np.load(npy, mmap_mode="r")
        else:
            values = None
        for r in rows[index["shard"][rows] == shard]:
            if index["n_events"][r] and (values is None or np.isnan(values[index["first"][r], 0])):
                todo.append(int(r))
                if shard not in arrays:
                    n = len(cache.shard(shard, "events"))
                    arrays[shard] = (np.array(values) if values is not None else
                                     np.full((n, len(geometry.columns)), np.nan,
                                             dtype=np.float32))
        del values
    groups, group, events = [], [], 0
    for r in todo:  # tasks of about TASK_PHOTONS events, whole files
        group.append(r)
        events += int(index["n_events"][r])
        if events >= TASK_PHOTONS:
            groups.append(group)
            group, events = [], 0
    groups += [group] if group else []
    tasks = [(str(cache.directory), g, str(geometry_path)) for g in groups]
    if workers > 1:
        with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
            results = list(pool.map(_cache_task, tasks))
    else:
        results = list(map(_cache_task, tasks))
    for done, values in results:
        offset = 0
        for r in done:
            shard, first, n = (int(index[k][r]) for k in ("shard", "first", "n_events"))
            arrays[shard][first : first + n] = values[offset : offset + n]
            offset += n
    for shard, values in arrays.items():
        npy, meta_path = cache_paths(cache, shard, name)
        npy.parent.mkdir(parents=True, exist_ok=True)
        temporary = npy.with_name(npy.name + ".tmp.npy")
        np.save(temporary, values)
        temporary.replace(npy)
        meta_path.write_text(json.dumps(dict(
            name=name, columns=list(geometry.columns), units=list(geometry.units),
            n_events=len(values),
            shard=cache.shards[shard], geometry=str(geometry_path),
            geometry_sha256=geometry.sha256, max_distance_m=MAX_DISTANCE, code=code_block(),
        ), indent=1))
    return len(todo)


def cached_columns(cache, rows, name: str, geometry_path) -> np.ndarray:
    """Columns float32 [E, K] of the events of event-cache ``rows``, concatenated in order.

    Missing columns or columns of another geometry are errors.
    """
    geometry = load_geometry(str(Path(geometry_path).resolve()))
    sha = geometry.sha256
    index, parts, checked = cache.index, [], {}
    for r in rows:
        shard, first, n = (int(index[k][r]) for k in ("shard", "first", "n_events"))
        if shard not in checked:
            npy, meta_path = cache_paths(cache, shard, name)
            if not meta_path.is_file():
                raise FileNotFoundError(
                    f"No '{name}' line-of-sight columns for {cache.path(r)} in {npy.parent} "
                    "(python -m legend_optical_map_ml.line_of_sight cache ...)")
            if json.loads(meta_path.read_text())["geometry_sha256"] != sha:
                raise ValueError(f"{npy} holds columns of another geometry than {geometry_path}")
            checked[shard] = np.load(npy, mmap_mode="r")
        values = checked[shard][first : first + n]
        if n and np.isnan(values[:, 0]).any():
            raise ValueError(f"No '{name}' line-of-sight columns for {cache.path(r)} "
                             "(python -m legend_optical_map_ml.line_of_sight cache ...)")
        parts.append(values)
    return (np.concatenate(parts) if parts
            else np.empty((0, len(geometry.columns)), np.float32))


def sidecar_paths(store: Path, shard: dict, name: str) -> tuple[Path, Path]:
    records = Path(store) / shard["records"]
    stem = records.with_suffix("")
    return stem.with_name(f"{stem.name}.{name}.npy"), stem.with_name(f"{stem.name}.{name}.json")


def _task(args):
    records_path, start, stop, geometry_path = args
    rec = np.fromfile(records_path, dtype=np.float32, count=7 * (stop - start),
                      offset=28 * start).reshape(-1, 7)
    return start, columns(rec[:, :3], rec[:, 3:6], geometry_path)


def write_store(store: str | Path, geometry_path: str | Path, name: str = "los", *,
                splits=("train", "validation", "test"), workers: int = 1) -> list[Path]:
    """Sidecar columns for every shard of the given splits; returns the written .npy paths."""
    store, geometry_path = Path(store), Path(geometry_path).resolve()
    geometry = load_geometry(str(geometry_path))
    manifest = load_manifest(store)
    written = []
    for split in splits:
        for shard in shards(manifest, split):
            n = shard["n_photons"]
            records = store / shard["records"]
            out = np.empty((n, len(geometry.columns)), dtype=np.float32)
            tasks = [(str(records), a, min(a + TASK_PHOTONS, n), str(geometry_path))
                     for a in range(0, n, TASK_PHOTONS)]
            if workers > 1:
                with ProcessPoolExecutor(workers) as pool:
                    for start, values in pool.map(_task, tasks):
                        out[start : start + len(values)] = values
            else:
                for start, values in map(_task, tasks):
                    out[start : start + len(values)] = values
            npy, meta = sidecar_paths(store, shard, name)
            np.save(npy, out)
            meta.write_text(json.dumps(dict(
                name=name, columns=list(geometry.columns), units=list(geometry.units),
                n_photons=n,
                shard=shard["shard"], split=split, records=shard["records"],
                geometry=str(geometry_path), geometry_sha256=geometry.sha256,
                max_distance_m=MAX_DISTANCE, code=code_block(),
            ), indent=1))
            written.append(npy)
            print(f"{npy}: {n} photons")
    return written


def read_sidecar(store: str | Path, shard: dict, name: str) -> tuple[np.ndarray, dict]:
    """(values float32 [N, K] memory-mapped, metadata) of one shard; checked against the shard."""
    npy, meta_path = sidecar_paths(Path(store), shard, name)
    if not npy.is_file() or not meta_path.is_file():
        raise FileNotFoundError(f"No '{name}' columns for {shard['records']} in {store} "
                                f"(python -m legend_optical_map_ml.line_of_sight store ...)")
    meta = json.loads(meta_path.read_text())
    values = np.load(npy, mmap_mode="r")
    if values.shape != (shard["n_photons"], len(meta["columns"])) or \
            meta["n_photons"] != shard["n_photons"] or meta["records"] != shard["records"]:
        raise ValueError(f"'{name}' columns of {shard['records']} do not match the shard")
    return values, meta


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    s = sub.add_parser("store", help="write sidecar columns for every shard of a photon store")
    s.add_argument("store")
    s.add_argument("--geometry", required=True)
    s.add_argument("--name", default="los")
    s.add_argument("--splits", nargs="+", default=["train", "validation", "test"])
    s.add_argument("--workers", type=int, default=1)
    c = sub.add_parser("cache", help="write columns for the event-cache files of prepared views")
    c.add_argument("views", nargs="+", help="prepared view directories (view.json)")
    c.add_argument("--geometry", required=True)
    c.add_argument("--name", default="los")
    c.add_argument("--workers", type=int, default=1)
    args = parser.parse_args(argv)
    if args.command == "store":
        write_store(args.store, args.geometry, args.name, splits=args.splits,
                    workers=args.workers)
        return
    from legend_optical_map_ml.view import OpticalView

    for directory in args.views:
        view = OpticalView(directory)
        rows = view.cache.locate(view.paths(view.rows), view.rows["sha256"])
        n = write_cache(view.cache, rows, args.geometry, args.name, workers=args.workers)
        print(f"{directory}: {len(rows)} files, {n} computed now")


if __name__ == "__main__":
    main()
