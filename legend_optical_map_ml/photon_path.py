"""Photon store sidecars from a rerun of the store's campaign with the remage PhotonPath output.

The rerun (same macros and seeds, plus ``/RMG/Output/ActivateOutputScheme PhotonPath``) holds
the same photons as the store's source files and, per photon, a ``photon_path`` row (remage fork
``photon-path``: ``end_stage`` 0 = UV photon ended, 1 = blue photon lost, 2 = green photon
created in a fibre core). ``write_store`` rebuilds every shard from the rerun files exactly as
``photon_store.convert_task`` does (files in the shard's order, photons in vertex order, the
shard's seeded permutation), checks that the rebuilt records equal the stored ones bit for bit
(vertex, momentum, label), and writes the chosen columns in the shard's photon order::

    <store>/shards/<split>/s000042.<name>.npy    float32 [N, K]
    <store>/shards/<split>/s000042.<name>.json   columns, units, rerun files, code

read by the loader with ``event_source_options.extra_columns`` (``docs/photon-store.md``).

``write_cache`` writes the same columns for the files of an event cache (voxel views), matched
to the rerun file of the same name in the same fidelity folder (``RERUN_RESULTS/hf/<name>``),
vertex and momentum checked bit for bit against the cached events::

    <cache>/photon_path/<name>/<shard>.npy    float32 [n_events of the shard, K] (NaN = not written)
    <cache>/photon_path/<name>/<shard>.json   columns, units, rerun results, code

read by views with ``phi.photon_path`` (``docs/data-config.md``).

Columns (``stage``): ``stage_blue`` = [end_stage == 1], ``stage_green`` = [end_stage == 2]
(one-hot without the UV class, so the stages are not read as an ordered scale).

    python -m legend_optical_map_ml.photon_path store STORE RERUN_RESULTS [--name stage]
    python -m legend_optical_map_ml.photon_path cache VIEW_DIR... --results RERUN_RESULTS \
        [--name stage] [--workers N]
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from legend_optical_map_ml.line_of_sight import sidecar_paths
from legend_optical_map_ml.photon_store import load_manifest, read_photons, shards
from legend_optical_map_ml.provenance import code_block

COLUMNS = ("stage_blue", "stage_green")
UNITS = ("1", "1")


def _stage(h, vertex_ids, path) -> np.ndarray:
    """Columns float32 [n, 2] of an open rerun file, in the order of ``vertex_ids``."""
    if "photon_path" not in h:
        raise ValueError(f"{path}: no photon_path table (rerun without PhotonPath output?)")
    path_ids = h["photon_path/evtid"][:]
    stage = h["photon_path/end_stage"][:]
    if len(np.unique(path_ids)) != len(path_ids) or len(path_ids) != len(vertex_ids) or \
            not np.array_equal(np.sort(path_ids), np.sort(vertex_ids)):
        raise ValueError(f"{path}: photon_path must hold exactly one row per vertex")
    if not np.isin(stage, (0, 1, 2)).all():
        raise ValueError(f"{path}: end_stage outside 0, 1, 2")
    order = np.argsort(path_ids)
    stage = stage[order[np.searchsorted(path_ids, vertex_ids, sorter=order)]]
    return np.column_stack([stage == 1, stage == 2]).astype(np.float32)


def stage_columns(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """(records in vertex order as ``read_photons``, columns float32 [n, 2]) of one rerun file."""
    import h5py

    records, _ = read_photons(path)
    with h5py.File(path, "r") as h:
        values = _stage(h, h["vtx/evtid"][:], path)
    return records, values


def file_columns(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """(events float32 [n, 6] as the event cache stores them, columns float32 [n, 2]).

    Files without optical hits are accepted (as in the event cache).
    """
    import h5py

    from legend_optical_map_ml.reader import read_arrays

    with h5py.File(path, "r") as h:
        a = read_arrays(h, require_hits=False)
        values = _stage(h, a["event_ids"], path)
    events = np.column_stack([a["positions"], a["momenta"]]).astype(np.float32)
    return events, values


def write_store(store: str | Path, results: str | Path, name: str = "stage", *,
                splits=("train", "validation", "test")) -> list[Path]:
    """Sidecar columns for every shard of the given splits; returns the written .npy paths."""
    store, results = Path(store), Path(results).resolve()
    manifest = load_manifest(store)
    seed = manifest["settings"]["seed"]
    written = []
    for split in splits:
        for shard in shards(manifest, split):
            summary = json.loads((store / shard["records"]).with_suffix(".json").read_text())
            parts, values, files = [], [], []
            for f in summary["files"]:
                rerun = results / Path(f["key"]).name
                records, columns = stage_columns(rerun)
                if len(records) != f["n_photons"]:
                    raise ValueError(f"{rerun}: {len(records)} photons, store has {f['n_photons']}")
                parts.append(records)
                values.append(columns)
                files.append(dict(key=f["key"], rerun=str(rerun)))
            records = np.concatenate(parts)
            permutation = np.random.default_rng([seed, shard["shard"]]).permutation(len(records))
            stored = np.fromfile(store / shard["records"], dtype=records.dtype)
            if not np.array_equal(records[permutation].view(np.uint32).reshape(-1, 7),
                                  stored.view(np.uint32).reshape(-1, 7)):
                raise ValueError(f"{shard['records']}: rerun photons differ from the stored ones")
            out = np.concatenate(values)[permutation]
            npy, meta = sidecar_paths(store, shard, name)
            temporary = npy.with_name(npy.name + ".tmp.npy")
            np.save(temporary, out)
            temporary.replace(npy)
            meta.write_text(json.dumps(dict(
                name=name, columns=list(COLUMNS), units=list(UNITS), n_photons=len(out),
                shard=shard["shard"], split=split, records=shard["records"],
                source="photon_path end_stage", results=str(results), files=files,
                code=code_block(),
            ), indent=1))
            written.append(npy)
            print(f"{npy}: {len(out)} photons, blue {out[:, 0].mean():.3f}, "
                  f"green {out[:, 1].mean():.3f}", flush=True)
    return written


# -- event-cache columns (voxel views) -----------------------------------------------------------


def cache_paths(cache, shard: int, name: str) -> tuple[Path, Path]:
    """Columns [n_events of the shard, K] and metadata of event-cache shard ``shard``."""
    folder = Path(cache.directory) / "photon_path" / name
    return folder / f"{cache.shards[shard]}.npy", folder / f"{cache.shards[shard]}.json"


def rerun_path(cache, row: int, results: Path) -> Path:
    """Rerun file of cached file ``row``: same name, same fidelity folder (hf / lf)."""
    original = Path(cache.path(row))
    return Path(results) / original.parent.name / original.name


def _cache_task(args):
    directory, rows, results = args
    from legend_optical_map_ml.event_cache import EventCache

    cache = EventCache(directory)
    out = []
    for r in rows:
        rerun = rerun_path(cache, r, Path(results))
        events, values = file_columns(rerun)
        cached = np.asarray(cache.events(r))
        if events.shape != cached.shape or not np.array_equal(
                events.view(np.uint32), cached.view(np.uint32)):
            raise ValueError(f"{rerun}: photons differ from the cached {cache.path(r)}")
        out.append(values)
    return rows, out


def write_cache(cache, rows, results, name: str = "stage", *, workers: int = 1) -> int:
    """Columns of the events of event-cache ``rows`` into ``<cache>/photon_path/<name>/``.

    One float32 array per shard (NaN for events not written); rows already written from the
    same rerun results are kept, other results are an error. Returns the rows written now.
    """
    results = Path(results).resolve()
    index = cache.index
    rows = np.unique(np.asarray(rows, dtype=np.int64))
    arrays, todo = {}, []
    for shard in map(int, np.unique(index["shard"][rows])):
        npy, meta_path = cache_paths(cache, shard, name)
        values = None
        if meta_path.is_file():
            meta = json.loads(meta_path.read_text())
            if meta["results"] != str(results):
                raise ValueError(f"{npy} holds columns of other rerun results ({meta['results']})")
            values = np.load(npy, mmap_mode="r")
        for r in rows[index["shard"][rows] == shard]:
            if index["n_events"][r] and (values is None or np.isnan(values[index["first"][r], 0])):
                todo.append(int(r))
                if shard not in arrays:
                    n = len(cache.shard(shard, "events"))
                    arrays[shard] = (np.array(values) if values is not None else
                                     np.full((n, len(COLUMNS)), np.nan, dtype=np.float32))
        del values
    groups = [todo[i : i + 50] for i in range(0, len(todo), 50)]
    tasks = [(str(cache.directory), g, str(results)) for g in groups]
    if workers > 1 and len(tasks) > 1:
        with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
            done = list(pool.map(_cache_task, tasks))
    else:
        done = list(map(_cache_task, tasks))
    for group, parts in done:
        for r, values in zip(group, parts, strict=True):
            shard, first, n = (int(index[k][r]) for k in ("shard", "first", "n_events"))
            arrays[shard][first : first + n] = values
    for shard, values in arrays.items():
        npy, meta_path = cache_paths(cache, shard, name)
        npy.parent.mkdir(parents=True, exist_ok=True)
        temporary = npy.with_name(npy.name + ".tmp.npy")
        np.save(temporary, values)
        temporary.replace(npy)
        meta_path.write_text(json.dumps(dict(
            name=name, columns=list(COLUMNS), units=list(UNITS), n_events=len(values),
            shard=cache.shards[shard], source="photon_path end_stage", results=str(results),
            code=code_block(),
        ), indent=1))
    return len(todo)


def cached_columns(cache, rows, name: str) -> np.ndarray:
    """Columns float32 [E, 2] of the events of event-cache ``rows``, concatenated in order.

    Missing columns are an error.
    """
    index, parts, loaded = cache.index, [], {}
    for r in rows:
        shard, first, n = (int(index[k][r]) for k in ("shard", "first", "n_events"))
        if shard not in loaded:
            npy, meta_path = cache_paths(cache, shard, name)
            if not meta_path.is_file():
                raise FileNotFoundError(
                    f"No '{name}' photon_path columns for {cache.path(r)} in {npy.parent} "
                    "(python -m legend_optical_map_ml.photon_path cache ...)")
            loaded[shard] = np.load(npy, mmap_mode="r")
        values = loaded[shard][first : first + n]
        if n and np.isnan(values[:, 0]).any():
            raise ValueError(f"No '{name}' photon_path columns for {cache.path(r)} "
                             "(python -m legend_optical_map_ml.photon_path cache ...)")
        parts.append(values)
    return np.concatenate(parts) if parts else np.empty((0, len(COLUMNS)), np.float32)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    s = sub.add_parser("store", help="write end_stage sidecars for every shard of a photon store")
    s.add_argument("store")
    s.add_argument("results", help="folder of the rerun files (same names as the store's)")
    s.add_argument("--name", default="stage")
    s.add_argument("--splits", nargs="+", default=["train", "validation", "test"])
    c = sub.add_parser("cache", help="write end_stage columns for the event-cache files of views")
    c.add_argument("views", nargs="+", help="prepared view directories (view.json)")
    c.add_argument("--results", required=True,
                   help="folder of the rerun files, with the fidelity folders hf / lf")
    c.add_argument("--name", default="stage")
    c.add_argument("--workers", type=int, default=1)
    args = parser.parse_args(argv)
    if args.command == "store":
        write_store(args.store, args.results, args.name, splits=args.splits)
        return
    from legend_optical_map_ml.view import OpticalView

    for directory in args.views:
        view = OpticalView(directory)
        rows = view.cache.locate(view.paths(view.rows), view.rows["sha256"])
        n = write_cache(view.cache, rows, args.results, args.name, workers=args.workers)
        print(f"{directory}: {len(rows)} files, {n} written now", flush=True)


if __name__ == "__main__":
    main()
