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

Columns (``stage``): ``stage_blue`` = [end_stage == 1], ``stage_green`` = [end_stage == 2]
(one-hot without the UV class, so the stages are not read as an ordered scale).

    python -m legend_optical_map_ml.photon_path store STORE RERUN_RESULTS [--name stage]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from legend_optical_map_ml.line_of_sight import sidecar_paths
from legend_optical_map_ml.photon_store import load_manifest, read_photons, shards
from legend_optical_map_ml.provenance import code_block

COLUMNS = ("stage_blue", "stage_green")
UNITS = ("1", "1")


def stage_columns(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """(records in vertex order as ``read_photons``, columns float32 [n, 2]) of one rerun file."""
    import h5py

    records, _ = read_photons(path)
    with h5py.File(path, "r") as h:
        if "photon_path" not in h:
            raise ValueError(f"{path}: no photon_path table (rerun without PhotonPath output?)")
        vertex_ids = h["vtx/evtid"][:]
        path_ids = h["photon_path/evtid"][:]
        stage = h["photon_path/end_stage"][:]
    if len(np.unique(path_ids)) != len(path_ids) or len(path_ids) != len(vertex_ids) or \
            not np.array_equal(np.sort(path_ids), np.sort(vertex_ids)):
        raise ValueError(f"{path}: photon_path must hold exactly one row per vertex")
    if not np.isin(stage, (0, 1, 2)).all():
        raise ValueError(f"{path}: end_stage outside 0, 1, 2")
    order = np.argsort(path_ids)
    stage = stage[order[np.searchsorted(path_ids, vertex_ids, sorter=order)]]
    values = np.column_stack([stage == 1, stage == 2]).astype(np.float32)
    return records, values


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


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    s = sub.add_parser("store", help="write end_stage sidecars for every shard of a photon store")
    s.add_argument("store")
    s.add_argument("results", help="folder of the rerun files (same names as the store's)")
    s.add_argument("--name", default="stage")
    s.add_argument("--splits", nargs="+", default=["train", "validation", "test"])
    args = parser.parse_args(argv)
    write_store(args.store, args.results, args.name, splits=args.splits)


if __name__ == "__main__":
    main()
