"""Per-photon truth from a repeated-photon campaign: N fixed photons, each simulated R times.

The campaign (genesis-remage ``sample_repeat_box.py``) holds::

    <campaign>/config.json        n_photons N, repeats R, seeds, box
    <campaign>/photons.lh5        table ``photons``: photon_id, xloc/yloc/zloc (mm),
                                  px/py/pz (unit vector), ekin (eV)
    <campaign>/chunks.csv         chunk, first_photon, n_photons, repeats, stp_file
    <campaign>/results/chunk*.stp.lh5
                                  remage output; event e is photon first_photon + e // R

``build`` reads every chunk with ``reader.read_arrays`` and writes one row per photon::

    <out>/photons.npz   photon_id [N] int64; features [N, 6] float32 (x, y, z m, px, py, pz
                        MeV as remage wrote them: the stream records' columns,
                        photon_store.COLUMNS); k [N] int64 (repeats seen by any detector);
                        repeats (R); hits HIT_DTYPE (row = photon index, detector, repeats
                        seen by that detector)
    <out>/summary.json  campaign settings, totals, the code that wrote it

Every event is checked against ``photons.lh5`` (vertex, momentum = direction x energy); a
missing or incomplete chunk, a photon whose repeats differ, or a photon id outside 0..N-1 or
seen twice is an error. k / R is the photon's measured detection probability; the campaign is a
test set (no selection or tuning on it).

Command line::

    python -m legend_optical_map_ml.repeat_photons build CAMPAIGN_DIR OUT_DIR
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from legend_optical_map_ml.event_cache import HIT_DTYPE
from legend_optical_map_ml.photon_store import COLUMNS, UNITS
from legend_optical_map_ml.provenance import code_block
from legend_optical_map_ml.reader import read_arrays

VERSION = 1
RTOL = 1e-6  # remage output vs photons.lh5; both float64 unless single precision was stored


def read_photons_table(path: Path) -> dict:
    """The campaign's photon definitions: vertex (m) and momentum (MeV), float64, by photon id."""
    import h5py

    with h5py.File(path, "r") as h:
        t = h["photons"]
        units = {k: t[k].attrs.get("units") for k in ("xloc", "yloc", "zloc", "ekin")}
        if units != {"xloc": "mm", "yloc": "mm", "zloc": "mm", "ekin": "eV"}:
            raise ValueError(f"{path}: unexpected units {units}")
        ids = t["photon_id"][:]
        pos = np.column_stack([t[f"{a}loc"][:] for a in "xyz"]) * 1e-3
        mom = np.column_stack([t[f"p{a}"][:] for a in "xyz"]) * (t["ekin"][:] * 1e-6)[:, None]
    if not np.array_equal(ids, np.arange(len(ids))):
        raise ValueError(f"{path}: photon_id must be 0..N-1 in order")
    return {"positions": pos, "momenta": mom}


def read_chunk(path: Path, first: int, n_photons: int, repeats: int) -> dict:
    """Vertex, momentum, photon index and hits of one chunk output, checked for completeness."""
    import h5py

    with h5py.File(path, "r") as h:
        a = read_arrays(h, require_hits=False)
    n = n_photons * repeats
    if len(a["event_ids"]) != n or not np.array_equal(np.sort(a["event_ids"]), np.arange(n)):
        raise ValueError(f"{path}: expected events 0..{n - 1}, got {len(a['event_ids'])}")
    order = np.argsort(a["event_ids"])
    return {
        "positions": a["positions"][order],
        "momenta": a["momenta"][order],
        "photon": first + np.arange(n) // repeats,
        "hit_photon": first + a["hit_event_ids"].astype(np.int64) // repeats,
        "hit_event": a["hit_event_ids"].astype(np.int64),
        "detector": a["detector_ids"].astype(np.int64),
    }


def build(campaign: str | Path, out: str | Path) -> dict:
    """Write ``photons.npz`` and ``summary.json`` for one campaign; returns the summary."""
    campaign, out = Path(campaign), Path(out)
    config = json.loads((campaign / "config.json").read_text())
    n, r = int(config["n_photons"]), int(config["repeats"])
    truth = read_photons_table(campaign / "photons.lh5")
    if len(truth["positions"]) != n:
        raise ValueError(f"photons.lh5 holds {len(truth['positions'])} photons, config {n}")
    with open(campaign / "chunks.csv", newline="") as f:
        chunks = list(csv.DictReader(f))

    seen = np.zeros(n, dtype=np.int64)
    features = np.zeros((n, 6), dtype=np.float64)
    k = np.zeros(n, dtype=np.int64)
    hit_rows, hit_det, hit_events = [], [], []
    for row in chunks:
        first, count = int(row["first_photon"]), int(row["n_photons"])
        if int(row["repeats"]) != r:
            raise ValueError(f"chunk {row['chunk']}: repeats {row['repeats']} != {r}")
        if first < 0 or first + count > n:
            raise ValueError(
                f"chunk {row['chunk']}: photons {first}..{first + count - 1} outside 0..{n - 1}"
            )
        path = campaign / row["stp_file"]
        if not path.is_file():
            raise FileNotFoundError(f"chunk {row['chunk']}: missing output {path}")
        c = read_chunk(path, first, count, r)
        for col, key in ((0, "positions"), (3, "momenta")):
            expected = truth[key][c["photon"]]
            off = np.abs(c[key] - expected) > RTOL * np.abs(expected).max(axis=1, keepdims=True)
            if off.any():
                bad = int(c["photon"][np.flatnonzero(off.any(axis=1))[0]])
                raise ValueError(f"{path}: {key} of photon {bad} differ from photons.lh5")
            # repeats of one photon are bit-identical; keep remage's values as the features
            if np.any(c[key].reshape(count, r, 3) != c[key][::r][:, None, :]):
                raise ValueError(f"{path}: the repeats of a photon differ in {key}")
            features[first : first + count, col : col + 3] = c[key][::r]
        np.add.at(seen, c["photon"], 1)
        # any-channel: an event counts once however many detectors saw it
        events = np.unique(c["hit_event"])
        np.add.at(k, first + events // r, 1)
        hit_rows.append(c["hit_photon"])
        hit_det.append(c["detector"])
        hit_events.append(c["hit_event"] + first * r)
    if not np.all(seen == r):
        bad = np.flatnonzero(seen != r)
        raise ValueError(f"{len(bad)} photons not simulated exactly {r} times (first: {bad[0]})")

    # per detector: repeats in which that detector saw the photon (several steps count once)
    rows, det, ev = (
        np.concatenate(x) if x else np.zeros(0, np.int64) for x in (hit_rows, hit_det, hit_events)
    )
    pairs = np.unique(np.column_stack([ev, rows, det]), axis=0)[:, 1:]
    per_det, counts = np.unique(pairs, axis=0, return_counts=True)
    hits = np.empty(len(per_det), dtype=HIT_DTYPE)
    if len(per_det):
        hits["row"], hits["detector"], hits["hits"] = per_det[:, 0], per_det[:, 1], counts

    out.mkdir(parents=True, exist_ok=True)
    np.savez(
        out / "photons.npz",
        photon_id=np.arange(n, dtype=np.int64),
        features=features.astype(np.float32),
        k=k,
        repeats=np.int64(r),
        hits=hits,
    )
    summary = {
        "version": VERSION,
        "campaign": str(campaign.resolve()),
        "columns": list(COLUMNS),
        "units": list(UNITS),
        "n_photons": n,
        "repeats": r,
        "events": n * r,
        "hits_any_channel": int(k.sum()),
        "mean_p": float(k.sum() / (n * r)),
        "photons_without_hit": int((k == 0).sum()),
        "campaign_config": {
            key: config.get(key)
            for key in (
                "sampling_algorithm",
                "xrange",
                "yrange",
                "zrange",
                "sim_seed",
                "draw_seed",
                "gdml",
            )
        },
        "code": code_block(),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    b = commands.add_parser("build")
    b.add_argument("campaign")
    b.add_argument("out")
    args = parser.parse_args(argv)
    summary = build(args.campaign, args.out)
    print(json.dumps({k: v for k, v in summary.items() if k != "code"}, indent=1))


if __name__ == "__main__":
    main()
