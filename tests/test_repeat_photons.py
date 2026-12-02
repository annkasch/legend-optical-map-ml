"""Per-photon table of a repeated-photon campaign, on a synthetic campaign (3 photons x 4)."""

import csv
import json

import numpy as np
import pytest

from legend_optical_map_ml.repeat_photons import build

h5py = pytest.importorskip("h5py")

R = 4
POS_MM = np.array([[310.0, -5.0, 20.0], [420.5, 30.0, -60.0], [499.0, 99.0, 0.5]])
DIR = np.array([[1.0, 0.0, 0.0], [0.0, 0.6, 0.8], [-0.48, 0.6, 0.64]])
EKIN_EV = np.array([9.5, 9.7, 9.9])
# chunk 1: photons 0, 1; chunk 2: photon 2. (chunk event, detector) per optical step
STEPS = {1: [(1, 3), (1, 4), (1, 4), (5, 3), (6, 4)], 2: [(0, 3), (3, 3)]}


def write_photons(root):
    with h5py.File(root / "photons.lh5", "w") as h:
        t = h.create_group("photons")
        t["photon_id"] = np.arange(3, dtype=np.int64)
        for i, a in enumerate("xyz"):
            t[f"{a}loc"] = POS_MM[:, i]
            t[f"{a}loc"].attrs["units"] = "mm"
            t[f"p{a}"] = DIR[:, i]
        t["ekin"] = EKIN_EV
        t["ekin"].attrs["units"] = "eV"


def write_chunk(root, index, photons, *, shift=0.0):
    """remage output of photons (photon-major, R repeats each); event ids stored reversed."""
    n = len(photons) * R
    pid = np.repeat(photons, R)
    ids = np.arange(n, dtype=np.int32)[::-1]
    path = root / "results" / f"chunk{index:05d}.stp.lh5"
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as h:
        h["number_of_simulated_events"] = n

        def ds(name, values, units=None):
            h[name] = values
            if units:
                h[name].attrs["units"] = units

        ds("vtx/evtid", ids)
        for i, a in enumerate("xyz"):
            ds(f"vtx/{a}loc", POS_MM[pid[ids], i] * 1e-3 + shift, "m")
        ds("vtx/time", np.zeros(n), "ns")
        ds("vtx/n_part", np.ones(n, dtype=np.int32))
        ds("particles/evtid", ids[::-1].copy())
        for i, a in enumerate("xyz"):
            ds(f"particles/p{a}", DIR[pid, i] * EKIN_EV[pid] * 1e-6, "MeV")
        steps = np.array(STEPS[index], dtype=np.int32)
        ds("stp/optical/evtid", steps[:, 0])
        ds("stp/optical/det_uid", steps[:, 1])
        ds("stp/optical/time", np.zeros(len(steps)), "ns")
        ds("stp/optical/wavelength", np.full(len(steps), 128.0), "nm")


def campaign(tmp_path, *, shift=0.0, skip_chunk=None):
    root = tmp_path / "campaign"
    root.mkdir()
    (root / "config.json").write_text(
        json.dumps({"n_photons": 3, "repeats": R, "sampling_algorithm": "test", "sim_seed": 1})
    )
    write_photons(root)
    chunks = [(1, 0, [0, 1]), (2, 2, [2])]
    with open(root / "chunks.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["chunk", "first_photon", "n_photons", "repeats", "stp_file"])
        for k, first, photons in chunks:
            w.writerow([k, first, len(photons), R, f"results/chunk{k:05d}.stp.lh5"])
            if k != skip_chunk:
                write_chunk(root, k, photons, shift=shift if k == 2 else 0.0)
    return root


def test_build_counts_and_features(tmp_path):
    summary = build(campaign(tmp_path), tmp_path / "out")
    data = np.load(tmp_path / "out" / "photons.npz")
    # photon 0: repeats 1 (two steps, two detectors); photon 1: repeats 1, 2 (events 5, 6);
    # photon 2: repeats 0, 3
    assert data["k"].tolist() == [1, 2, 2]
    assert int(data["repeats"]) == R
    per_det = {(int(h["row"]), int(h["detector"])): int(h["hits"]) for h in data["hits"]}
    assert per_det == {(0, 3): 1, (0, 4): 1, (1, 3): 1, (1, 4): 1, (2, 3): 2}
    expected = np.column_stack([POS_MM * 1e-3, DIR * EKIN_EV[:, None] * 1e-6])
    assert data["features"].dtype == np.float32
    np.testing.assert_allclose(data["features"], expected, rtol=1e-6)
    assert summary["hits_any_channel"] == 5 and summary["events"] == 12
    assert summary["mean_p"] == pytest.approx(5 / 12)
    assert json.loads((tmp_path / "out" / "summary.json").read_text())["n_photons"] == 3


def test_wrong_vertex_is_an_error(tmp_path):
    with pytest.raises(ValueError, match="positions of photon 2"):
        build(campaign(tmp_path, shift=1e-3), tmp_path / "out")


def test_missing_chunk_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="missing output"):
        build(campaign(tmp_path, skip_chunk=2), tmp_path / "out")
