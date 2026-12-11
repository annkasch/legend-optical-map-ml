"""CSV manifests split across roles by fractions or counts."""

import csv
import json

import pytest

from legend_optical_map_ml.config import ManifestSource, OpticalDataConfig
from legend_optical_map_ml.pipeline import prepare_optical_data
from tests.test_optical_pipeline import fixture_file

h5py = pytest.importorskip("h5py")


def write_manifest(path, files, tier):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["stp_file", "tier"])
        writer.writeheader()
        for file in files:
            writer.writerow({"stp_file": file.relative_to(path.parent).as_posix(), "tier": tier})
    return path


def config(tmp_path, split, seed=3):
    root = tmp_path / "sims"
    train = [fixture_file(root, "lf", i, (0.05 * i, 0.1, 0.2)) for i in range(4)]
    validation = [fixture_file(root, "hf", 10 + i, (1.0 + 0.05 * i, 0.1, 0.2)) for i in range(10)]
    return OpticalDataConfig.model_validate({
        "source": {"manifests": [
            {"path": write_manifest(tmp_path / "train.csv", train, "lf"), "role": "evt_train"},
            {"path": write_manifest(tmp_path / "val.csv", validation, "hf"), **split},
        ]},
        "output_directory": tmp_path / "prepared",
        "split": {"manifest": tmp_path / "split.json", "seed": seed},
    })


def roles(c):
    files = json.loads(c.split.manifest.read_text())["files"]
    return {r["file"]: r["split"] for r in files}


def test_manifest_rows_split_by_fractions_and_counts(tmp_path):
    c = config(tmp_path, {"fractions": {"rate_validation": 0.5, "rate_test": 0.5}})
    prepare_optical_data(c, workers=1)
    split = roles(c)
    hf = [role for name, role in split.items() if name.startswith("hf/")]
    assert sorted(hf) == ["rate_test"] * 5 + ["rate_validation"] * 5
    assert all(role == "evt_train" for name, role in split.items() if name.startswith("lf/"))
    assert json.loads(c.split.manifest.read_text())["settings"]["seed"] == 3
    # Same seed, same assignment; another seed reshuffles.
    again = config(tmp_path / "b", {"fractions": {"rate_validation": 0.5, "rate_test": 0.5}})
    prepare_optical_data(again, workers=1)
    assert sorted(roles(again).values()) == sorted(split.values())
    counted = config(tmp_path / "c", {"counts": {"rate_validation": 3, "rate_test": "rest"}})
    prepare_optical_data(counted, workers=1)
    hf = [role for name, role in roles(counted).items() if name.startswith("hf/")]
    assert sorted(hf) == ["rate_test"] * 7 + ["rate_validation"] * 3


def test_single_role_manifests_keep_their_settings(tmp_path):
    c = config(tmp_path, {"role": "rate_validation"})
    prepare_optical_data(c, workers=1)
    assert set(roles(c).values()) == {"evt_train", "rate_validation"}
    assert "seed" not in json.loads(c.split.manifest.read_text())["settings"]


def test_excluding_or_adding_a_file_keeps_the_other_roles(tmp_path):
    """Automatic preparation updates the manifest; saved roles of the other files stay."""
    fractions = {"fractions": {"rate_validation": 0.5, "rate_test": 0.5}}
    c = config(tmp_path, fractions)
    prepare_optical_data(c, workers=1)
    before = roles(c)
    hf = sorted(name for name in before if name.startswith("hf/"))
    excluded = c.model_copy(deep=True)
    excluded.source.exclude_files = [hf[0].rsplit("/", 1)[-1]]
    prepare_optical_data(excluded, update_manifest=True, workers=1)
    after = roles(excluded)
    assert hf[0] not in after
    assert after == {name: role for name, role in before.items() if name != hf[0]}
    # A new file joins the most underfilled role; nobody else moves.
    root, csv_path = tmp_path / "sims", tmp_path / "val.csv"
    with csv_path.open() as stream:
        listed = [root.parent / row["stp_file"] for row in csv.DictReader(stream)]
    write_manifest(csv_path, [*listed, fixture_file(root, "hf", 30, (2.0, 0.1, 0.2))], "hf")
    prepare_optical_data(excluded, update_manifest=True, workers=1)
    grown = roles(excluded)
    assert {name: grown[name] for name in after} == after
    (new,) = set(grown) - set(after)
    assert grown[new] == before[hf[0]]  # the role that lost a file is the underfilled one


def test_saved_roles_crossing_one_voxel_fail():
    from types import SimpleNamespace

    import numpy as np

    from legend_optical_map_ml.config import ThetaConfig
    from legend_optical_map_ml.split import _manifest_assignments

    source = ManifestSource(path="v.csv", fractions={"rate_validation": 0.5, "rate_test": 0.5})
    cfg = SimpleNamespace(
        theta=ThetaConfig(), split=SimpleNamespace(seed=0),
        source=SimpleNamespace(manifests=[source]),
    )
    runs = [SimpleNamespace(file=f"hf/{i}", nominal_center=np.zeros(3), role=None, source=0,
                            fidelity="hf") for i in range(2)]  # one position, two files
    saved = {"hf/0": "rate_validation", "hf/1": "rate_test"}
    with pytest.raises(ValueError, match="cross roles"):
        _manifest_assignments(runs, cfg, saved)


def test_manifest_needs_exactly_one_assignment(tmp_path):
    with pytest.raises(ValueError, match="exactly one of role, fractions or counts"):
        ManifestSource(path=tmp_path / "a.csv")
    with pytest.raises(ValueError, match="exactly one of role, fractions or counts"):
        ManifestSource(path=tmp_path / "a.csv", role="rate_test", fractions={"rate_test": 1.0})
    with pytest.raises(ValueError, match="sum to 1"):
        ManifestSource(path=tmp_path / "a.csv", fractions={"rate_test": 0.4})


def test_evt_validation_may_share_positions_with_rate_test():
    from legend_optical_map_ml.config import SHARED_VALIDATION_ROLES

    assert {"evt_validation", "rate_test"} <= set(SHARED_VALIDATION_ROLES)
    assert not {"rate_train", "evt_train"} & set(SHARED_VALIDATION_ROLES)


@pytest.mark.parametrize(
    ("old", "new"),
    [("cnp_train", "evt_train"), ("cnp_validation", "evt_validation"), ("cnp_test", "evt_test"),
     ("gp_train", "rate_train"), ("gp_unlabeled", "rate_unlabeled"),
     ("gp_validation", "rate_validation"), ("gp_test", "rate_test")],
)
def test_old_role_names_are_rejected(old, new):
    """cnp_* → evt_* and gp_* → rate_* (2026-11-19); the old names fail validation."""
    with pytest.raises(ValueError, match=old):
        ManifestSource.model_validate({"path": "voxels.csv", "role": old})
    with pytest.raises(ValueError, match=old):
        ManifestSource.model_validate({"path": "voxels.csv", "fractions": {old: 1.0}})
    assert ManifestSource.model_validate({"path": "v.csv", "role": new})
