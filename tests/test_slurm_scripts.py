"""Job scripts pass their arguments on unchanged (stub srun, no Slurm needed)."""

import os
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/slurm/train_surrogate.sbatch"


def _run(tmp_path, *args):
    stub = tmp_path / "bin"
    stub.mkdir(exist_ok=True)
    srun = stub / "srun"
    srun.write_text('#!/bin/bash\nprintf "%s\\n" "$@" > "$SRUN_ARGS"\n')
    srun.chmod(0o755)
    record = tmp_path / "args.txt"
    env = {
        **os.environ,
        "PATH": f"{stub}:{os.environ['PATH']}",
        "SLURM_SUBMIT_DIR": str(SCRIPT.parents[2]),
        "SLURM_JOB_ID": "0",
        "RESUM_PYTHON": "/bin/true",
        "SRUN_ARGS": str(record),
    }
    result = subprocess.run(
        ["bash", str(SCRIPT), *args], env=env, capture_output=True, text=True, check=False
    )
    return result, record.read_text().split("\n")[:-1] if record.exists() else None


@pytest.mark.parametrize(
    "args,stage",
    [
        (["c.yaml"], ["train", "c.yaml"]),
        (["c.yaml", "score"], ["score", "c.yaml"]),
        (["c.yaml", "train", "--run-seed", "2"], ["train", "c.yaml", "--run-seed", "2"]),
    ],
)
def test_stage_arguments_reach_the_cli(tmp_path, args, stage):
    result, forwarded = _run(tmp_path, *args)
    assert result.returncode == 0, result.stderr
    assert forwarded == ["--cpu-bind=none", "/bin/true", "-u", "-m", "core.surrogates", *stage]


def test_unknown_stage_is_refused(tmp_path):
    result, forwarded = _run(tmp_path, "c.yaml", "fit")
    assert result.returncode == 2 and forwarded is None


FIELD_SCRIPT = SCRIPT.parent / "train_photon_field.sbatch"


def _checkout(path):
    (path / "core").mkdir(parents=True)
    return path


def _run_field(tmp_path, root=None, installed=None):
    """GPU script with stub srun/module/nvidia-smi; returns (result, PYTHONPATH seen by srun).

    ``installed``: the checkout a fake interpreter reports as RESUM_FLEX's (None: import fails).
    """
    stub = tmp_path / "bin"
    stub.mkdir(exist_ok=True)
    record = tmp_path / "pythonpath.txt"
    stubs = {
        "srun": f'#!/bin/bash\nprintf "%s" "$PYTHONPATH" > "{record}"\n',
        "module": "#!/bin/bash\n",
        "nvidia-smi": "#!/bin/bash\n",
        "fake_python": f"#!/bin/bash\necho {installed}\n" if installed else "#!/bin/bash\nexit 1\n",
    }
    for name, text in stubs.items():
        (stub / name).write_text(text)
        (stub / name).chmod(0o755)
    env = {k: v for k, v in os.environ.items() if k not in ("RESUM_FLEX_ROOT", "PYTHONPATH")}
    env.update(
        PATH=f"{stub}:{os.environ['PATH']}",
        SLURM_SUBMIT_DIR=str(SCRIPT.parents[2]),
        SLURM_JOB_ID="0",
        RESUM_PYTHON=str(stub / "fake_python"),
    )
    if root is not None:
        env["RESUM_FLEX_ROOT"] = str(root)
    result = subprocess.run(
        ["bash", str(FIELD_SCRIPT), "c.yaml"], env=env, capture_output=True, text=True, check=False
    )
    return result, record.read_text().split(":")[0] if record.exists() else None


def test_field_job_takes_resum_flex_root_first(tmp_path):
    root = _checkout(tmp_path / "explicit")
    result, first = _run_field(tmp_path, root=root, installed=_checkout(tmp_path / "installed"))
    assert result.returncode == 0, result.stderr
    assert first == str(root.resolve())


def test_field_job_finds_the_checkout_installed_in_the_environment(tmp_path):
    installed = _checkout(tmp_path / "installed")
    result, first = _run_field(tmp_path, installed=installed)
    assert result.returncode == 0, result.stderr
    assert first == str(installed)


@pytest.mark.parametrize("case", ["no_install", "root_without_core"])
def test_field_job_without_a_checkout_is_refused(tmp_path, case):
    root = tmp_path / "empty" if case == "root_without_core" else None
    if root is not None:
        root.mkdir()
    result, first = _run_field(tmp_path, root=root)
    assert result.returncode == 2 and first is None
    assert "RESUM_FLEX_ROOT" in result.stderr
