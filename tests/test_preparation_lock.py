"""Concurrent jobs on a stale view prepare it once (pipeline.preparation_lock)."""

import json
import multiprocessing
import os
import threading
import time

import pytest

from legend_optical_map_ml import pipeline
from legend_optical_map_ml.pipeline import LOCK_NAME, ensure_prepared_optical_data
from legend_optical_map_ml.view import OpticalView
from tests.test_optical_pipeline import dataset

FAST = dict(heartbeat=0.05, stale_after=0.5, poll=0.02)


@pytest.fixture
def fast_lock(monkeypatch):
    monkeypatch.setattr(pipeline, "LOCK_TIMES", FAST)


def test_lock_excludes_a_second_holder_until_released(tmp_path, fast_lock, capsys):
    order = []

    def second():
        with pipeline.preparation_lock(tmp_path):
            order.append("second")

    with pipeline.preparation_lock(tmp_path) as lock:
        owner = json.loads((lock / "owner.json").read_text())
        assert owner["pid"] == os.getpid()
        thread = threading.Thread(target=second)
        thread.start()
        time.sleep(1.0)  # longer than stale_after: the heartbeat keeps the lock alive
        order.append("first")
    thread.join(5)
    assert order == ["first", "second"] and not (tmp_path / LOCK_NAME).exists()
    assert "Waiting for the preparation of" in capsys.readouterr().out


def test_lock_of_a_killed_job_is_taken_over(tmp_path, fast_lock, capsys):
    dead = tmp_path / LOCK_NAME
    dead.mkdir()  # left behind, no heartbeat
    old = time.time() - 10
    os.utime(dead, (old, old))
    with pipeline.preparation_lock(tmp_path):
        assert (tmp_path / LOCK_NAME / "owner.json").is_file()
    assert "Took over" in capsys.readouterr().out
    assert not list(tmp_path.glob(f"{LOCK_NAME}*"))


def _prepare(config, ready):
    ready.wait()
    ensure_prepared_optical_data(config)


def test_concurrent_jobs_on_a_stale_view_prepare_once(tmp_path, fast_lock, monkeypatch):
    c = dataset(tmp_path, number=6)
    calls = tmp_path / "calls.txt"
    original = pipeline.prepare_optical_data

    def counted(*args, **kwargs):
        with calls.open("a") as stream:
            stream.write(f"{os.getpid()}\n")
        time.sleep(0.3)  # the other job checks meanwhile
        return original(*args, **kwargs)

    monkeypatch.setattr(pipeline, "prepare_optical_data", counted)
    context = multiprocessing.get_context("fork")  # children inherit the patches
    ready = context.Event()
    jobs = [context.Process(target=_prepare, args=(c, ready)) for _ in range(3)]
    for job in jobs:
        job.start()
    ready.set()
    for job in jobs:
        job.join(60)
    assert [job.exitcode for job in jobs] == [0, 0, 0]
    assert len(calls.read_text().splitlines()) == 1
    assert len(OpticalView(c.output_directory).select("train", "lf"))
    assert not (c.output_directory / LOCK_NAME).exists()
