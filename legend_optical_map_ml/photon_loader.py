"""Training-time reading and shuffling of a photon store (photon_store.py).

Batches are float32 tensors [M, 7]: x, y, z (m), px, py, pz (MeV) and the label bits
(``labels(batch)``). Normalization is left to the consumer (``normalization()``), so the
data on disk and in transfer stay raw.

Input transform (``transform``, schema ``config.py:StreamTransformConfig``): the same
``cylindrical`` and ``phi`` blocks as a data YAML, e.g. cylindrical vertex and local-frame
momentum. ``batches()`` applies it on the device after the copy (``stream_features_torch``),
``load()`` with the numpy reference (``stream_features``); records become [M, W + 1] with the
label bits still last. ``normalization()`` then comes from the transformed columns of a fixed
sample: the first photons of every train shard (shards are permuted when written), at most
``normalization_photons`` in total.

One pass p (seed ``hash(seed, p)``):

1. every shard is cut into blocks of ``block_photons`` with a random boundary offset per
   shard and pass, so photons are regrouped every pass;
2. all blocks are permuted (streaming) and dealt round-robin to the ranks, or, with
   ``in_memory``, each rank permutes the blocks of the shards it owns;
3. consecutive blocks form a buffer (≈ ``buffer_photons``, so it mixes about
   ``buffer_photons / block_photons`` shards); the buffer is permuted on the target device;
4. the permuted buffers form one stream, cut into batches of ``batch_size``.

Every photon of the rank's blocks appears exactly once per pass (``drop_last=False``).
With several ranks every rank yields the same number of batches (``n_batches``); the few
photons beyond that are skipped in this pass only (block offsets differ every pass).
No global permutation index exists: a pass is a list of blocks.

Reading: background threads read whole blocks with ``os.preadv`` straight into a ring of
host buffers (pinned for CUDA), hint the kernel with ``posix_fadvise``, and the consumer
copies a filled buffer to the device on a side stream, so reading, transfer and training
overlap. ``in_memory`` keeps the rank's shards in RAM after the first read; small blocks
(default 4096 photons) then give an almost complete shuffle every pass without I/O.

A pass is deterministic for a given (seed, pass, rank, world size, device type), so
``batches(start_batch=k)`` resumes after a checkpoint without replaying earlier batches.

Extra columns (``extra_columns``, e.g. ``los`` from ``line_of_sight.py``, ``stage`` from
``photon_path.py``; one name or a list): precomputed per-photon columns in sidecar files next
to each shard (``<shard>.<name>.npy``), several sidecars in the order of the list. They are
appended after the (transformed) record columns, before the label bits, in ``batches()``,
``load()``, ``normalization()`` and ``columns``. In memory the rows are [N, 7 + K] (x, y, z,
px, py, pz, extras, label), so blocks, buffers and permutations stay as without them; needs
``in_memory``. The normalization then comes from the sample (as with a transform), extras
included.
"""

import os
import queue
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from legend_optical_map_ml.config import StreamTransformConfig
from legend_optical_map_ml.features import (
    AffineTransform,
    RunningMoments,
    stream_feature_names,
    stream_features,
    stream_features_torch,
)
from legend_optical_map_ml.line_of_sight import read_sidecar
from legend_optical_map_ml.photon_store import (
    COLUMNS,
    RECORD,
    UNITS,
    load_manifest,
    normalization,
    shards,
)

WIDTH = 7  # float32 values per stored record (raw, before any transform)
NORMALIZATION_PHOTONS = 10**7  # sample of a transform's normalization
STREAM_BLOCK = 2**17  # 131072 photons = 3.7 MB per sequential read
MEMORY_BLOCK = 2**12
BUFFER_PHOTONS = 2**20  # ≈ 29 MB per buffer


def labels(batch):
    """Labels [M] (int32, 1 = detected) of a batch [M, W + 1] (torch or numpy; last column)."""
    column = batch[:, -1]
    if isinstance(batch, np.ndarray):
        return np.ascontiguousarray(column).view(np.int32)
    return column.contiguous().view(_torch().int32)


def _torch():
    import torch

    return torch


@dataclass(frozen=True)
class Block:
    shard: int  # position in PhotonStream.shards
    start: int
    stop: int

    @property
    def size(self) -> int:
        return self.stop - self.start


class PhotonStream:
    def __init__(
        self,
        store: str | Path,
        split: str = "train",
        *,
        seed: int = 0,
        rank: int = 0,
        world_size: int = 1,
        block_photons: int | None = None,
        buffer_photons: int = BUFFER_PHOTONS,
        in_memory: bool = False,
        prefetch: int = 3,
        threads: int = 4,
        transform: dict | None = None,
        normalization_photons: int = NORMALIZATION_PHOTONS,
        extra_columns: str | list[str] | None = None,
    ):
        if not 0 <= rank < world_size:
            raise ValueError("rank must lie in [0, world_size)")
        self.store = Path(store)
        self.manifest = load_manifest(self.store)
        self.split = split
        self.shards = shards(self.manifest, split)
        if not self.shards:
            raise ValueError(f"No {split} shards in {self.store}")
        self.seed, self.rank, self.world_size = seed, rank, world_size
        self.in_memory = in_memory
        self.block_photons = block_photons or (MEMORY_BLOCK if in_memory else STREAM_BLOCK)
        self.buffer_blocks = max(1, buffer_photons // self.block_photons)
        self.prefetch, self.threads = max(1, prefetch), max(1, threads)
        self._memory: dict[int, np.ndarray] = {}
        self._owned = self._owned_shards() if in_memory else range(len(self.shards))
        self.transform = StreamTransformConfig.model_validate(transform) if transform else None
        self.normalization_photons = normalization_photons
        self._normalization: dict[str, dict] = {}
        self.extra_columns = extra_columns
        self._sidecars = [extra_columns] if isinstance(extra_columns, str) else \
            list(extra_columns or [])
        if len(set(self._sidecars)) != len(self._sidecars):
            raise ValueError(f"extra_columns lists a sidecar twice: {self._sidecars}")
        self._extra_names: list[str] = []
        self._extra_units: list[str] = []
        if self._sidecars and not in_memory:
            raise ValueError("extra_columns needs in_memory: true")
        for name in self._sidecars:
            metas = [read_sidecar(self.store, s, name)[1]
                     for s in self.shards + shards(self.manifest, "train")]
            if any(m["columns"] != metas[0]["columns"] for m in metas):
                raise ValueError(f"'{name}' columns differ between shards")
            if len({m.get("geometry_sha256") for m in metas}) > 1:
                raise ValueError(f"'{name}' columns come from different geometries")
            self._extra_names += metas[0]["columns"]
            self._extra_units += metas[0]["units"]
        if len(set(self._extra_names)) != len(self._extra_names):
            raise ValueError(f"extra_columns repeat a column name: {self._extra_names}")
        self.width = WIDTH + len(self._extra_names)  # values per row in memory and buffers

    @property
    def columns(self) -> tuple[list[str], list[str]]:
        """(names, units) of the input columns of a batch (transformed if configured)."""
        if self.transform is None:
            names, units = list(COLUMNS), list(UNITS)
        else:
            names, units = (list(v) for v in stream_feature_names(self.transform))
        return names + list(self._extra_names), units + list(self._extra_units)

    def _with_extras(self, shard: dict, start: int, records: np.ndarray) -> np.ndarray:
        """Raw records [n, 7] -> rows [n, 7 + K]: inputs, the shard's extra columns, label."""
        if not self._sidecars:
            return records
        out = np.empty((len(records), self.width), dtype=np.float32)
        out[:, : WIDTH - 1] = records[:, : WIDTH - 1]
        column = WIDTH - 1
        for name in self._sidecars:
            values, _ = read_sidecar(self.store, shard, name)
            out[:, column : column + values.shape[1]] = values[start : start + len(records)]
            column += values.shape[1]
        out.view(np.uint32)[:, -1] = records.view(np.uint32)[:, WIDTH - 1]
        return out

    def _transformed(self, records: np.ndarray) -> np.ndarray:
        """Rows [N, 7 + K] -> [N, W + 1] (numpy reference); extras and label bits unchanged."""
        if self.transform is None:
            return records
        features = stream_features(records[:, : WIDTH - 1], self.transform)[0]
        out = np.empty((len(records), features.shape[1] + records.shape[1] - WIDTH + 1),
                       dtype=np.float32)
        out[:, : features.shape[1]] = features
        out[:, features.shape[1] :] = records[:, WIDTH - 1 :]  # extras, label (bits as float32)
        return out

    def _transformed_torch(self, data):
        """``_transformed`` on the device: torch features, label column copied bit-exact."""
        if self.transform is None:
            return data
        torch = _torch()
        return torch.cat([stream_features_torch(data, self.transform), data[:, WIDTH - 1 :]], 1)
        # data[:, WIDTH - 1:] = extra columns (if any) and the label bits

    # -- sizes and metadata ---------------------------------------------------------------------

    @property
    def n_photons(self) -> int:
        """Photons of the split (all ranks)."""
        return sum(s["n_photons"] for s in self.shards)

    @property
    def n_detected(self) -> int:
        """Detected photons of the split (all ranks)."""
        return sum(s["n_detected"] for s in self.shards)

    # RESUM_FLEX EventSource protocol (core.event_stream): events = photons, positive = detected.
    @property
    def n_events(self) -> int:
        return self.n_photons

    @property
    def n_positive(self) -> int:
        return self.n_detected

    def normalization(self, method: str = "standard") -> dict:
        """Normalization from the store's train shards (identical for every split).

        Raw columns: exact, from the merged shard moments. With a transform: from the
        transformed columns of a fixed sample (first photons of every train shard).
        """
        if self.transform is None and not self._sidecars:
            return normalization(self.manifest, method)
        if method not in self._normalization:
            train = shards(self.manifest, "train")
            if not train:
                raise ValueError("No train photons in the store")
            per_shard = -(-self.normalization_photons // len(train))
            moments = RunningMoments()
            for shard in train:
                n = min(per_shard, shard["n_photons"])
                records = np.empty((n, WIDTH), dtype=np.float32)
                self._read_records(self.store / shard["records"], 0, n, records)
                rows = self._with_extras(shard, 0, records)
                moments.add(self._transformed(rows)[:, :-1])
            names, units = self.columns
            self._normalization[method] = dict(
                columns=names,
                units=units,
                split="train",
                n_photons=int(moments.n),
                sample="first photons of every train shard",
                transform=self.transform and self.transform.model_dump(mode="json"),
                extra_columns=self.extra_columns,
                **AffineTransform.from_moments(moments, method).to_dict(),
            )
        return self._normalization[method]

    def _owned_shards(self) -> list[int]:
        """In-memory mode: shards of this rank, balanced by photons (fixed for all passes)."""
        loads = [0] * self.world_size
        owner = {}
        order = sorted(range(len(self.shards)), key=lambda i: -self.shards[i]["n_photons"])
        for i in order:
            r = int(np.argmin(loads))
            owner[i] = r
            loads[r] += self.shards[i]["n_photons"]
        return [i for i in range(len(self.shards)) if owner[i] == self.rank]

    # -- pass plan ------------------------------------------------------------------------------

    def _rng(self, *words) -> np.random.Generator:
        return np.random.default_rng([self.seed, *words])

    def _blocks(self, pass_index: int, shard_indices) -> list[Block]:
        rng = self._rng(pass_index, 0)
        size = self.block_photons
        blocks = []
        for i in range(len(self.shards)):  # same draws for every rank and shard subset
            n = self.shards[i]["n_photons"]
            offset = int(rng.integers(0, size)) if n > size else 0
            if i not in shard_indices:
                continue
            edges = [0, *range(offset or size, n, size), n]
            pairs = zip(edges[:-1], edges[1:], strict=True)
            blocks.extend(Block(i, a, b) for a, b in pairs if b > a)
        return blocks

    def rank_blocks(self, pass_index: int, rank: int | None = None) -> list[Block]:
        """Blocks of one rank in reading order for one pass."""
        rank = self.rank if rank is None else rank
        if self.in_memory:
            owned = set(self._owned) if rank == self.rank else set(self._owned_of(rank))
            blocks = self._blocks(pass_index, owned)
            order = self._rng(pass_index, 1, rank).permutation(len(blocks))
            return [blocks[i] for i in order]
        blocks = self._blocks(pass_index, set(range(len(self.shards))))
        order = self._rng(pass_index, 1).permutation(len(blocks))
        return [blocks[i] for i in order[rank :: self.world_size]]

    def _owned_of(self, rank: int) -> list[int]:
        saved, self.rank = self.rank, rank
        try:
            return self._owned_shards()
        finally:
            self.rank = saved

    def buffers(self, pass_index: int) -> list[list[Block]]:
        blocks = self.rank_blocks(pass_index)
        k = self.buffer_blocks
        return [blocks[i : i + k] for i in range(0, len(blocks), k)]

    def rank_photons(self, pass_index: int) -> list[int]:
        ranks = range(self.world_size)
        return [sum(b.size for b in self.rank_blocks(pass_index, r)) for r in ranks]

    def n_batches(self, batch_size: int, pass_index: int, *, drop_last: bool = False) -> int:
        """Batches per rank in this pass; equal for all ranks when world_size > 1."""
        photons = self.rank_photons(pass_index)
        if self.world_size > 1 or drop_last:
            return min(photons) // batch_size
        return -(-photons[0] // batch_size)

    # -- reading --------------------------------------------------------------------------------

    def _path(self, shard: int) -> Path:
        return self.store / self.shards[shard]["records"]

    def _load_owned(self, pool: ThreadPoolExecutor) -> None:
        """In-memory mode: read the rank's shards that are not in RAM yet (in parallel)."""
        missing = [i for i in self._owned if i not in self._memory]

        def read(i):
            array = np.empty((self.shards[i]["n_photons"], WIDTH), dtype=np.float32)
            self._read_into(i, 0, len(array), array)
            return i, self._with_extras(self.shards[i], 0, array)

        for i, array in pool.map(read, missing):
            self._memory[i] = array

    def _read_into(self, shard: int, start: int, stop: int, out: np.ndarray) -> None:
        """Read records [start, stop) of a shard into ``out`` [stop - start, 7] float32."""
        self._read_records(self._path(shard), start, stop, out)

    @staticmethod
    def _read_records(path: Path, start: int, stop: int, out: np.ndarray) -> None:
        """Read records [start, stop) of the shard file ``path`` into ``out`` float32."""
        size = RECORD.itemsize
        view = memoryview(out.reshape(-1).view(np.uint8))
        fd = os.open(path, os.O_RDONLY)
        try:
            offset, done = start * size, 0
            total = (stop - start) * size
            if hasattr(os, "posix_fadvise"):
                os.posix_fadvise(fd, offset, total, os.POSIX_FADV_SEQUENTIAL)
            while done < total:
                count = os.preadv(fd, [view[done:total]], offset + done)
                if count <= 0:
                    raise OSError(f"Short read in {path}")
                done += count
        finally:
            os.close(fd)

    def _fill(self, blocks: list[Block], out: np.ndarray, pool: ThreadPoolExecutor) -> int:
        """Read a buffer's blocks into ``out`` in order; returns the number of photons."""
        jobs, position = [], 0
        for block in blocks:
            target = out[position : position + block.size]
            if self.in_memory:
                source = self._memory[block.shard][block.start : block.stop]
                jobs.append(pool.submit(np.copyto, target, source))
            else:
                jobs.append(
                    pool.submit(self._read_into, block.shard, block.start, block.stop, target)
                )
            position += block.size
        for job in jobs:
            job.result()
        return position

    def load(self) -> np.ndarray:
        """All photons of the split as float32 [N, W + 1] in shard order (e.g. validation)."""
        out = np.empty((self.n_photons, self.width), dtype=np.float32)
        position = 0
        for i, shard in enumerate(self.shards):
            n = shard["n_photons"]
            records = np.empty((n, WIDTH), dtype=np.float32)
            self._read_into(i, 0, n, records)
            out[position : position + n] = self._with_extras(shard, 0, records)
            position += n
        return self._transformed(out)

    # -- batches --------------------------------------------------------------------------------

    def batches(
        self,
        batch_size: int,
        pass_index: int = 0,
        *,
        start_batch: int = 0,
        drop_last: bool = False,
        device="cpu",
    ):
        """Yield batches [batch_size, W + 1] float32 on ``device`` for one pass of this rank."""
        torch = _torch()
        device = torch.device(device)
        cuda = device.type == "cuda"
        limit = self.n_batches(batch_size, pass_index, drop_last=drop_last)
        if start_batch >= limit:
            return
        plan = self.buffers(pass_index)
        # Skip whole buffers before the resume point without reading them.
        skip = start_batch * batch_size
        first = 0
        while first < len(plan) and skip >= sum(b.size for b in plan[first]):
            skip -= sum(b.size for b in plan[first])
            first += 1
        capacity = max(sum(b.size for b in buffer) for buffer in plan)
        slots = queue.Queue()
        for _ in range(self.prefetch + 1):
            host = torch.empty((capacity, self.width), dtype=torch.float32, pin_memory=cuda)
            slots.put(host)
        ready = queue.Queue(maxsize=self.prefetch)
        stop = threading.Event()

        def produce():
            try:
                with ThreadPoolExecutor(self.threads) as pool:
                    if self.in_memory:
                        self._load_owned(pool)
                    for index in range(first, len(plan)):
                        host = slots.get()
                        if stop.is_set():
                            return
                        n = self._fill(plan[index], host.numpy(), pool)
                        ready.put((index, host, n))
                ready.put(None)
            except BaseException as exc:  # surfaced in the consumer
                ready.put(exc)

        thread = threading.Thread(target=produce, daemon=True)
        thread.start()
        copy_stream = torch.cuda.Stream(device) if cuda else None
        pending, emitted = None, start_batch
        in_flight = []  # (event, host) of copies not yet known to be complete
        try:
            while emitted < limit:
                item = ready.get()
                if item is None:
                    break
                if isinstance(item, BaseException):
                    raise item
                index, host, n = item
                if cuda:
                    with torch.cuda.stream(copy_stream):
                        data = host[:n].to(device, non_blocking=True)
                        event = torch.cuda.Event()
                        event.record(copy_stream)
                    torch.cuda.current_stream(device).wait_event(event)
                    in_flight.append((event, host))
                    generator = torch.Generator(device=device)
                else:
                    data = host[:n].clone()
                    slots.put(host)
                    generator = torch.Generator()
                generator.manual_seed(_buffer_seed(self.seed, pass_index, self.rank, index))
                data = data[torch.randperm(n, generator=generator, device=device)]
                if index == first and skip:
                    data = data[skip:]
                data = self._transformed_torch(data)
                pending = data if pending is None else torch.cat([pending, data])
                while len(pending) >= batch_size and emitted < limit:
                    yield pending[:batch_size]
                    pending = pending[batch_size:]
                    emitted += 1
                while in_flight and in_flight[0][0].query():
                    slots.put(in_flight.pop(0)[1])
                if cuda and len(in_flight) > self.prefetch:
                    event, host = in_flight.pop(0)
                    event.synchronize()
                    slots.put(host)
            if pending is not None and len(pending) and emitted < limit:
                yield pending
        finally:
            stop.set()
            for event, host in in_flight:
                event.synchronize()
                slots.put(host)
            slots.put(None)
            while thread.is_alive():
                try:
                    ready.get(timeout=0.1)
                except queue.Empty:
                    pass
                slots.put(None)
            thread.join()


def _buffer_seed(seed: int, pass_index: int, rank: int, index: int) -> int:
    """63-bit seed of one buffer's permutation."""
    state = np.random.SeedSequence([seed, pass_index, 2, rank, index]).generate_state(1, np.uint64)
    return int(state[0]) >> 1
