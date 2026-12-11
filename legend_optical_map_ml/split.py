"""Stable group-aware splits, independent of feature construction and outcomes."""

import hashlib
import json
from pathlib import Path

import numpy as np

from legend_optical_map_ml.config import (
    RATE_TRAINING_ROLES,
    ROLES,
    SHARED_VALIDATION_ROLES,
    OpticalDataConfig,
    RoleSource,
)
from legend_optical_map_ml.features import center

SPLITS = ("train", "validation", "test")
FIDELITIES = ("lf", "hf")
TOLERANCE = 1e-6


def voxel_groups(runs, config):
    parent = list(range(len(runs)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i, j):
        parent[find(j)] = find(i)

    nominal = {}
    for i, r in enumerate(runs):
        key = tuple(r.nominal_center)
        if key in nominal:
            union(i, nominal[key])
        nominal[key] = i
    if config.theta.coordinates == "cylindrical" and not config.theta.cylindrical.include_azimuth:
        coords = np.array([[np.hypot(*center(r, config)[:2]), center(r, config)[2]] for r in runs])
        for i in range(len(runs)):
            for j in range(i):
                if np.all(np.abs(coords[i] - coords[j]) <= TOLERANCE):
                    union(i, j)
    groups = {}
    for i, run in enumerate(runs):
        groups.setdefault(find(i), []).append(run)
    return sorted(groups.values(), key=lambda rs: min(r.file for r in rs))


def integer_targets(n, fractions):
    raw = n * np.asarray(fractions)
    targets = np.floor(raw).astype(int)
    order = np.argsort(-(raw - targets), kind="stable")
    targets[order[: n - int(targets.sum())]] += 1
    return targets


def partition_names(config: OpticalDataConfig) -> tuple[str, ...]:
    """Prepared partitions: LF roles for role sources, otherwise train/validation/test."""
    return ROLES if config.source.sources or config.source.manifests else SPLITS


def training_partition(config: OpticalDataConfig) -> str:
    """The partition normalization is fitted on."""
    return "evt_train" if config.source.sources or config.source.manifests else "train"


def role_targets(n: int, source: RoleSource) -> np.ndarray:
    """Per-role file counts [len(ROLES)] for a folder holding n files."""
    if source.fractions is not None:
        return integer_targets(n, [source.fractions.get(role, 0.0) for role in ROLES])
    fixed = {k: v for k, v in source.counts.items() if v != "rest"}
    left = n - sum(fixed.values())
    if left < 0 or (left and "rest" not in source.counts.values()):
        raise ValueError(
            f"{source.path}: counts {source.counts} do not match its {n} files"
        )
    return np.array([fixed.get(role, left if source.counts.get(role) == "rest" else 0)
                     for role in ROLES])


def assign_roles(runs, config: OpticalDataConfig, *, update=False):
    """Split each role source's LF voxels by its own fractions or counts.

    Voxel groups never cross roles. Groups are formed per folder; a position shared by two
    folders must end up in the same role (or an allowed pair, see _check_shared_positions).
    Assignments of unchanged files are kept while the split settings stay the same.
    """
    path = config.split.manifest
    sources = config.source.sources
    settings = {
        "sources": [s.model_dump(mode="json", exclude_none=True) for s in sources],
        "seed": config.split.seed,
    }
    previous = {}
    if path.exists():
        old = json.loads(path.read_text())
        if old.get("version") != 1:
            raise ValueError("Unsupported split manifest version")
        current = {r.file: r for r in runs}
        changed = old["settings"] != settings or {r["file"] for r in old["files"]} != set(
            current
        ) or any(
            current[r["file"]].fingerprint != r["fingerprint"]
            for r in old["files"] if r["file"] in current
        )
        if changed and not update:
            raise ValueError("Sources or split settings changed; use explicit manifest update")
        if old["settings"] == settings:
            previous = {r["file"]: r["split"] for r in old["files"]}
    # Voxels are grouped per folder; positions shared across folders are checked below.
    groups = [
        group
        for index in range(len(sources))
        for group in voxel_groups([r for r in runs if r.source == index], config)
    ]
    assignments, records = {}, []
    targets = np.zeros((len(sources), len(ROLES)), dtype=int)
    counts = np.zeros_like(targets)
    pending = {i: [] for i in range(len(sources))}
    for group in groups:
        index = group[0].source
        locked = {previous[r.file] for r in group if r.file in previous}
        if len(locked) > 1:
            raise ValueError("Equivalent voxel inputs cross roles; use a new manifest")
        if locked:
            role = locked.pop()
            counts[index, ROLES.index(role)] += len(group)
            assignments.update({r.file: role for r in group})
        else:
            pending[index].append(group)
    for index, source in enumerate(sources):
        n = sum(r.source == index for r in runs)
        targets[index] = role_targets(n, source)
        stream = np.random.default_rng(np.random.SeedSequence([config.split.seed, index]))
        for i in stream.permutation(len(pending[index])):
            group = pending[index][i]
            # Most underfilled role first; zero-target roles never receive files.
            deficit = np.where(targets[index] > 0, targets[index] - counts[index], -np.inf)
            k = int(np.argmax(deficit))
            counts[index, k] += len(group)
            assignments.update({r.file: ROLES[k] for r in group})
    _check_shared_positions(runs, assignments, config)
    for group in groups:
        identities = sorted(set(tuple(r.nominal_center.tolist()) for r in group))
        group_id = hashlib.sha256(json.dumps(identities).encode()).hexdigest()[:16]
        records.extend(
            {
                "file": r.file,
                "fidelity": r.fidelity,
                "source": str(sources[r.source].path),
                "group_id": group_id,
                "nominal_center": r.nominal_center.tolist(),
                "fingerprint": r.fingerprint,
                "split": assignments[r.file],
            }
            for r in group
        )
    payload = {
        "version": 1,
        "settings": settings,
        "files": sorted(records, key=lambda r: r["file"]),
        "targets": targets.tolist(),
        "actual_counts": counts.tolist(),
        "split_order": list(ROLES),
        "overlapping_groups": 0,
    }
    return assignments, payload


def assign_manifest_roles(runs, config: OpticalDataConfig, *, update=False):
    """Use each file-list manifest's role directly, or split its rows by fractions/counts.

    Split manifests divide their voxel groups seeded by ``split.seed`` (one stream per
    manifest), filling the most underfilled role first, as for role sources. While the
    settings stay the same, files of the saved manifest keep their role; only new files are
    assigned, so excluding or adding a file never moves other voxels between roles.
    """
    settings = {
        "manifests": [m.model_dump(mode="json") for m in config.source.manifests],
    }
    if any(m.role is None for m in config.source.manifests):
        settings["seed"] = config.split.seed
    path = config.split.manifest
    previous, old = {}, None
    if path.exists():
        old = json.loads(path.read_text())
        if old.get("version") != 1:
            raise ValueError("Unsupported split manifest version")
        previous = {r["file"]: r for r in old["files"]}
    saved = (
        {name: r["split"] for name, r in previous.items()}
        if old is not None and old["settings"] == settings
        else {}
    )
    assignments = _manifest_assignments(runs, config, saved)
    if old is not None:
        current = {r.file: r for r in runs}
        changed = old["settings"] != settings or set(previous) != set(current) or any(
            previous[name]["fingerprint"] != run.fingerprint
            or previous[name]["split"] != assignments[name]
            or previous[name]["nominal_center"] != run.nominal_center.tolist()
            for name, run in current.items()
            if name in previous
        )
        if changed and not update:
            raise ValueError("File-list manifests changed; use explicit manifest update")

    _check_shared_positions(runs, assignments, config)

    counts = np.zeros((len(ROLES), len(FIDELITIES)), dtype=int)
    for run in runs:
        counts[ROLES.index(assignments[run.file]), FIDELITIES.index(run.fidelity)] += 1
    records = []
    for group in voxel_groups(runs, config):
        identities = sorted(set(tuple(r.nominal_center.tolist()) for r in group))
        group_id = hashlib.sha256(json.dumps(identities).encode()).hexdigest()[:16]
        records.extend(
            {
                "file": run.file,
                "fidelity": run.fidelity,
                "source": str(config.source.manifests[run.source].path),
                "group_id": group_id,
                "nominal_center": run.nominal_center.tolist(),
                "fingerprint": run.fingerprint,
                "split": assignments[run.file],
            }
            for run in group
        )
    payload = {
        "version": 1,
        "settings": settings,
        "files": sorted(records, key=lambda r: r["file"]),
        "targets": counts.tolist(),
        "actual_counts": counts.tolist(),
        "split_order": list(ROLES),
        "fidelity_order": list(FIDELITIES),
        "overlapping_groups": sum(len(g) > 1 for g in voxel_groups(runs, config)),
    }
    return assignments, payload


def _manifest_assignments(runs, config, saved=None):
    """Role per file: the manifest's role, or a seeded split of a fractions/counts manifest.

    saved: {file: role} of an earlier assignment with the same settings; a voxel group holding
    such a file keeps that role, the other groups fill the most underfilled role.
    """
    saved = saved or {}
    assignments, pending = {}, {}
    for run in runs:
        if run.role is None:
            pending.setdefault(run.source, []).append(run)
        elif run.role not in ROLES:
            raise ValueError(f"{run.file}: manifest does not assign a valid role")
        else:
            assignments[run.file] = run.role
    for index, members in sorted(pending.items()):
        groups = voxel_groups(members, config)
        targets = role_targets(len(members), config.source.manifests[index])
        filled = np.zeros(len(ROLES), dtype=int)
        new = []
        for group in groups:
            locked = {saved[r.file] for r in group if r.file in saved}
            if len(locked) > 1:
                raise ValueError("Equivalent voxel inputs cross roles; use a new manifest")
            if locked:
                role = locked.pop()
                filled[ROLES.index(role)] += len(group)
                assignments.update({r.file: role for r in group})
            else:
                new.append(group)
        groups = new
        stream = np.random.default_rng(np.random.SeedSequence([config.split.seed, index]))
        for i in stream.permutation(len(groups)):
            # Most underfilled role first; zero-target roles never receive files.
            k = int(np.argmax(np.where(targets > 0, targets - filled, -np.inf)))
            filled[k] += len(groups[i])
            assignments.update({r.file: ROLES[k] for r in groups[i]})
    return assignments


def _check_shared_positions(runs, assignments, config):
    """Reject cross-role overlap except nested GP inputs and held-out validation pairs."""
    for group in voxel_groups(runs, config):
        shared = {assignments[r.file] for r in group}
        allowed = (set(RATE_TRAINING_ROLES), set(SHARED_VALIDATION_ROLES))
        if len(shared) > 1 and not any(shared <= roles for roles in allowed):
            names = ", ".join(sorted(r.file for r in group))
            raise ValueError(
                f"Voxel position shared by roles {sorted(shared)} ({names}); allowed pairs are "
                f"{RATE_TRAINING_ROLES} and {SHARED_VALIDATION_ROLES}"
            )


def assign_splits(runs, config: OpticalDataConfig, *, update=False):
    """Update preserves assignments of surviving files; conflicting groups fail."""
    if config.source.manifests:
        return assign_manifest_roles(runs, config, update=update)
    if config.source.sources:
        return assign_roles(runs, config, update=update)
    path = config.split.manifest
    groups = voxel_groups(runs, config)
    settings = {"fractions": list(config.split.fractions), "seed": config.split.seed}
    previous = {}
    if path.exists():
        old = json.loads(path.read_text())
        if old.get("version") != 1:
            raise ValueError("Unsupported split manifest version")
        previous = {r["file"]: r for r in old["files"]}
        if len(previous) != len(old["files"]):
            raise ValueError("Duplicate files in split manifest")
        if old["settings"] != settings and not update:
            raise ValueError(
                "Split settings changed; use explicit manifest update or a new manifest"
            )
        current = {r.file: r for r in runs}
        changed = set(previous) != set(current) or any(
            previous[name]["fingerprint"] != run.fingerprint
            or previous[name]["fidelity"] != run.fidelity
            or previous[name]["nominal_center"] != run.nominal_center.tolist()
            for name, run in current.items()
            if name in previous
        )
        if changed and not update:
            raise ValueError("Source files changed; use explicit manifest update")
    counts = np.zeros((3, 2), dtype=int)
    targets = np.column_stack(
        [
            integer_targets(sum(r.fidelity == f for r in runs), config.split.fractions)
            for f in FIDELITIES
        ]
    )
    forced = {}
    if config.split.lf_train_only:
        forced.update({r.file: "train" for r in runs if r.fidelity == "lf"})
        targets[:, 0] = [sum(r.fidelity == "lf" for r in runs), 0, 0]
    if config.split.hf_train_count is not None:
        hf = sorted(r.file for r in runs if r.fidelity == "hf")
        n_train = config.split.hf_train_count
        if n_train >= len(hf):
            raise ValueError("hf_train_count must leave at least one HF validation voxel")
        selected = set(np.random.default_rng(config.split.seed).choice(hf, n_train, replace=False))
        forced.update({name: "train" if name in selected else "validation" for name in hf})
        targets[:, 1] = [n_train, len(hf) - n_train, 0]
    assignments, pending = {}, []
    for group in groups:
        locked = {previous[r.file]["split"] for r in group if r.file in previous}
        if not locked.issubset(SPLITS) or len(locked) > 1:
            raise ValueError("Equivalent voxel inputs cross splits; use a new versioned manifest")
        requested = {forced[r.file] for r in group if r.file in forced}
        if len(requested) > 1:
            raise ValueError("Explicit LF/HF split policy conflicts within a voxel group")
        if requested and locked and requested != locked and not update:
            raise ValueError("Explicit split policy changed; use a new manifest or explicit update")
        if requested or locked:
            split = next(iter(requested or locked))
            for r in group:
                assignments[r.file] = split
                counts[SPLITS.index(split), FIDELITIES.index(r.fidelity)] += 1
        else:
            pending.append(group)
    order = np.random.default_rng(config.split.seed).permutation(len(pending))
    for i in order:
        group = pending[i]
        increment = np.array([sum(r.fidelity == f for r in group) for f in FIDELITIES])
        scores = []
        for s in range(3):
            candidate = counts.copy()
            candidate[s] += increment
            scores.append(np.square(candidate - targets).sum())
        s = int(np.argmin(scores))
        counts[s] += increment
        for r in group:
            assignments[r.file] = SPLITS[s]
    records = []
    for group in groups:
        identities = sorted(set(tuple(r.nominal_center.tolist()) for r in group))
        group_id = hashlib.sha256(json.dumps(identities).encode()).hexdigest()[:16]
        for r in group:
            records.append(
                {
                    "file": r.file,
                    "fidelity": r.fidelity,
                    "group_id": group_id,
                    "nominal_center": r.nominal_center.tolist(),
                    "fingerprint": r.fingerprint,
                    "split": assignments[r.file],
                }
            )
    payload = {
        "version": 1,
        "settings": settings,
        "policy": {
            "lf_train_only": config.split.lf_train_only,
            "hf_train_count": config.split.hf_train_count,
        },
        "files": sorted(records, key=lambda r: r["file"]),
        "targets": targets.tolist(),
        "actual_counts": counts.tolist(),
        "split_order": list(SPLITS),
        "fidelity_order": list(FIDELITIES),
        "overlapping_groups": 0,
    }
    return assignments, payload


def save_manifest(path: Path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(payload, indent=2) + "\n")
    temp.replace(path)
