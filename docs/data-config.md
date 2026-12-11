# Data config

A data YAML (`configs/<dataset>/data.yaml`, schema `config.py:OpticalDataConfig`)
describes the raw LH5 inputs and how they become a prepared view. Unknown keys are rejected.
Relative paths resolve from the YAML's directory, not the shell's. Example:
[`configs/voxel_sets_x+365+485_y+315+435_z+297.5+452.5_5mm/data.yaml`](../configs/voxel_sets_x+365+485_y+315+435_z+297.5+452.5_5mm/data.yaml).

| Setting | Meaning |
|---|---|
| `source` | Raw LH5 files and the role of each file (below) |
| `output_directory` | Prepared view; must equal the run config's `data_directory` |
| `cache_directory` | Optional; default `<output_directory parent>/event_cache` |
| `theta` | Voxel position as model input |
| `phi` | Per-event inputs: vertex and momentum representation |
| `target` | Which hit outcome is predicted |
| `split` | `seed` and `manifest` (stored assignment, reused by later preparations) |
| `normalization` | `standard`, `minmax` or `none`, fitted on training roles only |
| `views` | Optional named input representations of the same data (below) |

## Sources and roles

Use exactly one `source` layout:

- `sources`: per folder a role assignment (the usual layout);
- `manifests`: CSV file lists, one role (or `fractions`) per CSV;
- `directories`: lists of folders per fidelity (`lf`, `hf`), split by the global `split` fields;
- `directory`: one root with `lf/` and `hf/` (old form).

Roles: `evt_train`, `evt_validation`, `evt_test` (labeled LF event-model data); `rate_train`
(observed GP data, commonly HF); `rate_unlabeled` (inputs-only LF voxels, no optical hits needed,
see `docs/preparation.md`); `rate_validation`, `rate_test` (held-out GP data). Roles left out get
no files. Until 2026-11-19 the event-model roles were `cnp_train`, `cnp_validation`, `cnp_test`
and the rate roles `gp_train`, `gp_unlabeled`, `gp_validation`, `gp_test`. The old names are
rejected: data views prepared before then are prepared again, and outputs of older runs that
record a partition (inference files, `score_gp_validation_hf/`, benchmark inputs) are not read
under the new names; such runs need `predict` or `score` again to be reused.

```yaml
source:
  sources:
  - path: /data/lf                 # fidelity: lf by default
    fractions: {evt_train: 0.6, evt_validation: 0.1, rate_train: 0.3}   # sum to 1
  - path: /data/lf_batch2
    counts: {evt_train: 5000, evt_validation: 1000, rate_train: rest}   # one role may take rest
  - path: /data/hf
    fidelity: hf
    fractions: {rate_train: 1.0}     # an already split folder is one role at 1.0
  exclude_files: [lf/run00782_....stp.lh5]   # relative to the source folder; bad files only
```

Manifests: each CSV lists files in an `stp_file` column (relative to the CSV). Fidelity comes
from a `tier` column (`lf`/`hf`) or the entry's `fidelity`. `x_mm`, `y_mm`, `z_mm`, if present,
are the exact voxel centre (else parsed from the file name). Assignments are used as given; a
CSV or a raw file may appear only once (don't add `voxels_all.csv` next to its parts).
`fractions` on a manifest splits it seeded, e.g. `{rate_validation: 0.5, rate_test: 0.5}`.
While the settings stay the same, files of the saved `split.manifest` keep their role and only
new files are assigned, so excluding or adding a file moves no other voxel between roles (as
for `sources`).

Splitting keeps whole voxels together and is seeded per folder; with `sources` or `manifests`
the role assignment is the split, so only `split.seed` and `split.manifest` apply. A voxel
position in two roles is an error, except `rate_train` + `rate_unlabeled` (nested multi-fidelity
design) and among `evt_validation`, `rate_validation`, `rate_test` (all held out).

With `directories`, each folder must directly contain `.stp.lh5` files; repeated references
to one physical file load once; the same basename twice per fidelity, or one file in both
fidelities, is rejected. Event counts may differ between voxels (ragged partitions are
zero-padded with per-voxel `event_counts`).

## Features, target, normalization

- `theta.coordinates`: `cartesian` or `cylindrical` (angle encoding, azimuth on/off).
  `center_source: filename` (nominal centre; CSV coordinates override) or `observed_midrange`.
- `theta.model_input: false`: the voxel centre is no network input; batches are
  `EVENT_ONLY` (θ None, one row per voxel as before). θ still groups voxels for the split,
  defines offsets and stays available as design-point metadata (`provider.theta()`,
  `coordinates()`, normalization fitted as usual). Needs phi inputs. For mlp / mlp_bll, the
  field model encoding phi columns (`encoding.columns`) and stream-trained models with
  `dim_theta: null` (`docs/photon-store.md`).
  Their `predict` output carries the provider's θ (voxel centres), so GP stages (binomial
  covariate, MFGP level) use it as for any model.
- `phi.vertex.representation`: `offset` from the centre, absolute, or omitted;
  `phi.momentum.representation`: `components`, direction plus magnitude, or omitted.
- Cylindrical (about the z axis): an absolute vertex becomes (r, azimuth encoding, z) as θ;
  an offset is rotated into the local radial / tangential / z frame at the centre azimuth
  (`dr_local`, `dt_local`, `dz`). `phi.momentum.coordinates: cylindrical` rotates the momentum
  into that frame (`p_r_local`, `p_t_local`, `pz`): at the vertex azimuth for an absolute
  vertex, else at the centre azimuth.
- `theta.cylindrical.rotational_symmetry: n` (default 1) encodes the angle of θ and of an
  absolute vertex as n × azimuth: with the string layout's 6-fold symmetry, n = 6 makes all
  inputs (with local-frame offset and momentum) the same for an event and its copy rotated by
  60°. Moving donor photons of such a view (`transfer_events`) recovers the sector from the
  donor centre; it is exact unless the voxel lies within about two half-diagonals of the axis.
- `theta.cylindrical.angle_weighting: radius` (with `sin_cos`) uses r·sin and r·cos instead of
  sin and cos: continuous on the axis, where the azimuth is undefined (taken as 0; the local
  frame of an event exactly on the axis is then arbitrary).
- `phi.line_of_sight: {name, geometry}` appends the line-of-sight columns (9, or 10 for a
  geometry file with meshes; `docs/line-of-sight.md`, Voxel views) after vertex and momentum;
  needs an absolute vertex.
  They are read from the event cache's `line_of_sight/<name>/` columns, which must exist for
  every file of the view before it is prepared; `geometry` is relative to the data YAML.
- `phi.photon_path: {name}` (default `stage`) appends simulation truth of a PhotonPath rerun
  (`stage_blue`, `stage_green`; `docs/photon-store.md`, Simulation details) after all other
  phi columns. Read from the event cache's `photon_path/<name>/` columns, which must exist for
  every file of the view before it is prepared. Known only for simulated photons: moving donor
  photons (`transfer_events`, score `donors`) and stream transforms refuse it, so such a view is
  scored on its own photons, an upper bound rather than a surrogate for unsimulated voxels.
- `target.kind: any_channel` (an event is positive with a hit in any channel) or
  `single_channel` with `detector_id`.
- `normalization.fit_fidelities` optionally restricts which fidelities enter the statistics.
  Inference checks that the checkpoint's normalization equals the view's.

## Views

The top-level `theta`, `phi` and `normalization` define the view at `output_directory`.
`views` adds named views of the same files, roles and split, each with its own features and
normalization, written to `<output_directory>/views/<name>/`:

```yaml
views:
  absolute:                        # name: lower case, digits, underscores
    phi:
      vertex: {representation: absolute}
```

- A view sets any of `theta`, `phi`, `normalization`; unset ones take the top-level value.
  Source, target, split and cache are shared.
- A view's `theta` must group voxels like the top-level one (same `center_source`, same
  azimuth setting), because the split is assigned once for all views.
- A run picks its view with `data_directory` (`.../data` or `.../data/views/<name>`); the
  run's `experiment.json` records it (`view`).
- Adding a view or changing one rewrites only that view; the others, their provenance and the
  split stay unchanged (`docs/preparation.md`).
