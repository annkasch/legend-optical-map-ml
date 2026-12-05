# Line-of-sight inputs

Per-photon inputs from the detector geometry: what the photon's straight ray meets first.
Motivation (box `x+300+500_y-100+100_z-100+100`, repeated-photon truth): the true detection
probability has a bright group (rays that reach a fibre directly) and a dim group (rays that
end in Ge, copper or open LAr); the surrogates on raw position and direction blur the two.
A boosted tree on 1M store photons reached learned fraction 0.11 from raw inputs and 0.74
with these columns (surrogates 0.57).

## Geometry file

`scripts/extract_geometry.py` (needs pyg4ometry, e.g. the genesis-remage pixi environment)
walks the campaign GDML and writes a JSON (mm, world frame = photon frame) of the parts within
a radius of a region:

- `fibres`: TPB fibre coatings `[x, y, z_bottom, z_top]` (vertical, 1 mm); the fibres within
  80 mm of a string axis form that string's shroud (a cylinder with gaps between modules);
- `crystals`: HPGe crystals as vertical cylinders (`x, y, z0, z1, r`); their axes are the
  string axes;
- `solids`: other string and fibre-module parts (copper, ultem, PEN, silica) as axis-aligned
  bounding boxes; the re-entrance tube is the outer wall (cylinder about z), not a box;
- `meshes` (only with `--meshes`): file name and sha256 of `<out stem>.meshes.npz`, the exact
  shapes of the solids as world-frame triangles (`triangles` float32 [T, 3, 3] mm, `offsets`
  [S + 1] per entry of `solids`; the tube has none).

With meshes, rays are traced against the triangles (the boxes only preselect, also when the
vertex lies inside a box) and PEN parts get their own class `pen`: PEN shifts the wavelength in
the simulation, so light that hits it is partly re-emitted. Such a geometry has 10 columns
(`column_names(geometry)`); one without meshes keeps the 9 below, unchanged.

Box campaign: `outputs/repeat_box_x+300+500_y-100+100_z-100+100/geometry_near_box.json`
(`l1000.gdml`, centre (400, 0) mm, radius 700 mm, z ±1500 mm); with meshes
`geometry_near_box_mesh.json` + `geometry_near_box_mesh.meshes.npz` (same parts, 1.13M
triangles, 41 MB). On the 5000 repeated photons, 83 % of the rays that met a box meet no opaque solid
with the exact shapes (fibre 38 %, wall 26 %, Ge 11 %; PEN 8 %, still opaque solid 17 %).

## Columns

`legend_optical_map_ml/line_of_sight.py: columns(positions_m, momenta, geometry)` → float32
[N, 9] (boxes) or [N, 10] (meshes: `los_pen` after `los_solid`):

| Column | Meaning |
|---|---|
| `los_fibre_near`, `los_fibre_other`, `los_ge`, `los_solid`, `los_wall` | one-hot first hit; `near` = shroud of the string axis nearest the vertex; a ray that meets nothing is `wall` |
| `los_distance` | distance to the first hit (m, capped at 3 m) |
| `los_fibre_distance` | distance to the first fibre hit (m, 3 if none) |
| `los_axis_distance` | distance of the vertex from the nearest string axis (m) |
| `los_axis_cos` | cosine of the horizontal direction with the outward radial vector from that axis |

Approximations: straight rays (no Rayleigh scattering, reflection or re-emission), non-Ge
parts as bounding boxes (overstates thin or slanted parts such as cables and closes the SiPM
rings; exact with meshes), crystals without borehole, groove or tapers, only the parts in the
file. Speed about 1000 photons per second per core with boxes, 700 with meshes.

## Photon store sidecars

```bash
python -m legend_optical_map_ml.line_of_sight store STORE --geometry GEOMETRY.json --name los --workers 32
```

writes `<shard>.los.npy` (float32 [N, 9], same photon order as the shard) and `<shard>.los.json`
(columns, units, n_photons, records, geometry path and sha256, code provenance) next to every
shard; Slurm: `scripts/slurm/line_of_sight.sbatch`. The loader reads them with
`event_source_options: {in_memory: true, extra_columns: los}` (`docs/photon-store.md`); the
field then has `dim_phi: 15` and takes the 9 columns unencoded (RESUM_FLEX field: "all other
phi columns enter unencoded"). Box store: sidecars `los` (box geometry, 9 columns) and
`los_mesh` (mesh geometry, 10 columns, `dim_phi: 16`); fields
`field_raw_mom.cos_lr3e-3_p40_b16384_los.yaml` and `..._los_mesh.yaml`.

A stream run with them has no voxel evaluation during training (selected on the store's
validation photons); it is scored on a voxel view with the same columns (below) and on the
repeated-photon set.

## Voxel views

A data view with `phi.line_of_sight: {name: los, geometry: GEOMETRY.json}` (absolute vertex;
`docs/data-config.md`) appends the 9 columns (10 with meshes) after vertex and momentum, in the
order of the store loader. They are computed once per cached file:

```bash
python -m legend_optical_map_ml.line_of_sight cache VIEW_DIR... --geometry GEOMETRY.json --name los --workers 32
```

takes the files of prepared views (e.g. the same view without line of sight) and writes
`<event_cache>/line_of_sight/<name>/<shard>.npy` (float32 [events of the shard, 9], NaN for
files not computed) with `<shard>.json` (columns, geometry path and sha256, code provenance);
files already computed are kept, another geometry is an error. Slurm:
`line_of_sight.sbatch cache VIEW_DIR GEOMETRY.json`. Preparing or loading the view reads
them; a file without columns is an error. Vertices outside the region of the geometry file
(`center`, `radius`, `z_range`) are an error.

Moved donor photons (score `donors`, `transfer_events`) get new absolute positions, so their
columns are traced again there, on all CPUs of the job (about 1200 photons per second per
core; 5M photons ≈ 2 min on 32 cores).

Box (`voxel_sets_x+300+500_y-100+100_z-100+100_5mm`): view `theta_absolute_los` (box geometry,
event-cache columns `los`) and `theta_absolute_los_mesh` (mesh geometry, columns `los_mesh`),
each with an MLP + BLL twin (`mlp_bll.theta_absolute_los[_mesh].lr3e-3.yaml`) and the score
configs of the MLP and of the field with the same columns. Exact shapes raise the learned
fraction on the repeated photons from 0.805 / 0.808 to 0.875 / 0.872 (MLP / field); the voxel
NLL (`benchmark.yaml`) is unchanged within noise, the field with meshes predicts the rate
+5.5 % too high (2026-12-05).
