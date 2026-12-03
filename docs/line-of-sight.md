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
  bounding boxes; the re-entrance tube is the outer wall (cylinder about z), not a box.

Box campaign: `outputs/repeat_box_x+300+500_y-100+100_z-100+100/geometry_near_box.json`
(`l1000.gdml`, centre (400, 0) mm, radius 700 mm, z ±1500 mm).

## Columns

`legend_optical_map_ml/line_of_sight.py: columns(positions_m, momenta, geometry)` → float32
[N, 9]:

| Column | Meaning |
|---|---|
| `los_fibre_near`, `los_fibre_other`, `los_ge`, `los_solid`, `los_wall` | one-hot first hit; `near` = shroud of the string axis nearest the vertex; a ray that meets nothing is `wall` |
| `los_distance` | distance to the first hit (m, capped at 3 m) |
| `los_fibre_distance` | distance to the first fibre hit (m, 3 if none) |
| `los_axis_distance` | distance of the vertex from the nearest string axis (m) |
| `los_axis_cos` | cosine of the horizontal direction with the outward radial vector from that axis |

Approximations: straight rays (no Rayleigh scattering, reflection or re-emission), non-Ge
parts as bounding boxes (overstates thin or slanted parts such as cables and closes the SiPM
rings), crystals without borehole, groove or tapers, only the parts in the file. Speed about
1200 photons per second per core.

## Photon store sidecars

```bash
python -m legend_optical_map_ml.line_of_sight store STORE --geometry GEOMETRY.json --name los --workers 32
```

writes `<shard>.los.npy` (float32 [N, 9], same photon order as the shard) and `<shard>.los.json`
(columns, units, n_photons, records, geometry path and sha256, code provenance) next to every
shard; Slurm: `scripts/slurm/line_of_sight.sbatch`. The loader reads them with
`event_source_options: {in_memory: true, extra_columns: los}` (`docs/photon-store.md`); the
field then has `dim_phi: 15` and takes the 9 columns unencoded (RESUM_FLEX field: "all other
phi columns enter unencoded").

Voxel views do not build these columns, so a stream run with them has no voxel evaluation;
it is selected on the store's validation photons and scored on the repeated-photon set.
