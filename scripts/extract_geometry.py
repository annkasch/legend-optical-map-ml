"""Solids and fibres near a region from a remage GDML -> geometry JSON for line_of_sight.py.

Walks the GDML volume tree (pyg4ometry) and keeps, within ``--radius`` (x-y) of ``--center``
and ``--z-range`` (all mm, world frame = photon frame): every TPB fibre coating (centre x, y,
z range), every HPGe crystal (centre x, y, z range and radius from its bounding box) and the
other non-LAr parts of the strings and fibre modules (copper, ultem, PEN, silica) as
axis-aligned bounding boxes; the re-entrance tube is kept too (line_of_sight.py uses it as
the outer wall). With ``--meshes`` the exact shapes of the non-Ge solids are written too: their
world-frame triangles go to ``<out stem>.meshes.npz`` (``triangles`` float32 [T, 3, 3] mm,
``offsets`` int64 [S + 1]: solid i of ``solids`` owns triangles offsets[i]:offsets[i + 1]),
named with its sha256 under ``meshes`` in the JSON; line_of_sight.py then traces those shapes.
Needs pyg4ometry, e.g. the genesis-remage pixi environment:

    ../genesis-remage/.pixi/envs/default/bin/python scripts/extract_geometry.py \
        --gdml ../genesis-remage/geometry/l1000.gdml --center 400 0 \
        --out outputs/repeat_box_x+300+500_y-100+100_z-100+100/geometry_near_box.json
    # exact shapes: add --meshes and write e.g. geometry_near_box_mesh.json
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pyg4ometry

SOLIDS = {"metal_copper", "ultem", "pen", "silica"}


def world_boxes(lv, rot, trans, out, depth=0, max_depth=8):
    """(name, material, world bounding box lo, hi, (logical volume, rotation, translation)) of
    every daughter volume, recursively."""
    for pv in lv.daughterVolumes:
        r = np.zeros(3) if pv.rotation is None else np.array(pv.rotation.eval())
        rn = rot @ np.array(pyg4ometry.transformation.tbxyz2matrix(-r))
        tn = trans + rot @ np.array(pv.position.eval())
        d = pv.logicalVolume
        mat = d.material.name if getattr(d, "material", None) is not None else ""
        try:
            lo, hi = (np.array(v) for v in d.mesh.getBoundingBox())
        except Exception:  # assemblies and volumes without a mesh
            lo = hi = None
        if lo is not None:
            corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1])
                                for z in (lo[2], hi[2])]) @ rn.T + tn
            out.append((pv.name, mat, corners.min(0), corners.max(0), (d, rn, tn)))
        if depth < max_depth:
            world_boxes(d, rn, tn, out, depth + 1, max_depth)


def world_triangles(lv, rot, trans) -> np.ndarray:
    """Triangles [T, 3, 3] (mm, world frame) of a logical volume's own solid (fan-split)."""
    vertices, polygons, _ = lv.mesh.localmesh.toVerticesAndPolygons()
    v = np.asarray(vertices, dtype=float) @ rot.T + trans
    tri = [(poly[0], poly[i], poly[i + 1]) for poly in polygons for i in range(1, len(poly) - 1)]
    return v[np.asarray(tri, dtype=np.int64).reshape(-1, 3)]


def extract(gdml: Path, center, radius: float, z_range, meshes: Path | None = None) -> dict:
    """Geometry dict; with ``meshes`` (npz path) the solids' triangles are written there."""
    reg = pyg4ometry.gdml.Reader(str(gdml)).getRegistry()
    vols = []
    world_boxes(reg.getWorldVolume(), np.eye(3), np.zeros(3), vols)
    center = np.asarray(center, dtype=float)
    fibres, crystals, solids, triangles = [], [], [], []
    for name, mat, lo, hi, placement in vols:
        c = (lo + hi) / 2
        tube = "reentrance" in name
        if not tube and (np.hypot(*(c[:2] - center)) >= radius or hi[2] <= z_range[0]
                         or lo[2] >= z_range[1]):
            continue
        if mat == "tpb_on_fibers":
            fibres.append([c[0], c[1], lo[2], hi[2]])
        elif mat.startswith("EnrichedGermanium"):
            crystals.append(dict(name=name, x=c[0], y=c[1], z0=lo[2], z1=hi[2],
                                 r=(hi[0] - lo[0]) / 2))
        elif mat in SOLIDS:
            solids.append(dict(name=name, material=mat, lo=lo.tolist(), hi=hi.tolist()))
            if meshes is not None:
                triangles.append(np.zeros((0, 3, 3)) if tube else world_triangles(*placement))
    geo = dict(gdml=str(gdml), gdml_sha256=hashlib.sha256(gdml.read_bytes()).hexdigest(),
               units="mm", center=center.tolist(), radius=radius, z_range=list(z_range),
               fibres=fibres, crystals=crystals, solids=solids)
    if meshes is not None:
        offsets = np.concatenate([[0], np.cumsum([len(t) for t in triangles])])
        with meshes.open("wb") as stream:
            np.savez(stream, triangles=np.concatenate(triangles).astype(np.float32),
                     offsets=offsets.astype(np.int64))
        geo["meshes"] = dict(file=meshes.name,
                             sha256=hashlib.sha256(meshes.read_bytes()).hexdigest())
    return geo


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--gdml", required=True, type=Path)
    parser.add_argument("--center", nargs=2, type=float, required=True, metavar=("X", "Y"))
    parser.add_argument("--radius", type=float, default=700.0)
    parser.add_argument("--z-range", nargs=2, type=float, default=(-1500.0, 1500.0))
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--meshes", action="store_true",
                        help="also write the solids' triangles to <out stem>.meshes.npz")
    args = parser.parse_args()
    meshes = args.out.with_name(args.out.stem + ".meshes.npz") if args.meshes else None
    geo = extract(args.gdml.resolve(), args.center, args.radius, args.z_range, meshes)
    args.out.write_text(json.dumps(geo))
    print(f"{args.out}: {len(geo['fibres'])} fibres, {len(geo['crystals'])} crystals, "
          f"{len(geo['solids'])} other solids"
          + (f", meshes in {meshes.name}" if meshes else ""))


if __name__ == "__main__":
    main()
