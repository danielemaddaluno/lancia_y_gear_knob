"""Usage: measure.py output/vNN [reference output/vMM]
Measures the exported STL files like a caliper would and compares them with the dimensions of the real knob.
The stem (outer diameter, bore, keyway) was verified on a printed part: its cross-section must stay identical to the
reference version (default v05)."""
import sys
import numpy as np, trimesh
from shapely import affinity, wkt
from scipy.spatial import ConvexHull
from shapely.geometry import Point, Polygon
from versions import load_parts

D = sys.argv[1].rstrip("/"); REF = sys.argv[2] if len(sys.argv) > 2 else "output/v05"
body, ins, meta = load_parts(D)
ref = load_parts(REF)[0]
rows = []


def check(name, value, target, tol, unit="mm"):
    good = abs(value - target) <= tol; rows.append(good)
    print(f"  {'OK ' if good else 'NO '} {name:58s} {value:8.2f} {unit}   (target {target:g} +/- {tol:g})")


def section(mesh, z):
    """Solid cross-section at height z as a shapely polygon (largest outline minus its holes)."""
    rings = sorted((Polygon(e[:, :2]).buffer(0) for e in mesh.section([0, 0, 1], [0, 0, z]).discrete if len(e) > 3), key=lambda p: -p.area)
    out = rings[0]
    for h in rings[1:]: out = out.difference(h)
    return out, rings


def hole(z):
    """The hole around the axis at height z."""
    return next(h for h in section(body, z)[1][1:] if h.contains(Point(0, 0)))


print(f"[{D}] caliper check of the STL files")
out, rings = section(body, 20.0); b = rings[0].bounds; h = hole(20.0).bounds
check("stem, outer diameter", b[2] - b[0], 22.0, 0.05)
check("shaft bore, diameter", h[2] - h[0], 11.0, 0.05)
check("shaft bore, across the keyway", h[3] - h[1], 13.0, 0.05)
hk = hole(20.0).intersection(Polygon([(-9, 6.5), (9, 6.5), (9, 7.0), (-9, 7.0)])).bounds
check("keyway, width", hk[2] - hk[0], 3.0, 0.05)
diff = max(section(body, z)[0].symmetric_difference(section(ref, z)[0]).area for z in (0.3, 0.8, 1.5, 3, 8, 14, 20, 26, 27.5))
check(f"stem cross-section vs {REF[-3:]} (widths proven in print)", diff, 0.0, 0.05, "mm2")

ray = trimesh.ray.ray_triangle.RayMeshIntersector(body)
def faces_up(x, y):                                             # heights where a vertical line crosses the body
    return np.sort(ray.intersects_location([[x, y, -10.0]], [[0, 0, 1.0]])[0][:, 2])
z = faces_up(-4.31, 0.23)                                        # line through the bore, outside the screw hole
check("base -> underside of the neck", z[0], 61.0, 0.05)
check("neck, thickness", z[1] - z[0], 2.0, 0.05)
n = hole((z[0] + z[1]) / 2).bounds
check("neck, screw hole diameter", n[2] - n[0], 6.5, 0.05)
seat = z[1]
if "opening_edges_y" not in meta: sys.exit("  (older than v06: the other dimensions are not recorded in its meta.json)")
ye = meta["opening_edges_y"]                                     # edges of the screw opening on the symmetry plane
R = np.array(meta["insert_transform"])[:3, :3]; piv = np.array([0, meta["top_plane"]["centre"][1], meta["top_plane"]["apex_mm"]])
s = np.vstack(body.section([1.0, 0, 0], [0.01, 0, 0]).discrete); q = (s - piv) @ R
for nm, y, s_, target in (("high", ye[0], 1, 28.0), ("low", ye[1], -1, 24.0)):
    k = (np.abs(q[:, 1] - y) < 0.05) & (q[:, 2] > -4)
    check(f"screw seat -> edge of the opening, {nm} side", s[k, 2].max() - seat, target, 0.1)

# centring of the numbers on the head (seen along the cap axis)
c_cap = np.array(meta["lid_centre"]); top = (body.vertices - piv) @ R; top = top[top[:, 2] > -22]
head = Polygon(top[:, :2][ConvexHull(top[:, :2]).vertices])
cap = Polygon(meta["lid_outline"]); art = affinity.translate(wkt.loads(meta["art_wkt"]), *c_cap)
mid = lambda p: np.array([(p.bounds[0] + p.bounds[2]) / 2, (p.bounds[1] + p.bounds[3]) / 2])
d = mid(art) - mid(head); check("numbers off-centre on the head, left/right", d[0], 0.0, 0.2); check("numbers off-centre on the head, front/back", d[1], 0.0, 0.4)
d = mid(art) - c_cap - mid(cap); check("numbers off-centre on the cap, left/right", d[0], 0.0, 0.2); check("numbers off-centre on the cap, front/back", d[1], 0.0, 0.2)

for nm, m in (("body", body), ("cap", ins)):
    e = np.sort(m.edges, axis=1); _, cnt = np.unique(e, axis=0, return_counts=True)
    good = m.is_watertight and (cnt == 2).all() and len(m.split(only_watertight=False)) == 1; rows.append(good)
    print(f"  {'OK ' if good else 'NO '} {nm}: watertight, manifold, one piece ({len(m.faces)} triangles, {m.volume / 1000:.1f} cm3)")
print("  VERDICT:", "PASS" if all(rows) else "FAIL")
