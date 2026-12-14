"""Scale and axis of the raw Hunyuan scan -> build/profiles_raw.npz.

The scan has arbitrary units: the scale S is set so that the mean radius of the stem cylinder (z 0.08-0.38 in
scan units) becomes 11 mm (measured stem diameter 22 mm); c0 is the stem axis. build.py reads S and c0 from here.
edge_hi / edge_lo (v06+) are the scaled heights of the high (+y) and low (-y) edge of the screw opening in the
head, on the symmetry plane: build.py compares them with the caliper measurements to correct the height of the scan.
The file also stores horizontal polar profiles of the scan (used by v01-v03; v04+ re-slices the scan itself).
Usage: .venv/bin/python scripts/analyze.py [input/hunyuan_body.stl]
"""
import os, sys, numpy as np, trimesh
from shapely.geometry import Polygon, LineString, Point
from scipy.ndimage import maximum_filter1d, minimum_filter1d, gaussian_filter1d
SRC = sys.argv[1] if len(sys.argv) > 1 else "input/hunyuan_body.stl"
NT = 180
m = trimesh.load(SRC)
def loops(z):
    s = m.section([0, 0, 1], [0, 0, z])
    if s is None: return []
    ps = [Polygon(e[:, :2]).buffer(0) for e in s.discrete if len(e) > 3]
    return sorted([p for p in ps if p.area > 1e-4], key=lambda p: -p.area)
# cylinder axis + scale
pts = np.vstack([np.array(loops(z)[0].exterior.coords) for z in np.linspace(.08, .38, 10)])
c0 = pts.mean(0)
rmean = np.linalg.norm(pts - c0, axis=1).mean()
S = 11.0 / rmean
print("axis", c0, "scale", S, "height mm", m.bounds[1, 2] * S)
# edges of the screw opening (high side +y, low side -y), median of nine sections around the symmetry plane
hi, lo = [], []
for x in np.linspace(-4, 4, 9) / S:
    P3 = np.vstack(m.section([1, 0, 0], [c0[0] + x, 0, 0]).discrete)
    y, z = (P3[:, 1] - c0[1]) * S, P3[:, 2] * S
    hi.append(z[(y > 3) & (y < 9) & (z > 72)].max()); lo.append(z[(y > -19) & (y < -14) & (z > 72)].max())
edge_hi, edge_lo = float(np.median(hi)), float(np.median(lo))
print("screw opening edges: high %.2f mm, low %.2f mm, difference %.2f" % (edge_hi, edge_lo, edge_hi - edge_lo))
th = np.linspace(0, 2 * np.pi, NT, endpoint=False)
def polar(poly, c, R=1.0, outer=True):
    r = np.zeros(NT)
    for i, t in enumerate(th):
        ray = LineString([c, c + R * np.array([np.cos(t), np.sin(t)])])
        x = ray.intersection(poly.exterior)
        g = getattr(x, "geoms", [x])
        d = [Point(c).distance(p) for p in g if not p.is_empty]
        r[i] = (max(d) if outer else min(d)) if d else np.nan
    return r
zs = np.arange(0.0, 1.0, 0.5 / S)  # every 0.5 mm
rows = []
for z in zs:
    L = loops(z)
    if not L: continue
    out = L[0]; cen = np.array(out.centroid.coords[0])
    ro = polar(out, cen)
    holes = [Polygon(h) for h in out.interiors] + [p for p in L[1:] if out.contains(p.representative_point())]
    ri = np.full(NT, np.nan); ci = cen
    if holes:
        h = max(holes, key=lambda p: p.area)
        if h.area > 0.002:
            ci = np.array(h.centroid.coords[0]); ri = polar(h, ci, outer=False)
    rows.append((z, cen, ro, ci, ri))
os.makedirs("build", exist_ok=True)
np.savez("build/profiles_raw.npz", S=S, c0=c0, edge_hi=edge_hi, edge_lo=edge_lo,
         z=np.array([r[0] for r in rows]), co=np.array([r[1] for r in rows]), ro=np.array([r[2] for r in rows]),
         ci=np.array([r[3] for r in rows]), ri=np.array([r[4] for r in rows]))
print("slices", len(rows))
