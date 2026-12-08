"""Build the restored knob + snap-in gear insert from build/profiles_raw.npz.

Run:  .venv/bin/python scripts/analyze.py   (once, creates build/profiles_raw.npz)
      .venv/bin/python scripts/build.py
Output: output/vNN/pomello_completo_vNN.stl (both parts, laid out for printing)
        output/vNN/pomello_corpo_vNN.stl, pomello_inserto_vNN.stl (single parts)
All units mm. Knob axis = Z, cylinder axis at x=y=0, bottom at z=0.
"""
import numpy as np, trimesh
import manifold3d as mf
from scipy.ndimage import gaussian_filter1d, maximum_filter1d, minimum_filter1d
from matplotlib.textpath import TextPath
from matplotlib.font_manager import FontProperties
from shapely.geometry import Polygon, MultiPolygon
from shapely import affinity
from shapely.ops import unary_union

# ------------------------------------------------------------------ PARAMETERS
P = dict(
    VERSION=3,           # output goes to output/vNN/ — bump for every new design iteration
    HEAD_Z=(44.0, 56.0), # above this band the head gets extra smoothing
    HEAD_K=5, HEAD_SIGMA=7.0,
    TOP_FILLET=6.0,      # radius of the rounded outer top edge where the palm rests
    Z_TOP=77.0,          # height of restored rim (worn part above ~78 mm discarded)
    CYL_R=11.0,          # outer cylinder radius (Ø22)
    CYL_TOP=38.0,        # forced perfect cylinder up to here, blend to scan above
    BLEND=6.0,
    BORE_D=11.0,         # shaft bore Ø11
    KEY_W=3.0,           # keyway width
    KEY_R=13.0 - 5.5,    # keyway reaches 7.5 mm from axis (13 mm across incl. cut)
    KEY_ANGLE=90.0,      # keyway direction (deg, +y = 90)
    BORE_DEPTH=28.0,     # depth of shaft bore from the bottom
    SCREW_D=6.5,         # vertical through hole for the fixing screw (M6 clearance)
    SCREW_HEAD_D=13.0,   # flat seat for the screw head/washer on the cup floor
    MIN_WALL=2.4,
    RIM_CHAMFER=0.8,
    # insert
    CLEAR=0.20,          # radial clearance insert / cup
    LID_T=2.6,           # lid thickness at the edge
    DOME=1.4,            # extra crown at the centre (soft for the palm)
    LEDGE=1.4,           # v03: width of the step in the cup the lid rests on
    LEDGE_T=3.0,         # v03: thickness of that step (snap ridge catches under it)
    SKIRT_T=1.2,
    N_SLOTS=8,
    SNAP=0.45,           # snap ridge protrusion (radial interference = SNAP - CLEAR)
    SNAP_LAND=0.4,
    ENGRAVE=0.8,         # depth of engraved numbers / gate
    TEXT_H=7.0,
    GEAR_ROWS=(("1", "3", "5"), ("2", "4", "R")),
)
NT = 180


def smooth_profiles(r, close_w=11, K=10, sz=3.0):
    r = r.copy()
    out = np.zeros_like(r)
    for i, row in enumerate(r):
        if np.isnan(row).all():
            out[i] = np.nan; continue
        row = np.where(np.isnan(row), np.nanmean(row), row)
        row = minimum_filter1d(maximum_filter1d(row, close_w, mode="wrap"), close_w, mode="wrap")  # fill chips
        f = np.fft.rfft(row); f[K + 1:] = 0
        out[i] = np.fft.irfft(f, n=len(row))
    return out


def loft(rings, cap=True):
    """rings: (M, N, 3) closed rings bottom->top. Returns manifold solid."""
    M, N, _ = rings.shape
    V = rings.reshape(-1, 3)
    F = []
    for j in range(M - 1):
        for i in range(N):
            a, b = j * N + i, j * N + (i + 1) % N
            c, d = a + N, b + N
            F += [[a, b, d], [a, d, c]]
    cb = len(V); ct = cb + 1
    V = np.vstack([V, rings[0].mean(0), rings[-1].mean(0)])
    for i in range(N):
        F.append([cb, (i + 1) % N, i])
        F.append([ct, (M - 1) * N + i, (M - 1) * N + (i + 1) % N])
    t = trimesh.Trimesh(V, np.array(F), process=False)
    if t.volume < 0: t.invert()
    return to_mf(t)


def to_mf(t):
    return mf.Manifold(mf.Mesh(vert_properties=np.asarray(t.vertices, np.float32),
                               tri_verts=np.asarray(t.faces, np.uint32)))


def to_tm(m):
    me = m.to_mesh()
    return trimesh.Trimesh(np.asarray(me.vert_properties)[:, :3], np.asarray(me.tri_verts), process=False)


def poly_cs(poly):
    if isinstance(poly, MultiPolygon):
        return mf.CrossSection.batch_boolean([poly_cs(p) for p in poly.geoms], mf.OpType.Add)
    loops = [np.asarray(poly.exterior.coords)[:-1]] + [np.asarray(h.coords)[:-1] for h in poly.interiors]
    return mf.CrossSection(loops, mf.FillRule.EvenOdd)


def resample_polar(poly):
    from shapely.geometry import LineString, Point
    c = np.array(poly.centroid.coords[0]); out = []
    for t in np.linspace(0, 2 * np.pi, NT, endpoint=False):
        d = np.array([np.cos(t), np.sin(t)])
        x = LineString([c, c + 80 * d]).intersection(poly.exterior)
        g = getattr(x, "geoms", [x]); out.append(c + d * max(Point(c).distance(p) for p in g))
    return np.array(out)


def ring_xy(c, r):
    th = np.linspace(0, 2 * np.pi, NT, endpoint=False)
    return np.c_[c[0] + r * np.cos(th), c[1] + r * np.sin(th)]


def main():
    d = np.load("build/profiles_raw.npz")
    S, c0 = float(d["S"]), d["c0"]
    z = d["z"] * S
    co = (d["co"] - c0) * S; ro = d["ro"] * S
    ci = (d["ci"] - c0) * S; ri = d["ri"] * S
    th = np.linspace(0, 2 * np.pi, NT, endpoint=False)

    # ---------------- outer surface
    sel = (z > 0.6) & (z <= P["Z_TOP"] + 0.01)
    z, co, ro, ci, ri = z[sel], co[sel], ro[sel], ci[sel], ri[sel]
    ro_s = gaussian_filter1d(smooth_profiles(ro), 3.0, axis=0, mode="nearest")
    ro_h = gaussian_filter1d(smooth_profiles(ro, close_w=21, K=P["HEAD_K"]), P["HEAD_SIGMA"], axis=0, mode="nearest")
    wh = np.clip((z - P["HEAD_Z"][0]) / (P["HEAD_Z"][1] - P["HEAD_Z"][0]), 0, 1)[:, None]
    wh = wh * wh * (3 - 2 * wh)
    ro_s = (1 - wh) * ro_s + wh * ro_h
    co_s = gaussian_filter1d(co, 4.0, axis=0, mode="nearest")
    # perfect cylinder at the bottom, blend into the scan
    w = np.clip((z - P["CYL_TOP"]) / P["BLEND"], 0, 1)[:, None]
    w = w * w * (3 - 2 * w)
    outer_xy = []
    for k in range(len(z)):
        scan = ring_xy(co_s[k], ro_s[k])
        cyl = ring_xy((0, 0), np.full(NT, P["CYL_R"]))
        outer_xy.append((1 - w[k]) * cyl + w[k] * scan)
    outer_xy = np.array(outer_xy)
    # rounded top edge (true 2D offset of the top section along a quarter circle) + small bottom chamfer
    R = P["TOP_FILLET"]
    keep = z < P["Z_TOP"] - R
    zf, rings_f = [], []
    for k in range(1, 25):
        a_ = (np.pi / 2) * k / 24
        zf.append(P["Z_TOP"] - R + R * np.sin(a_))
        inset = R * (1 - np.cos(a_))
        ring = outer_xy[np.argmin(abs(z - zf[-1]))]       # actual flank at this height: no bulge
        rings_f.append(resample_polar(Polygon(ring).buffer(-inset, join_style=1)))
    zz = np.r_[0.0, z[keep], zf]
    oxy = np.concatenate([outer_xy[:1], outer_xy[keep], np.array(rings_f)])
    oxy[0] = oxy[0] * (1 - 0.6 / P["CYL_R"])
    outer = loft(np.concatenate([oxy, zz[:, None, None] * np.ones((1, NT, 1))], axis=2))

    # ---------------- cup cavity
    has = ~np.isnan(ri).all(1) & (z > 30)
    zi = z[has]; ri_s = smooth_profiles(ri[has]); ci_h = ci[has]
    ri_s = gaussian_filter1d(ri_s, 3.0, axis=0, mode="nearest")
    ci_s = gaussian_filter1d(ci_h, 4.0, axis=0, mode="nearest")
    inner_xy = np.array([ring_xy(ci_s[k], np.maximum(ri_s[k], 0.5)) for k in range(len(zi))])
    # enforce minimum wall: shrink inner ring where it comes too close to outer
    oz = {round(v, 3): i for i, v in enumerate(z)}
    for k, zk in enumerate(zi):
        o = Polygon(outer_xy[oz[round(zk, 3)]]).buffer(-P["MIN_WALL"])
        ip = Polygon(inner_xy[k]).buffer(0)
        if not o.contains(ip):
            ip = ip.intersection(o)
            ip = max(getattr(ip, "geoms", [ip]), key=lambda g: g.area)
            c = np.array(ip.centroid.coords[0])
            from shapely.geometry import LineString, Point
            rr = []
            for t in th:
                x = LineString([c, c + 60 * np.array([np.cos(t), np.sin(t)])]).intersection(ip.exterior)
                g = getattr(x, "geoms", [x]); rr.append(max(Point(c).distance(p) for p in g))
            inner_xy[k] = ring_xy(c, np.array(rr))
    top_inner = inner_xy[-1]
    # extend cavity above the rim + chamfer at the rim (lead-in for the insert)
    ic = top_inner.mean(0)
    ext = ic + (top_inner - ic) * (1 + P["RIM_CHAMFER"] / np.linalg.norm(top_inner - ic, axis=1, keepdims=True))
    zin = np.r_[zi, P["Z_TOP"] + 0.001, P["Z_TOP"] + 5]
    ixy = np.concatenate([inner_xy, ext[None], ext[None]])
    # rounded floor: start one ring smaller
    cav = loft(np.concatenate([ixy, zin[:, None, None] * np.ones((1, NT, 1))], axis=2))
    floor_z = zi[0]
    body = outer - cav

    # ---------------- shaft bore with keyway + screw hole
    bore = mf.CrossSection.circle(P["BORE_D"] / 2, 96)
    key = mf.CrossSection.square((P["KEY_R"], P["KEY_W"])).translate((0, -P["KEY_W"] / 2)).rotate(P["KEY_ANGLE"])
    bore_s = (bore + key).extrude(P["BORE_DEPTH"] + 1).translate((0, 0, -1))
    bore_s = bore_s + mf.Manifold.cylinder(2.2, P["BORE_D"] / 2 + 1.8, P["BORE_D"] / 2 - 0.2, 77).translate((0, 0, -1.07))  # entry chamfer
    screw = mf.Manifold.cylinder(80, P["SCREW_D"] / 2, P["SCREW_D"] / 2, 48).translate((0, 0, 5))
    seat = mf.Manifold.cylinder(20, P["SCREW_HEAD_D"] / 2, P["SCREW_HEAD_D"] / 2, 64).translate((0, 0, floor_z + 0.5))
    body = body - bore_s - screw - seat

    # ---------------- insert (symmetric under 180° so it fits either way)
    tp = Polygon(top_inner).buffer(0)
    tc = np.array(tp.centroid.coords[0])
    tp = tp.intersection(affinity.rotate(tp, 180, origin=tuple(tc))).simplify(0.02)
    tp = affinity.translate(tp, -tc[0], -tc[1])          # insert built at origin
    lid_p = tp.buffer(-P["CLEAR"], join_style=1)
    throat = tp.buffer(-P["LEDGE"], join_style=1)              # hole through the step
    L, T = P["LID_T"], P["LEDGE_T"]
    # --- body: pocket for the lid (exact insert shape) resting on a step, throat below
    zl = P["Z_TOP"] - L                                         # step top = lid underside
    pocket_cs = poly_cs(affinity.translate(tp, tc[0], tc[1]))
    throat_cs = poly_cs(affinity.translate(throat, tc[0], tc[1]))
    slab = outer ^ mf.Manifold.cube((200, 200, L + T - 0.25)).translate((-100, -100, zl - T))  # stop below rim: no coincident faces
    ring = slab - pocket_cs.extrude(L + 1).translate((0, 0, zl)) - throat_cs.extrude(L + T + 2).translate((0, 0, zl - T - 1))
    body = body + ring
    # --- insert: lid + short skirt through the throat + snap ridge just under the step
    skirt_out = throat.buffer(-P["CLEAR"], join_style=1)
    skirt_in = skirt_out.buffer(-P["SKIRT_T"], join_style=1)
    n_lead, n_back = 8, 5
    ridge_h = n_lead * 0.1 + P["SNAP_LAND"] + n_back * 0.1
    D = T + 0.05 + ridge_h                                      # ridge top sits just below the step
    lid = poly_cs(lid_p).extrude(L)                             # z 0..L, top is the face
    inner_cs = poly_cs(skirt_in)
    parts = [lid, (poly_cs(skirt_out) - inner_cs).extrude(D + 0.01).translate((0, 0, -D))]
    zc, prof = -D, []
    for k in range(n_lead): prof.append((-0.3 + (P["SNAP"] + 0.3) * (k + 1) / n_lead, 0.1))
    prof.append((P["SNAP"], P["SNAP_LAND"]))
    for k in range(n_back): prof.append((P["SNAP"] * (1 - (k + 1) / (n_back + 1)), 0.1))
    for off, hgt in prof:
        if off > 0:
            parts.append((poly_cs(skirt_out.buffer(off, join_style=1)) - inner_cs).extrude(hgt).translate((0, 0, zc)))
        zc += hgt
    ins = mf.Manifold.batch_boolean(parts, mf.OpType.Add)
    ins = ins - (poly_cs(lid_p.buffer(5)) - poly_cs(skirt_out.buffer(-0.3, join_style=1))).extrude(0.3).translate((0, 0, -D - 0.01))
    bx, by = lid_p.bounds[2] - lid_p.bounds[0], lid_p.bounds[3] - lid_p.bounds[1]
    for k in range(P["N_SLOTS"]):                               # flex slots -> independent tabs
        slot = mf.Manifold.cube((40, 1.2, D + 0.1)).translate((0, -0.6, -D - 0.1)).rotate((0, 0, 360 * k / P["N_SLOTS"] + 21.7))
        ins = ins - slot
    a, b = bx / 2, by / 2
    # engrave gear pattern (flat), then dome the whole top skin so depth stays constant
    fp = FontProperties(family="DejaVu Sans", weight="bold")
    shapes = []
    cols = np.array([-1, 0, 1]) * min(a * 0.52, 8.5)
    rows_y = np.array([1, -1]) * min(b * 0.50, 8.0)
    for r, row in enumerate(P["GEAR_ROWS"]):
        for c, ch in enumerate(row):
            shapes.append(text_poly(ch, fp, P["TEXT_H"], cols[c], rows_y[r]))
    lw = 1.1
    from shapely.geometry import LineString
    gate = [LineString([(cols[0], 0), (cols[2], 0)])] + \
           [LineString([(x, rows_y[0] - P["TEXT_H"] / 2 - 1.2), (x, rows_y[1] + P["TEXT_H"] / 2 + 1.2)]) for x in cols]
    shapes += [g.buffer(lw / 2, cap_style=1) for g in gate]
    art = unary_union(shapes).buffer(0.02).buffer(-0.02).simplify(0.03)
    art_m = poly_cs(art).extrude(P["ENGRAVE"] + 1).translate((0, 0, L - P["ENGRAVE"]))
    ins = ins - art_m
    ins = ins.refine_to_length(0.8).warp_batch(lambda v: _dome(v, a, b, L - P["ENGRAVE"]))

    body = max(body.decompose(), key=lambda p: p.volume())   # drop zero-volume slivers
    ins = max(ins.decompose(), key=lambda p: p.volume())
    ins = ins.set_tolerance(0.005)   # weld near-coincident verts (clean STL)
    ins = max(ins.decompose(), key=lambda p: p.volume())
    for nm, mm in (("body", body), ("insert", ins)):
        print(nm, "parts", [round(p.volume(), 2) for p in mm.decompose()], "genus", mm.genus(), "status", mm.status())
    # ---------------- outputs
    import os
    OUT = "output/v%02d" % P["VERSION"]
    os.makedirs(OUT, exist_ok=True)
    bt, it = to_tm(body), to_tm(ins)
    bt.export(f"{OUT}/pomello_corpo_v{P['VERSION']:02d}.stl")
    # insert in final position for preview
    it_pos = it.copy(); it_pos.apply_translation([tc[0], tc[1], P["Z_TOP"] - P["LID_T"]])
    trimesh.util.concatenate([bt, it_pos]).export(f"{OUT}/anteprima_montato_v{P['VERSION']:02d}.stl")
    it.export(f"{OUT}/pomello_inserto_v{P['VERSION']:02d}.stl")
    # print layout: body upright, insert upright (skirt down) next to it
    ip = it.copy(); ip.apply_translation([-ip.bounds[0, 0] + bt.bounds[1, 0] + 8, -ip.centroid[1], -ip.bounds[0, 2]])
    trimesh.util.concatenate([bt, ip]).export(f"{OUT}/pomello_completo_v{P['VERSION']:02d}.stl")
    # report
    print("body: watertight", bt.is_watertight, "vol cm3 %.1f" % (bt.volume / 1000), "bounds", bt.bounds.round(1).tolist())
    print("insert: watertight", it.is_watertight, "bounds", it.bounds.round(1).tolist())
    print("cavity floor z %.1f, top inner size %.1f x %.1f" % (floor_z, bx, by))
    print("insert skirt depth %.2f, radial snap interference %.2f" % (D, P["SNAP"] - P["CLEAR"]))

def _dome(v, a, b, L):
    v = np.array(v, copy=True)
    top = v[:, 2] > L - 1e-3          # top skin (incl. engraving floor) moves rigidly in z
    u = np.clip(1 - (v[:, 0] / a) ** 2 - (v[:, 1] / b) ** 2, 0, 1)
    v[top, 2] += P["DOME"] * (1 - (1 - u[top]) ** 2)   # smooth crown, zero slope at centre
    return v


def text_poly(s, fp, h, x, y):
    tp = TextPath((0, 0), s, size=1.0, prop=fp)
    polys = [Polygon(p) for p in tp.to_polygons() if len(p) > 2]
    # even-odd composition
    res = Polygon()
    for p in sorted(polys, key=lambda p: -p.area):
        p = p.buffer(0)
        res = res.difference(p) if res.contains(p) else res.union(p)
    minx, miny, maxx, maxy = res.bounds
    sc = h / (maxy - miny)
    res = affinity.scale(res, sc, sc, origin=(0, 0))
    minx, miny, maxx, maxy = res.bounds
    return affinity.translate(res, x - (minx + maxx) / 2, y - (miny + maxy) / 2)


if __name__ == "__main__":
    main()
