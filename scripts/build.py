"""Build the restored gear-knob body and the snap-in gear cap (current version).

Run:  .venv/bin/python scripts/analyze.py   (once: scale + axis of the scan -> build/profiles_raw.npz)
      .venv/bin/python scripts/build.py
Output (NN = P["VERSION"]):
  output/vNN/knob_and_insert_vNN.stl    both parts laid out for printing
  output/vNN/knob_body_vNN.stl          body only
  output/vNN/gear_insert_vNN.stl        gear cap only
  output/vNN/gear_numbers_inlay_vNN.stl optional: the numbers as a separate solid that fills the engraving
                                        (same position as gear_insert, for two-colour printers)
  output/vNN/assembled_preview_vNN.stl  cap mounted in the body (visual check only, do not print)
  output/vNN/meta.json                  data used by simulate.py / measure.py / comfort.py / render.py

World frame, mm: Z up, shaft/cylinder axis at x = y = 0, bottom of the knob at z = 0. The head is symmetric about
the x = 0 plane; +y = high side (gears 1 3 5), -y = low side with the bulge (gears 2 4 R).

v06 method:
  * Scale: x, y from the stem diameter (22 mm); the height is corrected (z stretch) so that the edges of the
    screw opening are 28 / 24 mm above the screw seat, as measured on the real knob.
  * Shaft bore 61 mm deep, then a 2 mm neck with the screw hole. The flat top of the neck is the cup floor.
  * "Top frame": plane through the rim of the scan, tilted ~11 deg. Everything in the head is built in this frame.
  * Palm surface: the original knob was closed by a domed cap that covered the whole head (input/hunyuan_gear.stl).
    Its surface is recovered from the body scan: seat of the cap + cap thickness in the middle, rim crest around
    it, fitted with one smooth polynomial (original_palm). hunyuan_gear.stl itself is not used as geometry: its
    proportions do not match the seat (length/width 1.31 instead of ~1.1), it only confirms the shape.
  * The scan is re-sliced with planes that tilt smoothly from horizontal (stem) to the top frame (head); every
    slice is smoothed, made symmetric, and above TOP_JUNCTION the wall is extrapolated up to the palm surface and
    the corner is rounded with SHOULDER_R. Result: one closed "as new" solid, cap included.
  * The cap is cut out of that solid (so its top is flush with the body by construction): its outline is the head
    outline moved inwards by RIM, its underside is parallel to the palm surface (LID_T). The numbers are centred
    on it, hence on the head.
  * The cap sits on the seat and is held by a ring of snap tabs that hooks under the edge of the screw opening.
"""
import json, os
import numpy as np, trimesh
import manifold3d as mf
from scipy.ndimage import gaussian_filter1d, maximum_filter1d, minimum_filter1d
from matplotlib.textpath import TextPath
from matplotlib.font_manager import FontProperties
from shapely.geometry import Polygon, MultiPolygon, LineString, Point
from shapely import affinity, contains_xy
from shapely.ops import unary_union

# ------------------------------------------------------------------ PARAMETERS
P = dict(
    VERSION=6,           # output goes to output/vNN/ - bump for every new design iteration
    SCAN="input/hunyuan_body.stl",
    # --- measured on the real knob (caliper) and verified on a printed part: DO NOT CHANGE the first five
    CYL_R=11.0,          # outer cylinder radius (diameter 22)
    BORE_D=11.0,         # shaft bore diameter
    KEY_W=3.0,           # keyway width
    KEY_R=13.0 - 5.5,    # keyway reaches 7.5 mm from the axis (13 mm across incl. cut)
    SCREW_D=6.5,         # hole in the neck for the fixing screw
    BORE_DEPTH=61.0,     # bottom of the knob -> underside of the neck
    NECK=2.0,            # thickness of the neck (1 mm of metal in the original)
    EDGE_HIGH=28.0,      # screw seat (top of the neck) -> edge of the screw opening, high side
    EDGE_LOW=24.0,       # same, low side
    KEY_ANGLE=90.0,      # keyway direction (deg, +y = 90)
    # --- stem
    CYL_TOP=38.0,        # forced perfect cylinder up to here, blend to scan above
    BLEND=6.0,
    # --- head
    HEAD_CENTRE_Z=70.0,  # height of the section used to locate the head centre
    TILT_S=(44.0, 66.0), # slicing planes tilt from horizontal to the top frame between these heights
    TOP_START=-22.0,     # top frame: the reconstructed profile (wall + rounding + palm) starts here ...
    TOP_JUNCTION=-10.0,  # ... and follows the scan wall up to here; above, the scan is worn: robust fit of the wall ...
    WALL_FIT_TOP=-3.5,   # ... on the sections up to here
    SHOULDER_R=8.0,      # rounding radius between flank and palm surface
    HEAD_Z=(44.0, 56.0), # above this band the head gets extra smoothing
    HEAD_K=8, HEAD_SIGMA=7.0,
    CAP_T_ORIG=2.0,      # thickness of the original cap above its seat (photo + step between rim and seat)
    MIN_WALL=2.4,
    # --- gear cap
    RIM=5.0,             # width of the body rim around the cap (head outline -> cap outline), as the original
    OPENING_GROW=0.8,    # screw opening enlarged by this much per side vs the original (screw/washer access)
    CLEAR=0.20,          # radial clearance cap / body
    LID_T=2.6,           # cap thickness
    SEAT_BAND=3.5,       # the cap touches the seat only in this outer band ...
    SEAT_RELIEF=0.15,    # ... and is raised by this much inside it (room for support marks)
    LEDGE_T=5.5,         # depth of the opening edge the snap ridge catches under (= length of the flexing tabs)
    SKIRT_T=1.2,
    SKIRT_FILLET=0.8,    # reinforcement at the root of the tabs (inner side)
    N_SLOTS=8,
    SNAP=0.50,           # snap ridge protrusion (radial interference = SNAP - CLEAR)
    SNAP_LEAD_H=1.2,     # height of the lead-in ramp (pushes in with the palm)
    SNAP_LAND=0.3,
    SNAP_BACK_H=0.9,     # height of the ridge back ramp (0.9 for 0.50 -> 29 deg from the axis): pops out without breaking
    PRELOAD=0.10,        # the back ramp sits this much above the catch edge: the tabs keep pulling the cap down (no rattle)
    RIBS=(0, 180, 52, 128, 232, 308),   # centring ribs on the edge of the cap (deg around its centre) ...
    RIB_H=0.18,          # ... they fill the clearance almost completely and are crushed if the print is tight
    EDGE_CHAMFER=0.4,    # chamfer on both sides of the cap/body seam (not felt by the palm)
    PRY_ANGLES=(90.0,),  # screwdriver notch (deg, top frame, around the cap centre): high side only
    PRY_W=6.0,           # notch width (tangential)
    PRY_OUT=2.0,         # notch depth into the rim, from the pocket edge
    PRY_BELOW=1.2,       # notch floor below the cap underside: the blade tip gets under the cap
    PRY_UNDERCUT=1.0,    # the underside of the cap is hollowed by this much above the notch ...
    PRY_IN=2.6,          # ... and the notch goes this far under the cap: a straight blade can lean in and get a real grip
    # --- numbers
    ENGRAVE=0.8,         # depth of engraved numbers / gate
    TEXT_H_MAX=9.0,      # numbers are auto-sized to fit the cap (largest that fits, up to this)
    TEXT_MARGIN=2.8,     # distance from the cap edge
    COL_GAP=2.4,         # gap between number columns
    GATE_W=1.2,          # line width of the H gate
    GATE_H=6.6,          # height of the H gate between the two rows
    GATE_GAP=1.3,        # gap between gate lines and numbers
    GEAR_ROWS=(("1", "3", "5"), ("2", "4", "R")),
)
NT = 180
TH = np.linspace(0, 2 * np.pi, NT, endpoint=False)
DIRS = np.c_[np.cos(TH), np.sin(TH)]


# ------------------------------------------------------------------ helpers
def unit(v):
    v = np.asarray(v, float); return v / np.linalg.norm(v)


def plane_axes(n):
    e1 = unit(np.array([1.0, 0, 0]) - n[0] * n)
    return e1, np.cross(n, e1)


def tilt(w, nP):
    """Normal rotated from +Z towards nP by fraction w (Rodrigues)."""
    z = np.array([0, 0, 1.0]); ax = np.cross(z, nP); sa = np.linalg.norm(ax)
    if sa < 1e-12 or w <= 0: return z
    ax /= sa; phi = w * np.arctan2(sa, z @ nP)
    return z * np.cos(phi) + np.cross(ax, z) * np.sin(phi) + ax * (ax @ z) * (1 - np.cos(phi))


def smoothstep(x):
    x = np.clip(x, 0, 1); return x * x * (3 - 2 * x)


def polar(ring, c, outer=True):
    """Radius of a closed 2D ring along NT rays from c (farthest or nearest hit)."""
    a = ring - c; e = np.roll(ring, -1, 0) - ring
    d = DIRS
    den = d[:, 0, None] * e[None, :, 1] - d[:, 1, None] * e[None, :, 0]
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (a[None, :, 0] * e[None, :, 1] - a[None, :, 1] * e[None, :, 0]) / den
        s = (a[None, :, 0] * d[:, 1, None] - a[None, :, 1] * d[:, 0, None]) / den
    ok = (s >= 0) & (s <= 1) & (t > 0) & np.isfinite(t)
    tt = np.where(ok, t, np.nan)
    with np.errstate(all="ignore"):
        r = np.nanmax(tt, 1) if outer else np.nanmin(tt, 1)
    if np.isnan(r).any():
        r = np.interp(TH, TH[~np.isnan(r)], r[~np.isnan(r)], period=2 * np.pi)
    return r


def lowpass(row, K):
    f = np.fft.rfft(row); f[K + 1:] = 0
    return np.fft.irfft(f, n=len(row))


def smooth_profiles(r, close_w=11, K=10):
    out = np.zeros_like(r)
    for i, row in enumerate(r):
        row = np.where(np.isnan(row), np.nanmean(row), row)
        row = minimum_filter1d(maximum_filter1d(row, close_w, mode="wrap"), close_w, mode="wrap")  # fill chips
        out[i] = lowpass(row, K)
    return out


MIRROR = (NT // 2 - np.arange(NT)) % NT                        # azimuth index of the mirrored ray (x -> -x)


def mirror_avg(r):
    """Make polar profiles (last axis = azimuth) symmetric about the x = 0 plane."""
    return 0.5 * (r + r[..., MIRROR])


def poly_h(c, x, y):
    """Smooth height field, symmetric in x: the palm surface in the top frame (mm)."""
    x2, y = (np.asarray(x, float) / 20) ** 2, np.asarray(y, float) / 20
    return sum(k * t for k, t in zip(c, poly_terms(x2, y)))


def poly_terms(x2, y):
    return [np.ones_like(x2 * y), y, y ** 2, y ** 3, y ** 4, x2, x2 ** 2, x2 * y, x2 * y ** 2]


def field_solid(fn, top=None, bottom=None, half=40.0, step=1.0):
    """Solid between a height field z = fn(x, y) and a horizontal plane above (top) or below (bottom) it."""
    g = np.arange(-half, half + step / 2, step) + 0.137        # off-grid: no vertices on symmetry planes
    n = len(g); X, Y = np.meshgrid(g, g)
    z = np.c_[X.ravel(), Y.ravel(), fn(X, Y).ravel()]
    f = z.copy(); f[:, 2] = top if top is not None else bottom
    i = (np.arange(n - 1)[:, None] * n + np.arange(n - 1)).ravel()
    quad = np.r_[np.c_[i, i + 1, i + n + 1], np.c_[i, i + n + 1, i + n]]
    edge = np.r_[np.arange(n - 1), np.arange(n - 1) * n + n - 1, n * n - 1 - np.arange(n - 1), (n - 1 - np.arange(n - 1)) * n]
    nxt = np.roll(edge, -1); N = n * n
    side = np.r_[np.c_[edge, edge + N, nxt + N], np.c_[edge, nxt + N, nxt]]
    t = trimesh.Trimesh(np.vstack([z, f]), np.vstack([quad, quad[:, ::-1] + N, side]), process=False)
    if t.volume < 0: t.invert()
    return to_mf(t)


def ring_xy(c, r):
    return np.c_[c[0] + r * np.cos(TH), c[1] + r * np.sin(TH)]


def largest(g):
    return max(getattr(g, "geoms", [g]), key=lambda p: p.area)


def loft(rings):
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


def offset_loft(poly, c, profile):
    """Solid whose outline is `poly` (star-shaped around c) offset by profile = [(z, offset), ...], bottom -> top."""
    rings = []
    for z, off in profile:
        r = polar(np.asarray(poly.buffer(off, quad_segs=16).exterior.coords)[:-1], c)
        rings.append(np.c_[c + r[:, None] * DIRS, np.full(NT, z)])
    return loft(np.array(rings))


def to_mf(t):
    return mf.Manifold(mf.Mesh(vert_properties=np.asarray(t.vertices, np.float32),
                               tri_verts=np.asarray(t.faces, np.uint32)))


def to_tm(m):
    me = m.to_mesh()
    return trimesh.Trimesh(np.asarray(me.vert_properties)[:, :3], np.asarray(me.tri_verts), process=False)


def to_clean_tm(m, name):
    """Mesh whose STL (float32 vertices, merged by position) is closed and manifold: tiny slivers are collapsed with
    the smallest simplification tolerance that gives a clean file."""
    for tol in (0, 1e-4, 3e-4, 1e-3, 2e-3, 3e-3, 5e-3, 8e-3):
        t = to_tm(m.set_tolerance(tol).simplify() if tol else m)
        _, inv = np.unique(np.asarray(t.vertices, np.float32), axis=0, return_inverse=True)
        f = inv.ravel()[t.faces]
        e = np.sort(f[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
        degenerate = ((f[:, 0] == f[:, 1]) | (f[:, 1] == f[:, 2]) | (f[:, 2] == f[:, 0])).any()
        if not degenerate and (np.unique(e, axis=0, return_counts=True)[1] == 2).all():
            print("%s: clean STL with tolerance %g mm, %d triangles" % (name, tol, len(f))); return t
    print("WARNING: %s has non-manifold edges in the STL" % name); return t


def poly_cs(poly):
    if isinstance(poly, MultiPolygon):
        return mf.CrossSection.batch_boolean([poly_cs(p) for p in poly.geoms], mf.OpType.Add)
    loops = [np.asarray(poly.exterior.coords)[:-1]] + [np.asarray(h.coords)[:-1] for h in poly.interiors]
    return mf.CrossSection(loops, mf.FillRule.EvenOdd)


def prism(poly, z0, z1):
    return poly_cs(poly).extrude(z1 - z0).translate((0, 0, z0))


# ------------------------------------------------------------------ scan analysis
def load_scan():
    """Scan of the worn body in mm: x, y scaled on the stem diameter, z corrected with the caliper heights."""
    d = np.load("build/profiles_raw.npz")
    S, c0 = float(d["S"]), d["c0"]
    m = trimesh.load(P["SCAN"])
    m.apply_translation([-c0[0], -c0[1], 0]); m.apply_scale(S)
    m.apply_transform(np.diag([1, 1, z_stretch(d), 1]))
    return m


def z_stretch(d=None):
    """Height correction: the mean height of the opening edges must be bore + neck + mean(EDGE_HIGH, EDGE_LOW)."""
    d = np.load("build/profiles_raw.npz") if d is None else d
    target = P["BORE_DEPTH"] + P["NECK"] + 0.5 * (P["EDGE_HIGH"] + P["EDGE_LOW"])
    return target / (0.5 * (float(d["edge_hi"]) + float(d["edge_lo"])))


def section_polys(m, n, o, e1, e2):
    s = m.section(n, o)
    if s is None: return []
    out = []
    for e in s.discrete:
        if len(e) < 4: continue
        q = e - o
        p = Polygon(np.c_[q @ e1, q @ e2]).buffer(0)
        if not p.is_empty and p.area > 1.0: out.append(largest(p))
    return sorted(out, key=lambda p: -p.area)


def outer_inner(polys, min_hole=13.0):
    if not polys: return None, None
    outer = polys[0]
    holes = [p for p in polys[1:] if outer.contains(p.representative_point())]
    holes = [h for h in holes if h.area > min_hole]
    return outer, (max(holes, key=lambda p: p.area) if holes else None)


def head_centre(m):
    z = P["HEAD_CENTRE_Z"]
    outer, _ = outer_inner(section_polys(m, np.array([0, 0, 1.0]), np.array([0, 0, z]),
                                         np.array([1.0, 0, 0]), np.array([0, 1.0, 0])))
    return np.array(outer.centroid.coords[0])


def fit_top_plane(m, c):
    """Robust upper-envelope plane through the rim apex of the scan (wear only lowers the rim)."""
    th = np.radians(np.arange(0, 360, 5)); H, Rap = [], []
    for t in th:
        u = np.array([np.cos(t), np.sin(t), 0]); n = np.array([-np.sin(t), np.cos(t), 0])
        s = m.section(n, [c[0], c[1], 0])
        pts = np.vstack(s.discrete); r = (pts[:, :2] - c) @ u[:2]
        sel = (r > 3) & (pts[:, 2] > 60)
        k = np.argmax(pts[sel, 2]); H.append(pts[sel][k, 2]); Rap.append(r[sel][k])
    H, Rap = np.array(H), np.array(Rap)
    X = np.c_[np.ones_like(th), Rap * np.cos(th), Rap * np.sin(th)]
    w = np.ones_like(H)
    for _ in range(30):
        coef = np.linalg.lstsq(X * w[:, None], H * w, rcond=None)[0]
        res = H - X @ coef
        w = np.where(res < 0, np.exp(-(res / 1.0) ** 2), 1.0)
    return coef, res


def top_frame(m):
    """Frame of the original rim plane, symmetric about x = 0. Returns dict(A, piv, n, R, tilt)."""
    hc = head_centre(m); hc = np.array([0.0, hc[1]])
    (A, _, C), _ = fit_top_plane(m, hc)
    n = unit([0.0, -C, 1.0]); e1, e2 = plane_axes(n)
    return dict(A=float(A), hc=hc, n=n, R=np.vstack([e1, e2, n]), piv=np.array([0.0, hc[1], A]),
                tilt=float(np.degrees(np.arctan(C))))


def original_palm(m, F):
    """Palm surface of the ORIGINAL knob with its cap on (polynomial for poly_h, top frame).

    The scan shows the body without the cap. Inside the rim we see the seat of the cap (with clip pockets and
    wear, always below the true surface): palm = seat + CAP_T_ORIG. The crest of the rim around the seat is at
    palm level. Both are fitted together with an upper-envelope weighting."""
    pts, _ = trimesh.sample.sample_surface(m, 1_500_000, seed=0)
    q = (pts - F["piv"]) @ F["R"].T; q = q[q[:, 2] > -9]
    q = np.vstack([q, q * [-1, 1, 1]])                          # mirrored copy: symmetric result
    o, i = outer_inner(section_polys(m, F["n"], F["piv"] - 8 * F["n"], F["R"][0], F["R"][1]))
    i = outer_inner(section_polys(m, F["n"], F["piv"] - 1.5 * F["n"], F["R"][0], F["R"][1]))[1]
    c = np.array([0.0, o.centroid.y])
    ro, ri = (mirror_avg(polar(np.asarray(p.exterior.coords)[:-1], c, outer=k)) for p, k in ((o, True), (i, False)))
    d = q[:, :2] - c; r = np.hypot(*d.T); a = np.arctan2(d[:, 1], d[:, 0]) % (2 * np.pi)
    depth = np.interp(a, TH, ro, period=2 * np.pi) - r          # distance from the outline of the head
    hole = r - np.interp(a, TH, ri, period=2 * np.pi)
    ia, ir = (a / (2 * np.pi) * 72).astype(int) % 72, (r / 1.5).astype(int)
    X, Z = [], []
    seat, rim = (hole > 0.8) & (depth > 8.5), (depth > 3.5) & (depth < 7.0)
    for k in range(72):
        for j in np.unique(ir[seat & (ia == k)]):               # seat: highest point of every 5 deg x 1.5 mm cell
            s = np.where(seat & (ia == k) & (ir == j))[0]; b = s[np.argmax(q[s, 2])]
            X.append(q[b, :2]); Z.append(q[b, 2] + P["CAP_T_ORIG"])
        s = np.where(rim & (ia == k))[0]
        if len(s): b = s[np.argmax(q[s, 2])]; X += [q[b, :2]] * 4; Z += [q[b, 2]] * 4      # rim crest, weight 4
    X, Z = np.array(X), np.array(Z)
    M = np.array(poly_terms((X[:, 0] / 20) ** 2, X[:, 1] / 20)).T
    w = np.ones(len(Z))
    for _ in range(40):
        coef = np.linalg.lstsq(M * w[:, None], Z * w, rcond=None)[0]
        res = Z - M @ coef
        w = np.where(res < 0, np.exp(-(res / 0.7) ** 2), 1.0)
    good = w > 0.3
    return coef, dict(rms=float(np.sqrt((res[good] ** 2).mean())), used=float(good.mean()), centre=c, outline=ro)


def main():
    m = load_scan()
    L, T, V = P["LID_T"], P["LEDGE_T"], P["VERSION"]
    z_seat = P["BORE_DEPTH"] + P["NECK"]                        # flat the screw head sits on
    print("height correction of the scan: x %.4f" % z_stretch())

    # ---- 1. top frame
    F = top_frame(m); A, nP, Rm, piv = F["A"], F["n"], F["R"], F["piv"]; e1P, e2P = Rm[0], Rm[1]
    to_top = lambda X: (np.asarray(X) - piv) @ Rm.T
    to_world = lambda Q: np.asarray(Q) @ Rm + piv
    s_of = lambda zt: A + zt / nP[2]
    sec_top = lambda zt: section_polys(m, nP, piv + zt * nP, e1P, e2P)
    print("top frame: %.2f mm at y = %.2f, tilt %.2f deg" % (A, piv[1], F["tilt"]))

    # ---- 2. screw opening (original, symmetric, slightly enlarged)
    zs_open = [-4.0, -3.0, -2.0, -1.5]
    inners = [outer_inner(sec_top(z))[1] for z in zs_open]
    c_o = np.array([0.0, inners[2].centroid.y])
    r_lv = np.array([polar(np.asarray(p.exterior.coords)[:-1], c_o, outer=False) for p in inners])
    r_open = lowpass(mirror_avg(np.polyfit(zs_open, r_lv, 1)[1]), 4) + P["OPENING_GROW"]
    throat_t = Polygon(c_o + r_open[:, None] * DIRS)

    # ---- 3. palm surface: original shape, then height/tilt trimmed so that the seat of the cap passes exactly
    #         EDGE_HIGH / EDGE_LOW above the screw seat at the two edges of the opening
    coef0, info = original_palm(m, F)
    print("original palm surface: fit RMS %.2f mm on %.0f%% of the cells" % (info["rms"], 100 * info["used"]))
    coef = coef0.copy(); ys = [c_o[1] + r_open[NT // 4], c_o[1] - r_open[3 * NT // 4]]
    want = [z_seat + P["EDGE_HIGH"], z_seat + P["EDGE_LOW"]]
    # world z of the seat at (0, y): piv_z + y*e2_z + h*n_z
    h_need = [(zw - piv[2] - y * e2P[2]) / nP[2] + L for y, zw in zip(ys, want)]
    dh = np.array(h_need) - poly_h(coef0, 0.0, np.array(ys))
    beta = (dh[0] - dh[1]) / (ys[0] - ys[1]); coef[0] += dh[0] - beta * ys[0]; coef[1] += beta * 20
    palm = lambda x, y: poly_h(coef, x, y)
    seat = lambda x, y: palm(x, y) - L
    print("trim to the 28/24 mm edges: %+.2f mm at the high edge, %+.2f mm at the low edge (cap %.1f vs original %.1f mm)"
          % (dh[0], dh[1], L, P["CAP_T_ORIG"]))
    e_xy = np.asarray(throat_t.exterior.coords)
    z_catch = float(seat(e_xy[:, 0], e_xy[:, 1]).min()) - T      # underside of the opening edge (top frame, plane)

    # ---- 4. slice the scan with planes tilting from horizontal to the top frame
    s_j, s_c = s_of(P["TOP_JUNCTION"]), s_of(z_catch - 0.3)      # cavity ends 0.3 mm inside the relief groove
    lv = np.arange(0.6, max(s_j, s_c), 0.5)
    lv = np.sort(np.r_[lv[(abs(lv - s_j) > 0.15) & (abs(lv - s_c) > 0.15)], s_j, s_c])
    levels = []
    for s in lv:
        w = smoothstep((s - P["TILT_S"][0]) / (P["TILT_S"][1] - P["TILT_S"][0]))
        n = tilt(w, nP); e1, e2 = plane_axes(n); o = np.array([0.0, piv[1], s])
        outer, inner = outer_inner(section_polys(m, n, o, e1, e2))
        lev = dict(s=s, n=n, e1=e1, e2=e2, o=o)
        co = np.array([0.0, outer.centroid.y]); lev.update(co=co, ro=mirror_avg(polar(np.asarray(outer.exterior.coords)[:-1], co)))
        if inner is not None and s > z_seat - 12:
            ci = np.array([0.0, inner.centroid.y])
            lev.update(ci=ci, ri=mirror_avg(polar(np.asarray(inner.exterior.coords)[:-1], ci, outer=False)))
        levels.append(lev)
    to3d = lambda lev, xy: lev["o"] + xy[:, :1] * lev["e1"] + xy[:, 1:2] * lev["e2"]
    to2d = lambda lev, X: np.c_[(X - lev["o"]) @ lev["e1"], (X - lev["o"]) @ lev["e2"]]

    # ---- 5. outer wall up to the junction (smoothed scan)
    OL = [l for l in levels if l["s"] <= s_j + 1e-6]
    s_o = np.array([l["s"] for l in OL])
    ro = np.array([l["ro"] for l in OL]); co = np.array([l["co"] for l in OL])
    ro_s = gaussian_filter1d(smooth_profiles(ro), 3.0, axis=0, mode="nearest")
    ro_h = gaussian_filter1d(smooth_profiles(ro, close_w=21, K=P["HEAD_K"]), P["HEAD_SIGMA"], axis=0, mode="nearest")
    wh = smoothstep((s_o - P["HEAD_Z"][0]) / (P["HEAD_Z"][1] - P["HEAD_Z"][0]))[:, None]
    ro_s = mirror_avg((1 - wh) * ro_s + wh * ro_h)
    co_s = gaussian_filter1d(co, 4.0, axis=0, mode="nearest")
    wc = smoothstep((s_o - P["CYL_TOP"]) / P["BLEND"])[:, None]
    shift = lambda s: np.array([0.0, (s - A) * e2P[2]])           # slice coordinates -> top frame xy (tilted slices)
    c_j = np.array([0.0, Polygon(ring_xy(co_s[-1], ro_s[-1])).centroid.y]) + shift(s_j)   # pole of the top rings (top frame)
    cyl = ring_xy((0.0, -piv[1]), np.full(NT, P["CYL_R"]))       # stem planes are horizontal: the axis is at (0, -hc)
    outer_rings, outer2d = [], []
    for k, l in enumerate(OL):
        xy = (1 - wc[k]) * cyl + wc[k] * ring_xy(co_s[k], ro_s[k])
        wp = smoothstep((l["s"] - (s_of(P["TOP_START"]) - 12)) / 12)   # move the pole of the rings to c_j before TOP_START
        if wp > 0:
            cp = (1 - wp) * co_s[k] + wp * (c_j - shift(l["s"])); xy = ring_xy(cp, polar(xy, cp))
        outer2d.append(xy); outer_rings.append(to3d(l, xy))

    # ---- 6. top: the wall goes on up to the palm surface, the corner is rounded with SHOULDER_R
    zj, z0, Rf = P["TOP_JUNCTION"], P["TOP_START"], P["SHOULDER_R"]
    zt_o = (s_o - A) * nP[2]
    # wall of the head as one smooth surface: radius = sum of cos(k*az) (symmetric) x cubic in z, fitted on the scan
    # sections from below TOP_START up to WALL_FIT_TOP. Upper-envelope weights: wear, chips and the step of the rim
    # only remove material, so low residuals are faded out.
    zf = np.arange(z0 - 6, P["WALL_FIT_TOP"] + 0.01, 0.5); az = TH - np.pi / 2
    basis = lambda a, z: np.stack([np.cos(k * a) * ((z - zj) / 10) ** j for k in range(P["HEAD_K"] + 1) for j in range(4)], -1)
    Zg, Ag = np.meshgrid(zf, az, indexing="ij")
    rg = np.array([polar(np.asarray(outer_inner(sec_top(z))[0].exterior.coords)[:-1], c_j) for z in zf])
    Mb = basis(Ag.ravel(), Zg.ravel()); y_ = rg.ravel(); w = (Zg.ravel() < zj + 0.5).astype(float)
    ridge = 0.3 * np.diag(np.tile([0, 0, 1.0, 3.0], P["HEAD_K"] + 1))          # keeps the extrapolation calm
    for _ in range(40):
        wc_ = np.linalg.lstsq(np.vstack([Mb * w[:, None], ridge]), np.r_[y_ * w, np.zeros(len(ridge))], rcond=None)[0]
        res = y_ - Mb @ wc_
        w = np.where(res < 0, np.exp(-(res / 0.8) ** 2), 1.0)
    # table of wall radii; every horizontal outline is made convex (no dents under the fingers) and rounded a little
    zw = np.arange(z0 - 6, 6.01, 0.5)
    Wt = np.array([basis(az, np.full(NT, z)) @ wc_ for z in zw])
    for j, r in enumerate(Wt):
        hull = Polygon(c_j + r[:, None] * DIRS).convex_hull
        Wt[j] = gaussian_filter1d(polar(np.asarray(hull.exterior.coords)[:-1], c_j), 3.0, mode="wrap")
    print("head wall: fit RMS %.2f mm below the rim" % np.sqrt((res[Zg.ravel() < zj] ** 2).mean()))
    WL = np.where(zt_o >= z0 - 6)[0]
    rw_s = np.array([polar(to_top(outer_rings[k])[:, :2], c_j) for k in WL])
    def wall_r(i, z):                                            # smoothed slices below -> fitted wall at the junction
        w = smoothstep((np.asarray(z) - z0) / (zj - z0))
        return (1 - w) * np.interp(z, zt_o[WL], rw_s[:, i]) + w * np.interp(z, zw, Wt[:, i])
    keep = int(np.searchsorted(zt_o, z0 - 1e-6))                 # rings below TOP_START come from the slices
    outer_rings = outer_rings[:keep]
    K = 64; prof = np.zeros((K, NT, 2)); r_corner = np.zeros(NT)
    rr = np.linspace(-12, 40, 521)
    for i, d in enumerate(DIRS):
        hz = palm(c_j[0] + rr * d[0], c_j[1] + rr * d[1])
        wall = wall_r(i, hz)                                     # wall radius at the height of the palm surface
        k = np.where((rr > 5) & (rr >= wall))[0][0]; r_corner[i] = rs = rr[k]
        zv = np.linspace(z0 - 5, hz[k], 60)
        omega = Polygon([(rr[0], zv[0])] + list(zip(wall_r(i, zv), zv)) + list(zip(rr[:k][::-1], hz[:k][::-1])))
        q = np.asarray(omega.buffer(0).buffer(-Rf, quad_segs=48).buffer(Rf, quad_segs=48).exterior.coords)[:-1]
        q = q[(q[:, 0] > 0) & (q[:, 1] > z0 + 0.01)]
        q = q[np.argsort(np.arctan2(q[:, 1] - z0, q[:, 0]))]
        q = np.vstack([[float(wall_r(i, z0)), z0], q, [0, palm(*c_j)]])
        t = np.r_[0, np.cumsum(np.hypot(*np.diff(q, axis=0).T))]
        u = np.linspace(0, 1, K) * t[-1] * 0.985        # stop just before the pole (closed by the loft fan)
        prof[:, i] = np.c_[np.interp(u, t, q[:, 0]), np.interp(u, t, q[:, 1])]
    top_rings = [to_world(np.c_[c_j + p[:, :1] * DIRS, p[:, 1]]) for p in prof]
    bottom = np.c_[ring_xy((0, 0), np.full(NT, P["CYL_R"] - 0.6)), np.zeros(NT)]
    solid = loft(np.array([bottom] + outer_rings + top_rings))   # the whole knob, cap included, no cavities

    # ---- 7. cap outline = outline of the head (seen along the cap axis) moved inwards by RIM: the same rim width
    #         all around, so the cap - and the numbers in its middle - are centred on the head by construction
    head_t = unary_union([Polygon(to_top(r)[:, :2]).buffer(0) for r in outer_rings[-40:] + top_rings[:40]])
    lid0 = head_t.convex_hull.buffer(-P["RIM"], join_style=1)
    lid0 = lid0.buffer(-9, quad_segs=48).buffer(9, quad_segs=48)     # corners never sharper than R9
    c_l = np.array([0.0, 0.5 * (lid0.bounds[1] + lid0.bounds[3])])   # same margin in front and behind the numbers
    r_lid = mirror_avg(polar(np.asarray(lid0.exterior.coords)[:-1], c_l))
    pocket_t = Polygon(c_l + r_lid[:, None] * DIRS)
    # cap thickness at its edge (the rounding of the shoulder starts inside the cap outline)
    def surface(xy):                                             # height of the finished top, shoulder rounding included
        d = np.atleast_2d(xy) - c_j; a = (np.arctan2(d[:, 1], d[:, 0]) % (2 * np.pi)) / (2 * np.pi) * NT; r = np.hypot(*d.T)
        col = lambda i, r: np.interp(-r, -prof[np.argmax(prof[:, i, 0]):, i, 0], prof[np.argmax(prof[:, i, 0]):, i, 1])
        i = np.floor(a).astype(int); w = a - i
        return np.array([(1 - w_) * col(i_ % NT, r_) + w_ * col((i_ + 1) % NT, r_) for i_, w_, r_ in zip(i, w, r)])
    def edge_loft(off, ch):                                      # prism of the cap outline whose rim follows the top, with a chamfer ch
        ring = lambda o: c_l + (r_lid + off + o)[:, None] * DIRS
        flat = lambda o, z: np.c_[ring(o), np.full(NT, float(z))]
        return loft(np.array([flat(0, -20), np.c_[ring(0), surface(ring(0)) - abs(ch)], np.c_[ring(1.25 * ch), surface(ring(1.25 * ch)) + 0.25 * abs(ch)], flat(1.25 * ch, 12)]))
    e_l = np.asarray(pocket_t.buffer(-0.3).exterior.coords)
    edge_t = surface(e_l) - seat(e_l[:, 0], e_l[:, 1])
    print("cap edge thickness %.2f .. %.2f mm" % (edge_t.min(), edge_t.max()))

    # ---- 8. cavity (smoothed scan), flat floor at the screw seat, minimum wall
    IL = [l for l in levels if "ri" in l and l["s"] <= s_c + 1e-6]
    ri = mirror_avg(gaussian_filter1d(smooth_profiles(np.array([l["ri"] for l in IL])), 3.0, axis=0, mode="nearest"))
    ci = gaussian_filter1d(np.array([l["ci"] for l in IL]), 4.0, axis=0, mode="nearest")
    cav_rings = []
    for k, l in enumerate(IL):
        xy = ring_xy(ci[k], np.maximum(ri[k], 0.5))
        zt = (l["s"] - A) * nP[2]
        if zt < z0: o2 = outer2d[[j for j, ll in enumerate(OL) if ll is l][0]]
        else:                                                    # outline of the solid in this plane (reconstructed top)
            o2 = np.array([c_j + d * np.interp(zt, prof[:, i, 1][:int(np.argmax(prof[:, i, 1])) + 1],
                                               prof[:, i, 0][:int(np.argmax(prof[:, i, 1])) + 1]) for i, d in enumerate(DIRS)]) - shift(l["s"])
        lim = Polygon(o2).buffer(-P["MIN_WALL"]); ip = Polygon(xy).buffer(0)
        if zt > z_catch - 12:                                    # 45 deg cone up to the catch edge: prints without supports
            cone = throat_t.buffer(max(z_catch - zt, 0.0) + 0.1)
            lim = lim.intersection(affinity.translate(cone, *(-shift(l["s"]))))
        if not lim.contains(ip):
            ip = largest(ip.intersection(lim)); c2 = np.array(ip.centroid.coords[0])
            xy = ring_xy(c2, polar(np.asarray(ip.exterior.coords)[:-1], c2))
        cav_rings.append(to3d(l, xy))
    cav = loft(np.array(cav_rings))
    cav = cav.trim_by_plane((0, 0, 1), z_seat)                   # flat floor = top of the neck
    body = solid - cav

    # ---- 9. pocket + opening + relief groove + screwdriver notch (top frame)
    TW = np.c_[Rm.T, piv]                                        # top frame -> world (3x4)
    above = lambda fn: field_solid(fn, top=30.0)
    below = lambda fn: field_solid(fn, bottom=-30.0)
    pocket_cut = edge_loft(0.0, P["EDGE_CHAMFER"]) ^ above(seat)     # opens by the chamfer at the lip
    cut = [pocket_cut, prism(throat_t, z_catch - 1.5, 12)]
    cut.append(offset_loft(throat_t, c_o, [(z_catch - 4.2, 1.25), (z_catch - 1.2, 1.25), (z_catch, 0.05)]))   # 45 deg relief under the catch edge
    pry, undercut = [], []
    for ang in P["PRY_ANGLES"]:
        i = int(round(ang / 360 * NT)) % NT; d_ = DIRS[i]; t_ = np.array([-d_[1], d_[0]])
        edge = c_l + d_ * r_lid[i]; hw = P["PRY_W"] / 2
        quad = Polygon([edge - d_ * P["PRY_IN"] - t_ * hw, edge + d_ * P["PRY_OUT"] - t_ * hw,
                        edge + d_ * P["PRY_OUT"] + t_ * hw, edge - d_ * P["PRY_IN"] + t_ * hw]).buffer(-0.7).buffer(0.7)
        z_n = float(seat(*(edge - 0.5 * d_))) - P["PRY_BELOW"]
        cut.append(prism(quad, z_n, 12)); undercut.append(prism(quad.buffer(0.3), -20, 12))
        pry.append(dict(edge_world=to_world([*edge, z_n]).tolist(), radial_world=(Rm.T @ [*d_, 0]).tolist(),
                        tangent_world=(Rm.T @ [*t_, 0]).tolist(), width=P["PRY_W"], out=P["PRY_OUT"],
                        below=P["PRY_BELOW"], clear=P["CLEAR"]))
    body = body - mf.Manifold.batch_boolean(cut, mf.OpType.Add).transform(TW)

    # ---- 10. shaft bore with keyway + neck with the screw hole (world, vertical)
    bore = mf.CrossSection.circle(P["BORE_D"] / 2, 96)
    key = mf.CrossSection.square((P["KEY_R"], P["KEY_W"])).translate((0, -P["KEY_W"] / 2)).rotate(P["KEY_ANGLE"])
    bore_s = (bore + key).extrude(P["BORE_DEPTH"] + 1).translate((0, 0, -1))
    bore_s = bore_s + mf.Manifold.cylinder(2.2, P["BORE_D"] / 2 + 1.8, P["BORE_D"] / 2 - 0.2, 77).translate((0, 0, -1.07))
    screw = mf.Manifold.cylinder(P["NECK"] + 6, P["SCREW_D"] / 2, P["SCREW_D"] / 2, 48).translate((0, 0, P["BORE_DEPTH"] - 3))
    body = body - bore_s - screw

    # ---- 11. gear cap, cut out of the same solid (top frame, then moved to the cap frame: origin c_l)
    solid_t = solid.transform(np.c_[Rm, -Rm @ piv])
    lid_p = Polygon(c_l + (r_lid - P["CLEAR"])[:, None] * DIRS)
    lid = solid_t ^ edge_loft(-P["CLEAR"], -P["EDGE_CHAMFER"]) ^ above(seat)
    lid = lid - (prism(lid_p.buffer(-P["SEAT_BAND"], join_style=1), -20, 12) ^ below(lambda x, y: seat(x, y) + P["SEAT_RELIEF"]))
    for u in undercut: lid = lid - (u ^ below(lambda x, y: seat(x, y) + P["PRY_UNDERCUT"]))
    # centring ribs: start 0.5 mm above the underside (lead-in) and stop below the chamfer
    for ang in P["RIBS"]:
        i = int(round(ang / 360 * NT)) % NT; e_ = c_l + DIRS[i] * (r_lid[i] - P["CLEAR"])
        rib = Point(*(e_ - 0.62 * DIRS[i])).buffer(0.62 + P["RIB_H"]).difference(lid_p.buffer(-0.5))
        lid = lid + (prism(rib, -20, float(surface(e_)[0]) - P["EDGE_CHAMFER"] - 0.15) ^ above(lambda x, y: seat(x, y) + 0.5))
    skirt_out = throat_t.buffer(-P["CLEAR"], join_style=1)
    skirt_in = skirt_out.buffer(-P["SKIRT_T"], join_style=1)
    inner_cs = poly_cs(skirt_in)
    # snap ridge: lead-in ramp, land, back ramp. The back ramp touches the catch edge PRELOAD above its free position
    z_back = z_catch + P["PRELOAD"] - P["SNAP_BACK_H"] * (1 - P["CLEAR"] / P["SNAP"])
    z_land = z_back - P["SNAP_LAND"]; zb = z_land - P["SNAP_LEAD_H"]            # zb = tip of the tabs
    ridge = offset_loft(skirt_out, c_o, [(zb, -0.3), (z_land, P["SNAP"]), (z_back, P["SNAP"]), (z_back + P["SNAP_BACK_H"] * 1.1, -0.1 * P["SNAP"])])
    skirt = (ridge + poly_cs(skirt_out).extrude(12 - z_land).translate((0, 0, z_land))) - inner_cs.extrude(30).translate((0, 0, -15))
    nf = int(round(P["SKIRT_FILLET"] / 0.2))                     # stepped fillet at the root of the tabs, inner side
    for k in range(nf):
        f = (0.2 * (k + 1))
        skirt = skirt + (prism(skirt_in.buffer(0.05).difference(skirt_in.buffer(-f, join_style=1)), -20, 12)
                         ^ above(lambda x, y, k=k: seat(x, y) - P["SKIRT_FILLET"] + 0.2 * k))
    for k in range(P["N_SLOTS"]):                                # flex slots -> independent tabs
        slot = mf.Manifold.cube((40, 1.2, 40)).translate((0, -0.6, -40)).rotate((0, 0, 360 * k / P["N_SLOTS"] + 21.7))
        skirt = skirt - slot.translate((c_o[0], c_o[1], 12))
    ins = lid + (skirt ^ below(lambda x, y: seat(x, y) + 0.6))
    art0, text_h, art_box = gear_art(affinity.translate(lid_p, -c_l[0], -c_l[1]))
    art = affinity.translate(art0, *c_l)
    inlay = solid_t ^ prism(art, -20, 12) ^ above(lambda x, y: palm(x, y) - P["ENGRAVE"])
    ins = ins - (prism(art, -20, 12) ^ above(lambda x, y: palm(x, y) - P["ENGRAVE"]))      # taller than the inlay: no coincident faces

    body = max(body.decompose(), key=lambda p: p.volume())   # drop zero-volume slivers
    ins = max(ins.decompose(), key=lambda p: p.volume())
    for nm, mm in (("body", body), ("cap", ins)):
        print(nm, "parts", [round(p.volume(), 2) for p in mm.decompose()], "genus", mm.genus(), "status", mm.status())

    # ---- 12. outputs
    OUT = "output/v%02d" % V
    os.makedirs(OUT, exist_ok=True)
    bt = to_clean_tm(body, "body")
    it, nt = (to_clean_tm(x.translate((-c_l[0], -c_l[1], 0)), n) for x, n in ((ins, "cap"), (inlay, "numbers inlay")))
    bt.export(f"{OUT}/knob_body_v{V:02d}.stl")
    it.export(f"{OUT}/gear_insert_v{V:02d}.stl")
    nt.export(f"{OUT}/gear_numbers_inlay_v{V:02d}.stl")
    ins_T = np.eye(4); ins_T[:3, :3] = Rm.T; ins_T[:3, 3] = to_world([c_l[0], c_l[1], 0.0])
    it_pos = it.copy(); it_pos.apply_transform(ins_T)
    trimesh.util.concatenate([bt, it_pos]).export(f"{OUT}/assembled_preview_v{V:02d}.stl")
    ip = it.copy(); ip.apply_translation([-ip.bounds[0, 0] + bt.bounds[1, 0] + 8, -ip.centroid[1], -ip.bounds[0, 2]])
    trimesh.util.concatenate([bt, ip]).export(f"{OUT}/knob_and_insert_v{V:02d}.stl")
    hb, lb = head_t.bounds, lid_p.bounds
    bx, by = lb[2] - lb[0], lb[3] - lb[1]
    art_c = [float(art.centroid.x), float(0.5 * (art_box[1] + art_box[3]) + c_l[1])]
    meta = dict(version=V, insert_axis=nP.tolist(), insert_transform=ins_T.tolist(),
                top_plane=dict(apex_mm=A, centre=[0.0, float(piv[1])], tilt_deg=F["tilt"], normal=nP.tolist()),
                lid_mm=[bx, by], lid_outline=np.round(np.asarray(lid_p.exterior.coords) - c_l, 3).tolist(),
                snap=dict(tabs=P["N_SLOTS"], thickness=P["SKIRT_T"], length=T + P["SNAP_BACK_H"],
                          width=throat_t.exterior.length / P["N_SLOTS"] - 1.2, deflection=P["SNAP"] - P["CLEAR"],
                          lead_deg=float(np.degrees(np.arctan((P["SNAP"] + 0.3) / P["SNAP_LEAD_H"]))),
                          back_deg=float(np.degrees(np.arctan(P["SNAP"] / P["SNAP_BACK_H"])))),
                far_edge_world=to_world([0.0, c_l[1] - r_lid[3 * NT // 4], float(palm(0.0, c_l[1] - r_lid[3 * NT // 4])) - 1.0]).tolist(),
                text_height_mm=text_h, pry_slots=pry, lid_thickness=L, engrave=P["ENGRAVE"],
                palm_coef=coef.tolist(), lid_centre=c_l.tolist(), opening_edges_y=[float(y) for y in ys], art_wkt=art0.wkt,
                head_outline_centre=[float(0.5 * (hb[0] + hb[2])), float(0.5 * (hb[1] + hb[3]))],
                head_centroid=[head_t.centroid.x, head_t.centroid.y], art_centre=art_c)
    json.dump(meta, open(f"{OUT}/meta.json", "w"), indent=1)

    # ---- report
    print("body: watertight", bt.is_watertight, "vol cm3 %.1f" % (bt.volume / 1000), "bounds", bt.bounds.round(1).tolist())
    print("cap: watertight", it.is_watertight, "vol cm3 %.1f" % (it.volume / 1000), "bounds", it.bounds.round(1).tolist())
    print("cap %.1f x %.1f mm, numbers %.2f mm high" % (bx, by, text_h))
    print("centres along y (top frame): head bbox %.2f, head centroid %.2f, cap centroid %.2f, cap bbox %.2f, numbers %.2f"
          % (meta["head_outline_centre"][1], head_t.centroid.y, c_l[1], 0.5 * (lb[1] + lb[3]), art_c[1]))
    pt = to_top([0, 0, z_seat + 26])[:2]
    print("screw opening: vertical access radius around the axis %.1f mm" % throat_t.exterior.distance(Point(pt)))


def gear_art(lid_p):
    """Largest gear pattern (numbers joined by an H gate, as on the original cap) that fits inside the cap."""
    fp = FontProperties(family="DejaVu Sans", weight="bold")
    avail = lid_p.buffer(-P["TEXT_MARGIN"]); g = P["GATE_H"] / 2
    for h in np.arange(P["TEXT_H_MAX"], 3.9, -0.25):
        digits = {ch: text_poly(ch, fp, h, 0, 0) for row in P["GEAR_ROWS"] for ch in row}
        wd = {ch: p.bounds[2] - p.bounds[0] for ch, p in digits.items()}
        ref_w = max(wd[r[0]] for r in P["GEAR_ROWS"])            # left column; a wider right column (R) would shift the whole pattern
        for r in P["GEAR_ROWS"]:
            if wd[r[-1]] > ref_w: digits[r[-1]] = affinity.scale(digits[r[-1]], ref_w / wd[r[-1]], 1, origin=(0, 0))
        wmax = max(p.bounds[2] - p.bounds[0] for p in digits.values())
        dx = wmax + P["COL_GAP"]; dy = g + P["GATE_GAP"] + h / 2
        shapes = [affinity.translate(digits[ch], (c - 1) * dx, dy * (1 - 2 * r))
                  for r, row in enumerate(P["GEAR_ROWS"]) for c, ch in enumerate(row)]
        if all(avail.contains(s) for s in shapes): break
    lw = P["GATE_W"]; e = g - lw / 2
    gate = [LineString([(-dx, 0), (dx, 0)])] + [LineString([(x, -e), (x, e)]) for x in (-dx, 0, dx)]
    shapes += [l.buffer(lw / 2, cap_style=1) for l in gate]
    art = unary_union(shapes).buffer(0.02).buffer(-0.02).simplify(0.02)
    return art, float(h), (-dx, -dy - h / 2, dx, dy + h / 2)


def text_poly(s, fp, h, x, y):
    tp = TextPath((0, 0), s, size=300.0, prop=fp)            # large size: smooth curves
    polys = [Polygon(p) for p in tp.to_polygons() if len(p) > 2]
    res = Polygon()
    for p in sorted(polys, key=lambda p: -p.area):          # even-odd composition
        p = p.buffer(0)
        res = res.difference(p) if res.contains(p) else res.union(p)
    minx, miny, maxx, maxy = res.bounds
    sc = h / (maxy - miny)
    res = affinity.scale(res, sc, sc, origin=(0, 0))
    minx, miny, maxx, maxy = res.bounds
    return affinity.translate(res, x - (minx + maxx) / 2, y - (miny + maxy) / 2)


if __name__ == "__main__":
    main()
