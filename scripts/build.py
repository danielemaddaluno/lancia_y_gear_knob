"""Build the restored gear-knob body and the snap-in gear insert (current version).

Run:  .venv/bin/python scripts/analyze.py   (once: scale + axis of the scan -> build/profiles_raw.npz)
      .venv/bin/python scripts/build.py
Output (NN = P["VERSION"]):
  output/vNN/knob_and_insert_vNN.stl    both parts laid out for printing
  output/vNN/knob_body_vNN.stl          body only
  output/vNN/gear_insert_vNN.stl        insert only
  output/vNN/assembled_preview_vNN.stl  insert mounted in the body (visual check only, do not print)
  output/vNN/meta.json                  insert axis + top-plane data (used by simulate.py / comfort.py / render.py)

World frame, mm: Z up, shaft/cylinder axis at x = y = 0, bottom of the knob at z = 0.

v04 method (restores the ORIGINAL top ergonomics of the scan):
  * The rim of the original knob lies on a plane tilted ~11 deg ("top plane"), apex ~85.5 mm above the base.
    It is fitted from the scan as an upper envelope (wear only removes material).
  * The scan is re-sliced with a family of planes that tilt smoothly from horizontal (stem) to the top plane
    (head); every slice is smoothed (chip filling + Fourier low-pass) and the stack is smoothed along its axis.
  * Above TOP_JUNCTION (top-plane frame) the worn part is rebuilt analytically, per azimuth: scan wall
    extrapolated upward, original top slope (fitted per azimuth) rising to the opening edge (apex),
    shoulder rounded with SHOULDER_R.
  * The insert pocket = the original opening at the apex (made 180 deg symmetric), lid flush with the apex,
    sitting on a ledge; the snap ridge catches under the ledge (see simulate.py).
"""
import json, os
import numpy as np, trimesh
import manifold3d as mf
from scipy.ndimage import gaussian_filter1d, maximum_filter1d, minimum_filter1d
from matplotlib.textpath import TextPath
from matplotlib.font_manager import FontProperties
from shapely.geometry import Polygon, MultiPolygon, LineString
from shapely import affinity
from shapely.ops import unary_union

# ------------------------------------------------------------------ PARAMETERS
P = dict(
    VERSION=5,           # output goes to output/vNN/ - bump for every new design iteration
    SCAN="input/hunyuan.stl",
    # --- head / top (v04)
    HEAD_CENTRE_Z=70.0,  # height of the section used to locate the head centre
    TILT_S=(44.0, 66.0), # slicing planes tilt from horizontal to the top plane between these heights
    TOP_JUNCTION=-10.0,  # top-plane frame: below = smoothed scan walls, above = reconstructed top
    SHOULDER_R=6.0,      # rounding radius of the outer shoulder (palm contact; worn area of the scan)
    SLOPE_RANGE=(0.12, 0.35),   # allowed top slope (tan) from the opening edge outwards
    WALL_SLOPE_RANGE=(-0.6, 0.2),
    EDGE_CHAMFER=0.6,    # chamfer at the opening edge (lip around the insert)
    OPENING_GROW=3.0,    # v05: insert opening enlarged by this much (mm per side) vs the original -> bigger numbers
    HEAD_Z=(44.0, 56.0), # above this band the head gets extra smoothing
    HEAD_K=5, HEAD_SIGMA=7.0,
    # --- stem / shaft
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
    # --- insert
    CLEAR=0.20,          # radial clearance insert / pocket
    LID_T=2.6,           # lid thickness at the edge
    DOME=1.4,            # extra crown at the centre (soft for the palm)
    LEDGE=1.4,           # width of the step in the cup the lid rests on
    LEDGE_T=3.0,         # thickness of that step (snap ridge catches under it)
    SKIRT_T=1.2,
    N_SLOTS=8,
    SNAP=0.45,           # snap ridge protrusion (radial interference = SNAP - CLEAR)
    SNAP_LAND=0.3,
    SNAP_BACK_H=0.8,     # v05: height of the ridge back ramp (0.8 for 0.45 -> ~29 deg from the axis): pops out easily
    RELIEF=0.5,          # v05: groove under the ledge, wider than the snap ridge by this much (clean click)
    PRY_ANGLES=(0.0, 180.0),  # v05: screwdriver notches at the lid edge (deg, top frame, around the opening centre)
    PRY_W=5.0,           # notch width (tangential)
    PRY_OUT=1.8,         # notch depth into the lip, from the pocket edge
    PRY_BELOW=0.8,       # notch floor below the lid underside: the blade tip gets under the lid
    ENGRAVE=0.8,         # depth of engraved numbers / gate
    TEXT_H_MAX=9.0,      # numbers are auto-sized to fit the lid (largest that fits, up to this)
    TEXT_MARGIN=0.8,
    COL_GAP=1.2,         # gap between number columns
    GATE_W=0.9,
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


def prism(poly, z0, z1):
    return poly_cs(poly).extrude(z1 - z0).translate((0, 0, z0))


# ------------------------------------------------------------------ scan analysis
def load_scan():
    d = np.load("build/profiles_raw.npz")
    S, c0 = float(d["S"]), d["c0"]
    m = trimesh.load(P["SCAN"])
    m.apply_translation([-c0[0], -c0[1], 0]); m.apply_scale(S)
    return m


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


# ------------------------------------------------------------------ main
def main():
    m = load_scan()
    L, T = P["LID_T"], P["LEDGE_T"]
    V = P["VERSION"]

    # ---- 1. original top plane and its frame
    hc = head_centre(m)
    (A, B, C), res = fit_top_plane(m, hc)
    nP = unit([-B, -C, 1.0]); e1P, e2P = plane_axes(nP)
    Rm = np.vstack([e1P, e2P, nP]); piv = np.array([hc[0], hc[1], A])
    to_top = lambda X: (np.asarray(X) - piv) @ Rm.T
    to_world = lambda Q: np.asarray(Q) @ Rm + piv
    s_of = lambda zt: A + zt / nP[2]
    tilt_deg = np.degrees(np.arccos(nP[2]))
    print("top plane: apex %.2f mm at head centre (%.2f, %.2f), tilt %.1f deg towards azimuth %.0f deg, fit residual %.2f..%.2f"
          % (A, hc[0], hc[1], tilt_deg, np.degrees(np.arctan2(C, B)), res.min(), res.max()))

    # ---- 2. original opening and top slope (top-plane frame)
    sec_top = lambda zt: section_polys(m, nP, piv + zt * nP, e1P, e2P)
    zs_open = [-4.0, -3.0, -2.0, -1.5]
    inners = [outer_inner(sec_top(z))[1] for z in zs_open]
    c_t = np.array(inners[2].centroid.coords[0])
    r_lv = np.array([polar(np.asarray(p.exterior.coords)[:-1], c_t, outer=False) for p in inners])
    fit = np.polyfit(zs_open, r_lv, 1)                          # per azimuth, extrapolate to the apex
    r0 = lowpass(fit[0] * 0 + fit[1], 6)
    r_sym = 0.5 * (r0 + np.roll(r0, NT // 2))                   # 180 deg symmetric opening

    # top slope per azimuth from dense surface samples (upper envelope); wear only makes it steeper,
    # so azimuths steeper than the median are capped at the median -> uniform "as new" top
    smp, _ = trimesh.sample.sample_surface_even(m, 200000, seed=1)
    Vt = to_top(smp); Vt = Vt[(Vt[:, 2] > -8) & (Vt[:, 2] < 0.5)]
    q = Vt[:, :2] - c_t; slope = np.full(NT, np.nan)
    for i, d in enumerate(DIRS):
        r = q @ d; off = np.abs(q @ np.array([-d[1], d[0]]))
        b = (off < 1.0) & (r > r_sym[i] + 1.0) & (r < r_sym[i] + 6.0)
        if b.sum() < 3: continue
        rb, zb = r[b], Vt[b, 2]; env = []
        for b0 in np.arange(r_sym[i] + 1.0, r_sym[i] + 6.0, 0.5):
            kk = (rb >= b0) & (rb < b0 + 0.5)
            if kk.any(): env.append((rb[kk][np.argmax(zb[kk])] - r_sym[i], zb[kk].max()))
        if len(env) >= 3:
            env = np.array(env); slope[i] = -np.sum(env[:, 1] * env[:, 0]) / np.sum(env[:, 0] ** 2)
    slope_raw = np.where(np.isnan(slope), np.nanmedian(slope), slope)
    slope = np.clip(lowpass(np.minimum(slope_raw, np.median(slope_raw)), 2), *P["SLOPE_RANGE"])

    # insert pocket: original opening grown by OPENING_GROW; lid top flush with the lip at the new edge
    pocket_t = Polygon(c_t + (r_sym + P["OPENING_GROW"])[:, None] * DIRS)   # top frame, xy
    z_lid = -float(np.median(slope)) * P["OPENING_GROW"]       # lid top edge (top frame z)
    z_ledge = z_lid - L                                         # ledge top = lid underside
    z_cav = z_ledge - T                                         # ledge underside (snap catches here)

    # ---- 3. slice the scan with planes tilting from horizontal to the top plane
    s_j, s_c = s_of(P["TOP_JUNCTION"]), s_of(z_cav - 0.3)   # cavity ends 0.3 mm inside the relief groove
    lv = np.arange(0.6, s_c, 0.5)
    lv = np.sort(np.r_[lv[(abs(lv - s_j) > 0.15) & (abs(lv - s_c) > 0.15)], s_j, s_c])
    levels = []
    for s in lv:
        w = smoothstep((s - P["TILT_S"][0]) / (P["TILT_S"][1] - P["TILT_S"][0]))
        n = tilt(w, nP); e1, e2 = plane_axes(n); o = np.array([hc[0], hc[1], s])
        outer, inner = outer_inner(section_polys(m, n, o, e1, e2))
        lev = dict(s=s, n=n, e1=e1, e2=e2, o=o)
        co = np.array(outer.centroid.coords[0]); lev.update(co=co, ro=polar(np.asarray(outer.exterior.coords)[:-1], co))
        if inner is not None and s > 30:
            ci = np.array(inner.centroid.coords[0])
            lev.update(ci=ci, ri=polar(np.asarray(inner.exterior.coords)[:-1], ci, outer=False))
        levels.append(lev)
    to3d = lambda lev, xy: lev["o"] + xy[:, :1] * lev["e1"] + xy[:, 1:2] * lev["e2"]
    to2d = lambda lev, X: np.c_[(X - lev["o"]) @ lev["e1"], (X - lev["o"]) @ lev["e2"]]

    # ---- 4. outer wall up to the junction (smoothed scan)
    OL = [l for l in levels if l["s"] <= s_j + 1e-6]
    s_o = np.array([l["s"] for l in OL])
    ro = np.array([l["ro"] for l in OL]); co = np.array([l["co"] for l in OL])
    ro_s = gaussian_filter1d(smooth_profiles(ro), 3.0, axis=0, mode="nearest")
    ro_h = gaussian_filter1d(smooth_profiles(ro, close_w=21, K=P["HEAD_K"]), P["HEAD_SIGMA"], axis=0, mode="nearest")
    wh = smoothstep((s_o - P["HEAD_Z"][0]) / (P["HEAD_Z"][1] - P["HEAD_Z"][0]))[:, None]
    ro_s = (1 - wh) * ro_s + wh * ro_h
    co_s = gaussian_filter1d(co, 4.0, axis=0, mode="nearest")
    wc = smoothstep((s_o - P["CYL_TOP"]) / P["BLEND"])[:, None]
    outer_rings, outer2d = [], []
    for k, l in enumerate(OL):
        scan = ring_xy(co_s[k], ro_s[k])
        cyl = ring_xy(-hc, np.full(NT, P["CYL_R"]))          # stem planes are horizontal: axis at (-hc)
        xy = (1 - wc[k]) * cyl + wc[k] * scan
        outer2d.append(xy); outer_rings.append(to3d(l, xy))

    # ---- 5. reconstructed top: wall extrapolation, original top slope, rounded shoulder
    zj = P["TOP_JUNCTION"]
    WL = [k for k, l in enumerate(OL) if l["s"] >= s_of(zj - 4.0) - 1e-6]
    zw = np.array([(OL[k]["s"] - A) * nP[2] for k in WL])
    rw = np.array([polar(to_top(outer_rings[k])[:, :2], c_t) for k in WL])
    r_j = rw[-1]
    sw = np.clip(lowpass(np.polyfit(zw, rw, 1)[0], 6), *P["WALL_SLOPE_RANGE"])

    Rf = P["SHOULDER_R"]
    z_top = np.round(np.arange(zj + 0.25, 1.0 + 1e-6, 0.25), 4)
    rz = np.zeros((len(z_top), NT))
    for i in range(NT):
        ri_, s_, rj_, w_ = r_sym[i], slope[i], r_j[i], sw[i]
        zs = (ri_ - rj_ + w_ * zj) / (w_ + 1 / s_); rs = ri_ - zs / s_      # wall meets top line
        zlo = zj - 10
        omega = Polygon([(-5, zlo), (rj_ + w_ * (zlo - zj), zlo), (rs, zs), (-5, s_ * (ri_ + 5))])
        omega = omega.buffer(-Rf, quad_segs=32).buffer(Rf, quad_segs=32)
        for k, z in enumerate(z_top):
            seg = omega.intersection(LineString([(-10, z), (100, z)]))
            rz[k, i] = seg.bounds[2]
    top_rings = []
    for k, z in enumerate(z_top):
        xy = c_t + rz[k][:, None] * DIRS
        cc = Polygon(xy).centroid.coords[0]
        xy = ring_xy(cc, polar(xy, np.array(cc)))
        top_rings.append(to_world(np.c_[xy, np.full(NT, z)]))

    bottom = np.c_[ring_xy((0, 0), np.full(NT, P["CYL_R"] - 0.6)), np.zeros(NT)]
    outer = loft(np.array([bottom] + outer_rings + top_rings))

    # ---- 6. cavity (smoothed scan) up to the ledge, with minimum wall
    IL = [l for l in levels if "ri" in l]
    ri = gaussian_filter1d(smooth_profiles(np.array([l["ri"] for l in IL])), 3.0, axis=0, mode="nearest")
    ci = gaussian_filter1d(np.array([l["ci"] for l in IL]), 4.0, axis=0, mode="nearest")
    z_lv = {k: (l["s"] - A) * nP[2] for k, l in enumerate(levels)}
    cav_rings = []
    for k, l in enumerate(IL):
        xy = ring_xy(ci[k], np.maximum(ri[k], 0.5))
        if l["s"] <= s_j + 1e-6:
            o2 = outer2d[[j for j, ll in enumerate(OL) if ll is l][0]]
        else:
            zt = (l["s"] - A) * nP[2]
            o2 = to2d(l, top_rings[int(np.argmin(abs(z_top - zt)))])
        lim = Polygon(o2).buffer(-P["MIN_WALL"]); ip = Polygon(xy).buffer(0)
        if not lim.contains(ip):
            ip = largest(ip.intersection(lim)); c2 = np.array(ip.centroid.coords[0])
            xy = ring_xy(c2, polar(np.asarray(ip.exterior.coords)[:-1], c2))
        cav_rings.append(to3d(l, xy))
    floor_z = IL[0]["s"]
    cav = loft(np.array(cav_rings))
    body = outer - cav

    # ---- 7. pocket (lid) + ledge + throat + relief groove + screwdriver notches, built in the top frame
    TW = np.c_[Rm.T, piv]                                      # top frame -> world (3x4)
    throat_t = pocket_t.buffer(-P["LEDGE"], join_style=1)
    n_lead, n_back = 8, int(round(P["SNAP_BACK_H"] / 0.1))
    ridge_h = n_lead * 0.1 + P["SNAP_LAND"] + n_back * 0.1
    cut = [prism(pocket_t, z_ledge, 8.0), prism(throat_t, z_cav - 1.5, 8.0),
           prism(throat_t.buffer(P["SNAP"] - P["CLEAR"] + P["RELIEF"], join_style=1), z_cav - ridge_h - 0.8, z_cav)]
    nch = int(round(P["EDGE_CHAMFER"] / 0.1))
    for i in range(nch):                                        # 45 deg stepped chamfer at the lip
        cut.append(prism(pocket_t.buffer(0.1 * (i + 1), join_style=1), z_lid - P["EDGE_CHAMFER"] + 0.1 * i, 8.0))
    r_edge = polar(np.asarray(pocket_t.exterior.coords)[:-1], c_t)
    pry = []
    for ang in P["PRY_ANGLES"]:
        i = int(round(ang / 360 * NT)) % NT; d_ = DIRS[i]; t_ = np.array([-d_[1], d_[0]])
        r0_, r1_ = r_edge[i] - P["LEDGE"] - 0.5, r_edge[i] + P["PRY_OUT"]
        hw = P["PRY_W"] / 2
        quad = Polygon([c_t + d_ * r0_ - t_ * hw, c_t + d_ * r1_ - t_ * hw, c_t + d_ * r1_ + t_ * hw, c_t + d_ * r0_ + t_ * hw])
        cut.append(prism(quad, z_ledge - P["PRY_BELOW"], 8.0))
        pry.append(dict(edge_world=to_world([*(c_t + d_ * r_edge[i]), z_ledge - P["PRY_BELOW"]]).tolist(),
                        radial_world=(Rm.T @ [d_[0], d_[1], 0]).tolist(), tangent_world=(Rm.T @ [t_[0], t_[1], 0]).tolist(),
                        width=P["PRY_W"], out=P["PRY_OUT"], below=P["PRY_BELOW"], clear=P["CLEAR"]))
    body = body - mf.Manifold.batch_boolean(cut, mf.OpType.Add).transform(TW)

    # ---- 8. shaft bore with keyway + screw hole (world, vertical)
    bore = mf.CrossSection.circle(P["BORE_D"] / 2, 96)
    key = mf.CrossSection.square((P["KEY_R"], P["KEY_W"])).translate((0, -P["KEY_W"] / 2)).rotate(P["KEY_ANGLE"])
    bore_s = (bore + key).extrude(P["BORE_DEPTH"] + 1).translate((0, 0, -1))
    bore_s = bore_s + mf.Manifold.cylinder(2.2, P["BORE_D"] / 2 + 1.8, P["BORE_D"] / 2 - 0.2, 77).translate((0, 0, -1.07))
    screw = mf.Manifold.cylinder(80, P["SCREW_D"] / 2, P["SCREW_D"] / 2, 48).translate((0, 0, 5))
    seat = mf.Manifold.cylinder(20, P["SCREW_HEAD_D"] / 2, P["SCREW_HEAD_D"] / 2, 64).translate((0, 0, floor_z + 0.53))   # off the 0.5 mm slice grid: no coincident vertices
    body = body - bore_s - screw - seat

    # ---- 9. insert (lid flush with the lip, short skirt through the throat, snap ridge under the ledge)
    pocket0 = affinity.translate(pocket_t, -c_t[0], -c_t[1])
    lid_p = pocket0.buffer(-P["CLEAR"], join_style=1)
    skirt_out = pocket0.buffer(-P["LEDGE"] - P["CLEAR"], join_style=1)
    skirt_in = skirt_out.buffer(-P["SKIRT_T"], join_style=1)
    back = [P["SNAP"] * (1 - (k + 1) / (n_back + 1)) - 0.01 for k in range(n_back)]
    n_free = sum(o < P["CLEAR"] for o in back)                 # back-ramp steps inside the clearance gap never grip
    D = T + 0.05 + ridge_h - 0.1 * n_free                       # first gripping step sits just below the ledge
    inner_cs = poly_cs(skirt_in)
    parts = [prism(lid_p, 0, L), (poly_cs(skirt_out) - inner_cs).extrude(D + 0.01).translate((0, 0, -D))]
    zc, prof = -D, []
    for k in range(n_lead): prof.append((-0.3 + (P["SNAP"] + 0.3) * (k + 1) / n_lead, 0.1))
    prof.append((P["SNAP"], P["SNAP_LAND"]))
    for o in back: prof.append((o, 0.1))
    for off, hgt in prof:
        if off > 0:
            parts.append((poly_cs(skirt_out.buffer(off, join_style=1)) - inner_cs).extrude(hgt).translate((0, 0, zc)))
        zc += hgt
    ins = mf.Manifold.batch_boolean(parts, mf.OpType.Add)
    ins = ins - (poly_cs(lid_p.buffer(5)) - poly_cs(skirt_out.buffer(-0.3, join_style=1))).extrude(0.3).translate((0, 0, -D - 0.01))
    for k in range(P["N_SLOTS"]):                               # flex slots -> independent tabs
        slot = mf.Manifold.cube((40, 1.2, D + 0.1)).translate((0, -0.6, -D - 0.1)).rotate((0, 0, 360 * k / P["N_SLOTS"] + 21.7))
        ins = ins - slot
    bx, by = lid_p.bounds[2] - lid_p.bounds[0], lid_p.bounds[3] - lid_p.bounds[1]
    a, b = bx / 2, by / 2
    art, text_h = gear_art(lid_p)
    ins = ins - prism(art, L - P["ENGRAVE"], L + 1)
    ins = ins.refine_to_length(0.8).warp_batch(lambda v: _dome(v, a, b, L - P["ENGRAVE"]))

    body = max(body.decompose(), key=lambda p: p.volume())   # drop zero-volume slivers
    ins = max(ins.set_tolerance(0.005).decompose(), key=lambda p: p.volume())
    for nm, mm in (("body", body), ("insert", ins)):
        print(nm, "parts", [round(p.volume(), 2) for p in mm.decompose()], "genus", mm.genus(), "status", mm.status())

    # ---- 10. outputs
    OUT = "output/v%02d" % V
    os.makedirs(OUT, exist_ok=True)
    bt, it = to_tm(body), to_tm(ins)
    bt.export(f"{OUT}/knob_body_v{V:02d}.stl")
    it.export(f"{OUT}/gear_insert_v{V:02d}.stl")
    ins_T = np.eye(4); ins_T[:3, :3] = Rm.T; ins_T[:3, 3] = to_world([c_t[0], c_t[1], z_ledge])
    it_pos = it.copy(); it_pos.apply_transform(ins_T)
    trimesh.util.concatenate([bt, it_pos]).export(f"{OUT}/assembled_preview_v{V:02d}.stl")
    ip = it.copy(); ip.apply_translation([-ip.bounds[0, 0] + bt.bounds[1, 0] + 8, -ip.centroid[1], -ip.bounds[0, 2]])
    trimesh.util.concatenate([bt, ip]).export(f"{OUT}/knob_and_insert_v{V:02d}.stl")
    meta = dict(version=V, insert_axis=nP.tolist(), insert_transform=ins_T.tolist(),
                top_plane=dict(apex_mm=A, centre=hc.tolist(), tilt_deg=tilt_deg, normal=nP.tolist()),
                lid_mm=[bx, by], text_height_mm=text_h, pry_slots=pry, lid_thickness=L, engrave=P["ENGRAVE"], dome=P["DOME"])
    json.dump(meta, open(f"{OUT}/meta.json", "w"), indent=1)

    # ---- report
    print("body: watertight", bt.is_watertight, "vol cm3 %.1f" % (bt.volume / 1000), "bounds", bt.bounds.round(1).tolist())
    print("insert: watertight", it.is_watertight, "bounds", it.bounds.round(1).tolist())
    print("cavity floor z %.1f, lid %.1f x %.1f mm, numbers %.2f mm high" % (floor_z, bx, by, text_h))
    print("top slope tan %.2f..%.2f (%.0f..%.0f deg), wall slope %.2f..%.2f"
          % (slope.min(), slope.max(), np.degrees(np.arctan(slope.min())), np.degrees(np.arctan(slope.max())), sw.min(), sw.max()))
    # screwdriver / screw head access: vertical axis through the tilted throat
    zt_l = z_cav
    xw = np.array([0, 0, piv[2] + (zt_l + nP[0] * piv[0] + nP[1] * piv[1]) / nP[2]])
    pt = to_top(xw)[:2]
    from shapely.geometry import Point
    mrr = throat_t.minimum_rotated_rectangle.exterior.coords
    tw = min(np.hypot(*np.subtract(mrr[1], mrr[0])), np.hypot(*np.subtract(mrr[2], mrr[1])))
    print("screw axis inside throat: %s, margin to throat edge %.1f mm; throat min width %.1f mm vs screw head %.1f mm"
          % (throat_t.contains(Point(pt)), throat_t.exterior.distance(Point(pt)), tw, P["SCREW_HEAD_D"]))
    print("lid top edge z_top %.2f (lip), ledge %.2f, snap catch %.2f; ridge back ramp %.0f deg from axis"
          % (z_lid, z_ledge, z_cav, np.degrees(np.arctan(P["SNAP"] / P["SNAP_BACK_H"]))))


def gear_art(lid_p):
    """Largest gear layout (numbers + small H gate) that fits inside the lid."""
    fp = FontProperties(family="DejaVu Sans", weight="bold")
    avail = lid_p.buffer(-P["TEXT_MARGIN"])
    for h in np.arange(P["TEXT_H_MAX"], 3.9, -0.25):
        digits = {ch: text_poly(ch, fp, h, 0, 0) for row in P["GEAR_ROWS"] for ch in row}
        wmax = max(p.bounds[2] - p.bounds[0] for p in digits.values())
        dx = wmax + P["COL_GAP"]; g = max(2.4, 0.35 * h); dy = h / 2 + g / 2
        shapes = [affinity.translate(digits[ch], (c - 1) * dx, dy * (1 - 2 * r))
                  for r, row in enumerate(P["GEAR_ROWS"]) for c, ch in enumerate(row)]
        if all(avail.contains(s) for s in shapes): break
    lw = P["GATE_W"]; tick = g / 2 - 0.6
    gate = [LineString([(-dx, 0), (dx, 0)])] + [LineString([(x, -tick), (x, tick)]) for x in (-dx, 0, dx)]
    shapes += [l.buffer(lw / 2, cap_style=1) for l in gate]
    return unary_union(shapes).buffer(0.02).buffer(-0.02).simplify(0.03), float(h)


def _dome(v, a, b, L):
    v = np.array(v, copy=True)
    top = v[:, 2] > L - 1e-3          # top skin (incl. engraving floor) moves rigidly in z
    u = np.clip(1 - (v[:, 0] / a) ** 2 - (v[:, 1] / b) ** 2, 0, 1)
    v[top, 2] += P["DOME"] * (1 - (1 - u[top]) ** 2)   # smooth crown, zero slope at centre
    return v


def text_poly(s, fp, h, x, y):
    tp = TextPath((0, 0), s, size=1.0, prop=fp)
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
