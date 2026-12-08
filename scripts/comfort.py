"""Palm-comfort test of the knob top, using the ORIGINAL scan (input/hunyuan.stl) as the ergonomic reference.

Usage: .venv/bin/python scripts/comfort.py [v01 v02 ...]      (default: every output/vNN)
Writes reports/comfort_test.md and reports/comfort_test.png.

All comparisons are made in the frame of the original top plane (fitted on the scan rim: apex ~85.5 mm,
tilted ~11 deg). The scan has no insert (it was removed before scanning): for the original we assume a flat
insert flush with the opening edge, like the reference insert in input/Pomello Lancia.stl.

Metrics
 1. Top geometry: apex height above the knob base, tilt of the rim plane (fitted on the body only).
 2. Palm-surface deviation: height map of the palm-facing surface (along the original top normal) minus the
    original, on the rim annulus (outside the opening).  + = more material than the worn original.
 3. Flank deviation: outer radius of the head minus the original, 10-30 mm below the apex.
 4. Palm contact: rigid cupped palm (radius PALM_R) over a soft-tissue layer (Winkler, stiffness K_TISSUE),
    pressed with F newtons along two directions (normal to the original top, and vertical). Reports contact
    area, peak and mean pressure and the offset of the centre of pressure. Larger area and lower peak = more
    comfortable. This is a simple comparative model, not a validated biomechanical simulation.
"""
import sys, glob, json, os
import numpy as np, trimesh, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from shapely.geometry import Polygon
from shapely import contains_xy

sys.path.insert(0, os.path.dirname(__file__))
import build as B

PALM_R = 60.0          # mm, curvature of the cupped palm
K_TISSUE = 0.005       # N/mm^3  (soft tissue E ~50 kPa over ~10 mm)
LOADS = (20.0, 60.0)   # N: hand resting / pushing while shifting
CELL = 0.5             # mm, height-map resolution
HALF = 36.0            # mm, half size of the height-map window


def frame():
    m = B.load_scan()
    hc = B.head_centre(m)
    (A, Bc, C), _ = B.fit_top_plane(m, hc)
    nP = B.unit([-Bc, -C, 1.0]); e1, e2 = B.plane_axes(nP)
    return m, dict(A=A, hc=hc, nP=nP, R=np.vstack([e1, e2, nP]), piv=np.array([hc[0], hc[1], A]))


def opening(m, F):
    """Original insert opening at the apex (top frame)."""
    sec = lambda zt: B.section_polys(m, F["nP"], F["piv"] + zt * F["nP"], F["R"][0], F["R"][1])
    inn = B.outer_inner(sec(-1.5))[1]
    return inn


def heightmap(mesh, d, F, cap=None):
    """Max height along unit direction d of the surface, on a grid perpendicular to d centred on the head."""
    e1, e2 = B.plane_axes(d)
    pts, _ = trimesh.sample.sample_surface(mesh, 1_500_000, seed=0)
    if cap is not None:                     # flat insert flush with the opening (original only)
        g = np.arange(-20, 20, 0.25); X, Y = np.meshgrid(g, g); xy = np.c_[X.ravel(), Y.ravel()]
        xy = xy[contains_xy(cap, xy[:, 0], xy[:, 1])]
        pts = np.vstack([pts, np.c_[xy, np.zeros(len(xy))] @ F["R"] + F["piv"]])
    c = F["piv"]
    q = pts - c; u, v, h = q @ e1, q @ e2, q @ d
    n = int(2 * HALF / CELL)
    iu = np.floor((u + HALF) / CELL).astype(int); iv = np.floor((v + HALF) / CELL).astype(int)
    ok = (iu >= 0) & (iu < n) & (iv >= 0) & (iv < n)
    H = np.full(n * n, -np.inf)
    np.maximum.at(H, iv[ok] * n + iu[ok], h[ok])
    H = H.reshape(n, n)
    H[np.isinf(H)] = np.nan
    return H


def palm_contact(H, F_target):
    n = H.shape[0]; g = (np.arange(n) + 0.5) * CELL - HALF
    U, V = np.meshgrid(g, g)
    # palm centred on the highest point region (centroid of the top 2 mm)
    top = np.nan_to_num(H, nan=-1e9)
    sel = top > np.nanmax(H) - 2.0
    u0, v0 = U[sel].mean(), V[sel].mean()
    shape = -((U - u0) ** 2 + (V - v0) ** 2) / (2 * PALM_R)
    hk = np.nan_to_num(H, nan=-1e9)
    def force(z0):
        d = np.maximum(hk - (z0 + shape), 0); return K_TISSUE * d.sum() * CELL ** 2, d
    lo, hi = np.nanmax(H) - 30, np.nanmax(H)
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if force(mid)[0] > F_target: lo = mid
        else: hi = mid
    f, d = force(0.5 * (lo + hi))
    p = K_TISSUE * d                                  # N/mm^2
    area = (p > 0).sum() * CELL ** 2
    cop = (np.array([(p * U).sum(), (p * V).sum()]) / p.sum()) if p.sum() > 0 else np.zeros(2)
    return dict(area_cm2=area / 100, peak_kPa=p.max() * 1000, mean_kPa=(f / area * 1000) if area else 0,
                cop_offset_mm=float(np.hypot(*(cop - [u0, v0]))), p=p)


def flank_dev(mesh, ref_rings, F, c_t):
    devs = []
    for zt, r_ref in ref_rings:
        o, _ = B.outer_inner(B.section_polys(mesh, F["nP"], F["piv"] + zt * F["nP"], F["R"][0], F["R"][1]))
        if o is None: continue
        r = B.polar(np.asarray(o.exterior.coords)[:-1], c_t)
        devs.append(r - r_ref)
    return np.array(devs)


def main():
    vers = sys.argv[1:] or sorted(os.path.basename(p) for p in glob.glob("output/v[0-9]*"))
    m, F = frame()
    cap = opening(m, F)
    c_t = np.array(cap.centroid.coords[0])
    cap_poly = Polygon(np.asarray(cap.exterior.coords))
    dirs = {"palm normal to original top": F["nP"], "palm vertical": np.array([0, 0, 1.0])}
    models = {"original (scan, flat insert assumed)": (m, m, cap_poly)}
    for v in vers:
        models[v] = (trimesh.load(glob.glob(f"output/{v}/assembled_preview_*.stl")[0]),
                     trimesh.load(glob.glob(f"output/{v}/knob_body_*.stl")[0]), None)
    # reference flank radii of the original
    ref_rings = []
    for zt in np.arange(-30, -9.9, 2.0):
        o, _ = B.outer_inner(B.section_polys(m, F["nP"], F["piv"] + zt * F["nP"], F["R"][0], F["R"][1]))
        ref_rings.append((zt, B.polar(np.asarray(o.exterior.coords)[:-1], c_t)))

    rows, maps = [], {}
    Href = None
    for name, (asm, body, capp) in models.items():
        res = dict(name=name)
        (A, Bc, C), _ = B.fit_top_plane(body, F["hc"])
        res["rim_apex_mm"] = A; res["rim_tilt_deg"] = np.degrees(np.arctan(np.hypot(Bc, C)))
        res["top_max_mm"] = asm.bounds[1, 2]
        for dn, d in dirs.items():
            H = heightmap(asm, d, F, capp)
            if dn.startswith("palm normal"):
                maps[name] = H
                if Href is None: Href = H
            for Ft in LOADS:
                r = palm_contact(H, Ft)
                res[(dn, Ft)] = r
                if dn.startswith("palm normal") and Ft == LOADS[0]: maps[name + "|p"] = r["p"]
        # palm-surface deviation on the rim annulus (exclude opening, keep where original exists)
        n = Href.shape[0]; g = (np.arange(n) + 0.5) * CELL - HALF; U, Vv = np.meshgrid(g, g)
        e1, e2 = B.plane_axes(F["nP"])
        # grid (u, v) is in the plane frame of nP, i.e. the top frame xy
        ring = ~contains_xy(cap_poly.buffer(1.0), U, Vv) & (Href > -10)
        dH = maps[name] - Href
        dd = dH[ring & ~np.isnan(dH)]
        res["palm_dev_mean"], res["palm_dev_rms"] = dd.mean(), np.sqrt((dd ** 2).mean())
        res["palm_dev_min"], res["palm_dev_max"] = dd.min(), dd.max()
        fd = flank_dev(asm, ref_rings, F, c_t)
        res["flank_dev_mean"], res["flank_dev_rms"], res["flank_dev_absmax"] = fd.mean(), np.sqrt((fd ** 2).mean()), np.abs(fd).max()
        rows.append(res)
        print(f"{name}: apex {A:.1f} tilt {res['rim_tilt_deg']:.1f}  palm dev {res['palm_dev_mean']:+.2f}/{res['palm_dev_rms']:.2f}"
              f"  flank dev {res['flank_dev_mean']:+.2f}/{res['flank_dev_rms']:.2f}")

    write_report(rows, maps, list(dirs))


def write_report(rows, maps, dnames):
    os.makedirs("reports", exist_ok=True)
    L = ["# Palm comfort test - knob top vs the original (hunyuan.stl)", "",
         "Generated by `scripts/comfort.py`. Reference = original scan, top frame = original rim plane. "
         "Palm-surface deviation: + means more material than the (worn) original. "
         "Contact: cupped palm R=%.0f mm on a soft-tissue layer (k=%.3f N/mm3); simple comparative model." % (PALM_R, K_TISSUE), "",
         "## Geometry", "",
         "| model | rim apex (mm) | rim tilt (deg) | highest point (mm) | palm surface dev. mean / RMS / min..max (mm) | flank dev. mean / RMS / max abs (mm) |",
         "|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['name']} | {r['rim_apex_mm']:.1f} | {r['rim_tilt_deg']:.1f} | {r['top_max_mm']:.1f} | "
                 f"{r['palm_dev_mean']:+.2f} / {r['palm_dev_rms']:.2f} / {r['palm_dev_min']:+.1f}..{r['palm_dev_max']:+.1f} | "
                 f"{r['flank_dev_mean']:+.2f} / {r['flank_dev_rms']:.2f} / {r['flank_dev_absmax']:.1f} |")
    for dn in dnames:
        L += ["", f"## Palm contact - {dn}", "",
              "| model | " + " | ".join(f"{F:.0f} N: area cm2 / peak kPa / mean kPa / CoP offset mm" for F in LOADS) + " |",
              "|---|" + "---|" * len(LOADS)]
        for r in rows:
            cells = [f"{r[(dn, F)]['area_cm2']:.1f} / {r[(dn, F)]['peak_kPa']:.0f} / {r[(dn, F)]['mean_kPa']:.0f} / {r[(dn, F)]['cop_offset_mm']:.1f}" for F in LOADS]
            L.append(f"| {r['name']} | " + " | ".join(cells) + " |")
    open("reports/comfort_test.md", "w").write("\n".join(L) + "\n")
    names = [r["name"] for r in rows]
    fig, ax = plt.subplots(2, len(names), figsize=(4 * len(names), 8))
    ext = [-HALF, HALF, -HALF, HALF]
    hmax = np.nanmax(maps[names[0]])
    for k, nm in enumerate(names):
        a = ax[0, k]; im = a.imshow(maps[nm], origin="lower", extent=ext, cmap="viridis", vmin=hmax - 25, vmax=hmax + 2)
        a.set_title(nm.split(" (")[0] + "\nheight along original top normal", fontsize=9)
        a = ax[1, k]; a.imshow(maps[nm + "|p"] * 1000, origin="lower", extent=ext, cmap="inferno", vmin=0, vmax=60)
        a.set_title(f"palm pressure {LOADS[0]:.0f} N (kPa, 0-60)", fontsize=9)
    plt.tight_layout(); plt.savefig("reports/comfort_test.png", dpi=80)
    print("written reports/comfort_test.md, reports/comfort_test.png")


if __name__ == "__main__":
    main()
