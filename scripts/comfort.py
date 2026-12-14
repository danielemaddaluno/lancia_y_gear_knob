"""Palm-comfort test of the knob top, with the ORIGINAL knob as the ergonomic reference.

Usage: .venv/bin/python scripts/comfort.py [v01 v02 ...]      (default: every output/vNN)
Writes reports/comfort_test.md and reports/comfort_test.png.

Reference (changed with v06): the original knob WITH its gear cap on. Flanks and rim come from the body scan
(input/hunyuan_body.stl, height corrected with the caliper measurements); the palm surface inside the rim is the
original cap, recovered by build.original_palm(). Up to v05 the reference was the body without its cap, with a flat
insert assumed, so the numbers of the older reports are not comparable.
Note: v06 is built from this same recovered surface, so a small deviation is expected by design; the test tells how
much the thicker cap, the smoothing and the rounded shoulder move it away from the original.

All comparisons are made in the frame of the original top plane, with the knob bases aligned.

Metrics
 1. Palm surface: height at the centre of the head and tilt (plane fitted within 15 mm of the centre).
 2. Deviation of the palm surface from the original, along the top normal (+ = more material), inside the outline of
    the head minus 5 mm: mean, RMS, and RMS of the shape alone (best-fit plane removed). Engravings are bridged.
 3. Flank deviation: outer radius of the head minus the original, 10-30 mm below the top plane.
 4. Palm contact: rigid cupped palm (radius PALM_R) over a soft-tissue layer (Winkler, stiffness K_TISSUE),
    pressed with F newtons along the original top normal and vertically: contact area, peak and mean pressure,
    offset of the centre of pressure. Larger area and lower peak = more comfortable. This is a simple comparative
    model, not a validated biomechanical simulation.
"""
import sys, os
import numpy as np, trimesh, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from scipy.ndimage import grey_closing
from shapely.geometry import Polygon
from shapely import contains_xy

import build as B
from versions import ROOT, all_versions, load_parts

PALM_R = 60.0          # mm, curvature of the cupped palm
K_TISSUE = 0.005       # N/mm^3  (soft tissue E ~50 kPa over ~10 mm)
LOADS = (20.0, 60.0)   # N: hand resting / pushing while shifting
CELL = 0.5             # mm, height-map resolution
HALF = 32.0            # mm, half size of the height-map window
G = (np.arange(int(2 * HALF / CELL)) + 0.5) * CELL - HALF
U, V = np.meshgrid(G, G)
ORIG = "original"


def heightmap(mesh, d, F, extra=None):
    """Height along unit direction d of the surface, on a grid perpendicular to d centred on the head."""
    e1, e2 = B.plane_axes(d)
    pts, _ = trimesh.sample.sample_surface(mesh, 1_500_000, seed=0)
    if extra is not None: pts = np.vstack([pts, extra])
    q = pts - F["piv"]; u, v, h = q @ e1, q @ e2, q @ d
    n = len(G); iu, iv = np.floor((u + HALF) / CELL).astype(int), np.floor((v + HALF) / CELL).astype(int)
    ok = (iu >= 0) & (iu < n) & (iv >= 0) & (iv < n)
    H = np.full(n * n, -np.inf); np.maximum.at(H, iv[ok] * n + iu[ok], h[ok]); H = H.reshape(n, n)
    C = grey_closing(np.where(np.isinf(H), -99, H), size=(7, 7))    # the palm does not follow the engraved numbers
    return np.where(np.isinf(H), np.nan, C)


def palm_contact(H, F_target):
    top = np.nan_to_num(H, nan=-1e9); sel = top > np.nanmax(H) - 2.0    # palm centred on the highest region
    u0, v0 = U[sel].mean(), V[sel].mean()
    shape = -((U - u0) ** 2 + (V - v0) ** 2) / (2 * PALM_R)
    def force(z0):
        d = np.maximum(top - (z0 + shape), 0); return K_TISSUE * d.sum() * CELL ** 2, d
    lo, hi = np.nanmax(H) - 30, np.nanmax(H)
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if force(mid)[0] > F_target: lo = mid
        else: hi = mid
    f, d = force(0.5 * (lo + hi)); p = K_TISSUE * d                     # N/mm^2
    area = (p > 0).sum() * CELL ** 2; cop = np.array([(p * U).sum(), (p * V).sum()]) / p.sum()
    return dict(area_cm2=area / 100, peak_kPa=p.max() * 1000, mean_kPa=f / area * 1000,
                cop_offset_mm=float(np.hypot(*(cop - [u0, v0]))), p=p)


def flank_radii(mesh, F, c):
    out = []
    for zt in np.arange(-30, -9.9, 2.0):
        o, _ = B.outer_inner(B.section_polys(mesh, F["n"], F["piv"] + zt * F["n"], F["R"][0], F["R"][1]))
        out.append(B.polar(np.asarray(o.exterior.coords)[:-1], c))
    return np.array(out)


def plane_fit(H, mask):
    X = np.c_[np.ones(mask.sum()), U[mask], V[mask]]; return np.linalg.lstsq(X, H[mask], rcond=None)[0]


def main():
    os.chdir(ROOT)
    vers = sys.argv[1:] or [os.path.basename(p) for p in all_versions()]
    m = B.load_scan(); F = B.top_frame(m); coef, info = B.original_palm(m, F); c = info["centre"]
    outline = Polygon(c + info["outline"][:, None] * B.DIRS)
    cap = outline.buffer(-4.5); g = np.arange(-30, 30, 0.2); X, Y = np.meshgrid(g, g); xy = np.c_[X.ravel(), Y.ravel()]
    xy = xy[contains_xy(cap, xy[:, 0], xy[:, 1])]
    cap_pts = np.c_[xy, B.poly_h(coef, xy[:, 0], xy[:, 1])] @ F["R"] + F["piv"]      # original cap surface, world
    dirs = {"palm normal to the original top": F["n"], "palm vertical": np.array([0, 0, 1.0])}
    ring = contains_xy(outline.buffer(-5.0), U, V); centre = np.hypot(U - c[0], V - c[1]) < 15
    ref_flank = flank_radii(m, F, c)

    rows, maps, Href = [], {}, None
    for name in [ORIG] + vers:
        if name == ORIG: mesh, extra = m, cap_pts
        else: mesh, extra = trimesh.util.concatenate(load_parts(f"output/{name}")[:2]), None
        res = dict(name=name)
        for dn, d in dirs.items():
            H = heightmap(mesh, d, F, extra)
            if d is F["n"]: maps[name] = H
            for Ft in LOADS:
                res[(dn, Ft)] = palm_contact(H, Ft)
                if d is F["n"] and Ft == LOADS[0]: maps[name + "|p"] = res[(dn, Ft)]["p"]
        H = maps[name]; Href = H if Href is None else Href
        k = centre & ~np.isnan(H); b0, bu, bv = plane_fit(H, k)
        slope = np.array([bu, bv]) @ F["R"][:2]; nrm = B.unit(F["n"] - slope)
        res["centre_mm"] = F["piv"][2] + c[1] * F["R"][1][2] + (b0 + bu * c[0] + bv * c[1]) * F["n"][2]
        res["tilt"] = np.degrees(np.arctan2(-nrm[1], nrm[2]))
        dH = H - Href; maps[name + "|d"] = dH; k = ring & ~np.isnan(dH); dd = dH[k]
        res["mean"], res["rms"], res["min"], res["max"] = dd.mean(), np.sqrt((dd ** 2).mean()), dd.min(), dd.max()
        co = plane_fit(dH, k); res["shape"] = np.sqrt(((dd - np.c_[np.ones(k.sum()), U[k], V[k]] @ co) ** 2).mean())
        fd = flank_radii(mesh, F, c) - ref_flank
        res["fmean"], res["frms"], res["fmax"] = fd.mean(), np.sqrt((fd ** 2).mean()), np.abs(fd).max()
        rows.append(res)
        print(f"{name}: palm centre {res['centre_mm']:.1f} mm, tilt {res['tilt']:.1f}; palm dev mean/rms/shape {res['mean']:+.2f}/{res['rms']:.2f}/{res['shape']:.2f}; flank {res['fmean']:+.2f}/{res['frms']:.2f}")
    write_report(rows, list(dirs)); figure(maps, vers, outline)


def write_report(rows, dnames):
    L = ["# Palm comfort test: knob top vs the original knob with its cap", "",
         "Generated by `scripts/comfort.py`; method and metrics are described there. + means more material than the original. "
         f"Contact model: cupped palm R={PALM_R:.0f} mm on a soft-tissue layer (k={K_TISSUE} N/mm3), for comparison only.", "",
         "The reference changed with v06: it is now the original **with its gear cap on** and with the height corrected by "
         "the caliper measurements, so these numbers replace the ones of the earlier reports. v06 is built from the same "
         "recovered surface, so its small deviation is by design.", "", "## Geometry", "",
         "| model | palm centre height (mm) | palm tilt (deg) | palm deviation: mean / RMS / min..max (mm) | shape only, RMS (mm) | flank deviation: mean / RMS / max (mm) |",
         "|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['name']} | {r['centre_mm']:.1f} | {r['tilt']:.1f} | " + ("reference | reference | reference |" if r["name"] == ORIG else
                 f"{r['mean']:+.2f} / {r['rms']:.2f} / {r['min']:+.1f}..{r['max']:+.1f} | {r['shape']:.2f} | {r['fmean']:+.2f} / {r['frms']:.2f} / {r['fmax']:.1f} |"))
    for dn in dnames:
        L += ["", f"## Palm contact, {dn}", "",
              "| model | " + " | ".join(f"{F:.0f} N: area cm2 / peak kPa / mean kPa / pressure centre offset mm" for F in LOADS) + " |",
              "|---|" + "---|" * len(LOADS)]
        for r in rows:
            L.append(f"| {r['name']} | " + " | ".join("{area_cm2:.1f} / {peak_kPa:.0f} / {mean_kPa:.0f} / {cop_offset_mm:.1f}".format(**r[(dn, F)]) for F in LOADS) + " |")
    os.makedirs("reports", exist_ok=True); open("reports/comfort_test.md", "w").write("\n".join(L) + "\n")


def figure(maps, vers, outline):
    """Original, v03, v05 and the latest version: deviation of the palm surface and palm pressure."""
    ink, ink2, line = "#191919", "#666666", "#c2c2c2"
    seq = LinearSegmentedColormap.from_list("seq", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#0e3d7e"])
    div = LinearSegmentedColormap.from_list("div", ["#0f4a96", "#257de0", "#9dc8f7", "#efefef", "#f6b3ae", "#dc3c3d", "#8f1d20"])
    show = [v for v in ("v03", "v05", vers[-1]) if v in maps]; show = list(dict.fromkeys(show)); n = len(show) + 1
    fig, ax = plt.subplots(2, n, figsize=(4.0 * n + 1.2, 8.6), facecolor="white", gridspec_kw=dict(wspace=0.06, hspace=0.16, left=0.02, right=0.91, top=0.86, bottom=0.03))
    ext = [-HALF, HALF, -HALF, HALF]; o = np.asarray(outline.exterior.coords)
    for a in ax.flat:
        a.set_xticks([]); a.set_yticks([]); a.set_aspect("equal"); a.set_xlim(-29, 29); a.set_ylim(-31, 29)
        for s in a.spines.values(): s.set_visible(False)
        a.plot(*o.T, color=line, lw=1.2, zorder=5)
    H = np.where(contains_xy(outline.buffer(-2), U, V), maps[ORIG], np.nan)
    cs = ax[0, 0].contour(U, V, H, levels=np.arange(-8, 4), colors="#338ced", linewidths=1.3); ax[0, 0].clabel(cs, levels=np.arange(-8, 4, 2), fontsize=9, colors=ink2, fmt="%+d")
    ax[0, 0].set_title("original, with its cap\nheight lines, 1 mm apart", fontsize=13, color=ink)
    for k, v in enumerate(show, 1):
        d = np.where(contains_xy(outline, U, V), maps[v + "|d"], np.nan); r = contains_xy(outline.buffer(-5), U, V) & ~np.isnan(d)
        im = ax[0, k].imshow(d, origin="lower", extent=ext, cmap=div, vmin=-12, vmax=12)
        ax[0, k].set_title(f"{v}\nmean {d[r].mean():+.1f} mm, RMS {np.sqrt((d[r] ** 2).mean()):.1f} mm", fontsize=13, color=ink, fontweight="bold" if v == vers[-1] else None)
    for k, v in enumerate([ORIG] + show):
        p = maps[v + "|p"] * 1000
        ip = ax[1, k].imshow(np.where(p > 0, p, np.nan), origin="lower", extent=ext, cmap=seq, vmin=0, vmax=40)
        ax[1, k].set_title(f"{v}: peak {p.max():.0f} kPa, {(p > 0).sum() * CELL ** 2 / 100:.0f} cm²", fontsize=13, color=ink)
    for im_, row, lab in ((im, 0, "mm above (+) / below (–) the original"), (ip, 1, "palm pressure at 20 N (kPa)")):
        b = ax[row, -1].get_position(); cax = fig.add_axes([0.925, b.y0 + 0.03, 0.012, b.height - 0.06])
        cb = fig.colorbar(im_, cax=cax); cb.set_label(lab, fontsize=12, color=ink2); cb.outline.set_visible(False); cb.ax.tick_params(colors=ink2, labelsize=10)
    fig.text(0.02, 0.955, "Palm surface compared with the original knob", fontsize=18, color=ink, fontweight="bold")
    fig.savefig("reports/comfort_test.png", dpi=90); plt.close(fig)
    print("written reports/comfort_test.md, reports/comfort_test.png")


if __name__ == "__main__":
    main()
