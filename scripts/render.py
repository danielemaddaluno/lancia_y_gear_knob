"""Images and videos of the knob (README assets). Rendering engine: raster.py (software z-buffer, no GPU).

Usage:
  .venv/bin/python scripts/render.py preview   [output/vNN]   -> output/vNN/preview.png   (default: latest version)
  .venv/bin/python scripts/render.py gallery   [output/vNN]   -> docs/images/*.png
  .venv/bin/python scripts/render.py evolution [output/vNN]   -> docs/evolution/vNN.png (one big card per version)
                                                                 + docs/evolution/evolution.gif / .mp4
  .venv/bin/python scripts/render.py video     [output/vNN]   -> docs/media/knob_vNN.mp4 + .webp       needs ffmpeg
  .venv/bin/python scripts/render.py all       [output/vNN]

A new version needs an entry in VERSIONS below (title of its evolution card).
"""
import os, shutil, subprocess, sys, tempfile
from functools import lru_cache
from multiprocessing import Pool
import numpy as np, trimesh, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import grey_closing, map_coordinates, distance_transform_edt
from scipy.interpolate import PchipInterpolator
from scipy.spatial import cKDTree

import raster as R
from versions import ROOT, all_versions, blade_mesh, blade_reach, lever_pose, load_parts, manifold

VERSIONS = {
    "v01": "First rebuild: flat top, snap-in insert",
    "v02": "Smoother head, rounded top edge",
    "v03": "The insert gets a ledge and real snap tabs",
    "v04": "Tilted top, as on the original",
    "v05": "Bigger numbers, screwdriver notches",
    "v06": "Full-size cap, centred numbers, real depths",
}
INK, INK2, LINE, PAPER = (25, 25, 25), (102, 102, 102), (194, 194, 194), (246, 247, 249)
FLAT = ((0.965, 0.969, 0.976),) * 2
GROUND = (0.0, -6.0, 24.0)
IMG, EVO, MEDIA = (os.path.join(ROOT, "docs", d) for d in ("images", "evolution", "media"))
name_of = lambda D: os.path.basename(D.rstrip("/"))


# ------------------------------------------------------------------ scenes
def engraved_faces(ins, axis):
    """Faces of the engraved numbers, for any version: upward faces lying below the closed top surface of the insert."""
    e1 = np.cross([0, 1.0, 0], axis); e1 /= np.linalg.norm(e1); e2 = np.cross(axis, e1); s = 0.15
    smp, _ = trimesh.sample.sample_surface(ins, 400000, seed=0); q = smp @ np.c_[e1, e2, axis]
    lo = q[:, :2].min(0) - 1; n = np.ceil((q[:, :2].max(0) + 1 - lo) / s).astype(int)
    H = np.full(n[0] * n[1], -1e3); i = ((q[:, :2] - lo) / s).astype(int); np.maximum.at(H, i[:, 0] * n[1] + i[:, 1], q[:, 2]); H = H.reshape(n)
    H = grey_closing(H, size=(3, 3)); inside = distance_transform_edt(H > -900) * s > 1.2
    top = grey_closing(H, size=(25, 25))
    c = ins.triangles_center @ np.c_[e1, e2, axis]; k = (c[:, :2] - lo) / s - 0.5
    below = map_coordinates(top, k.T, order=1, mode="nearest") - c[:, 2]
    return map_coordinates(inside.astype(float), k.T, order=0) .astype(bool) & (below > 0.15) & (below < 1.35) & (ins.face_normals @ axis > -0.2)


@lru_cache(maxsize=None)
def scene(D):
    """(parts [body, insert, numbers], meta, insert axis) of a version, ready to render."""
    body, ins, meta = load_parts(D); ax = np.array(meta.get("insert_axis", [0, 0, 1.0]))
    eng = engraved_faces(ins, ax)
    pick = lambda m: ins.submesh([np.where(m)[0]], append=True)
    return [R.prep(body, "body"), R.prep(pick(~eng), "insert", 14), R.prep(pick(eng), "engraved")], meta, ax


def scan_mesh():
    import build
    cwd = os.getcwd(); os.chdir(ROOT)
    try: return build.load_scan()
    finally: os.chdir(cwd)


def cap_scan():
    """Hunyuan model of the original cap, only for pictures: scaled to the length of the cap seat (about 42 mm)."""
    m = trimesh.load(os.path.join(ROOT, "input/hunyuan_gear.stl")); m.apply_scale(42.0 / m.extents[1]); return m


def cutaway(mesh, material, cut):
    """Half of the mesh (x < 0) with the section face in a different colour."""
    m = manifold(mesh).trim_by_plane((-1.0, 0, 0), -0.003).to_mesh()
    t = trimesh.Trimesh(np.asarray(m.vert_properties)[:, :3], np.asarray(m.tri_verts), process=False)
    face = (t.face_normals[:, 0] > 0.999) & (np.abs(t.triangles_center[:, 0] - 0.003) < 0.01)
    return [R.prep(t.submesh([np.where(k)[0]], append=True), c) for k, c in ((~face, material), (face, cut)) if k.any()]


def lifted(parts, ax, d):
    return parts if d == 0 else [parts[0]] + [R.moved(p, ax * d) for p in parts[1:]]


def look(parts, size, target=None, radius=None, ground=GROUND, bg=None, **kw):
    c, r = R.bounds_of(parts)
    cam = R.camera(c if target is None else np.asarray(target), radius or r, **kw)
    return R.render(parts, cam, size, ground=ground, **(dict(bg=bg) if bg else {})), cam


def top_view(parts, ax, size, meta=None, k=0.50, **kw):
    """View along the insert axis, centred on the head outline, with gears 1 3 5 at the top."""
    c, r = R.bounds_of([parts[0]]); up = np.array([0, 1.0, 0]) - ax[1] * ax
    pts = parts[0]["tri"].reshape(-1, 3); pts = pts[pts[:, 2] > pts[:, 2].max() - 24]; v = up / np.linalg.norm(up); u = np.cross(v, ax)
    m = lambda d: 0.5 * ((pts @ d).min() + (pts @ d).max())
    tgt = u * m(u) + v * m(v) + ax * (pts @ ax).max()
    return look(parts, size, tgt, 46.0, None, view=-ax, up=up, dist_k=k, **kw)[0]


# ------------------------------------------------------------------ text helpers
@lru_cache(maxsize=None)
def font(size, bold=False):
    return ImageFont.truetype(os.path.join(matplotlib.get_data_path(), "fonts/ttf", "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"), size)


def label(im, title, size=26):
    d = ImageDraw.Draw(im); d.text((22, 18), title, font=font(size), fill=INK2); return im


def sheet(tiles, cols, gap=10):
    """Grid of (title, image) tiles."""
    w, h = tiles[0][1].shape[1], tiles[0][1].shape[0]; rows = -(-len(tiles) // cols)
    out = Image.new("RGB", (cols * w + (cols - 1) * gap, rows * h + (rows - 1) * gap), (255, 255, 255))
    for i, (t, im) in enumerate(tiles):
        out.paste(label(Image.fromarray(im), t), ((i % cols) * (w + gap), (i // cols) * (h + gap)))
    return out


# ------------------------------------------------------------------ preview + gallery
def preview(D):
    parts, meta, ax = scene(D); c, r = R.bounds_of(parts); S = (760, 760)
    tiles = [("assembled", look(parts, S, az=-60, el=24)[0]), ("from the high side", look(parts, S, az=120, el=20)[0]),
             ("numbers, along the cap axis", top_view(parts, ax, S, k=0.60)), ("cap lifted", look(lifted(parts, ax, 15), S, az=-50, el=30)[0]),
             ("side view", look(parts, S, az=0, el=3)[0]), ("shaft bore and keyway", look(parts, S, az=-90, el=-62, ground=None)[0])]
    sheet(tiles, 3).save(os.path.join(D, "preview.png")); print("saved", os.path.join(D, "preview.png"))


def gallery(D):
    os.makedirs(IMG, exist_ok=True); V = name_of(D); save = lambda a, n: Image.fromarray(a).save(os.path.join(IMG, n))
    parts, meta, ax = scene(D); S = (1200, 1200)
    save(look(parts, S, az=-60, el=26)[0], "knob_hero.png")
    save(top_view(parts, ax, S), "knob_top_numbers.png")
    save(look(parts, S, az=0, el=3)[0], "knob_side.png")
    save(look(lifted(parts, ax, 16), S, az=-55, el=32)[0], "knob_exploded.png")
    c, r = R.bounds_of(parts[1:]); save(look(parts[1:], S, az=-60, el=-38, ground=None)[0], "cap_underside.png")
    if meta.get("far_edge_world"): removal(D)
    # print layout
    b, i, _ = load_parts(D); i = i.copy(); i.apply_transform(np.linalg.inv(np.array(meta["insert_transform"])))
    i.apply_translation([b.bounds[1, 0] + 8 - i.bounds[0, 0], -i.centroid[1], -i.bounds[0, 2]])
    e = engraved_faces(i, np.array([0, 0, 1.0])); pl = [parts[0]] + [R.prep(i.submesh([np.where(k)[0]], append=True), n) for k, n in ((~e, "insert"), (e, "engraved"))]
    save(look(pl, (1400, 1000), az=-70, el=38, ground=(0, 0, 26))[0], "print_layout.png")
    hunyuan_models(); sections(D, os.path.join(IMG, "profiles.png")); card(D, section_only=os.path.join(IMG, "section_dimensions.png"))
    scan = [R.prep(scan_mesh(), "scan")]; cam = dict(az=-60, el=26); c, r = R.bounds_of(parts)
    tiles = [("Hunyuan 3D model of the worn body (scaled)", look(scan, (900, 1000), c, r, **cam)[0]), (f"restored knob with gear cap, {V}", look(parts, (900, 1000), c, r, **cam)[0])]
    sheet(tiles, 2).save(os.path.join(IMG, "original_vs_restored.png"))
    shutil.copy(os.path.join(ROOT, "reports/comfort_test.png"), os.path.join(IMG, "comfort_test.png"))
    print("gallery written to", IMG)


def removal(D):
    """Cutaway of the notch in two steps: the blade goes under the edge of the cap, then levers it up."""
    body, ins, meta = load_parts(D); ax = np.array(meta["insert_axis"]); s = meta["pry_slots"][0]; tiles = []
    e0, rd, tg = (np.array(s[k]) for k in ("edge_world", "radial_world", "tangent_world"))
    reach, r0, lean = blade_reach(manifold(body), manifold(ins), meta, ax)
    piv = np.array([s["out"], 4.0]); tip = np.array([r0, 0.05])                       # blade tip and fulcrum (edge of the notch), in (rd, ax)
    for title, deg, turn in ((f"1. blade into the notch: it reaches {reach:.1f} mm under the cap", 0, 0.0), ("2. push the handle down: the cap pops out", 4, 38.0)):
        blade = blade_mesh(meta, ax, r0, lean); c = e0 + piv[0] * rd + piv[1] * ax
        blade.apply_transform(trimesh.transformations.rotation_matrix(np.radians(turn), np.cross(ax, rd), c))
        cap = ins.copy(); M = np.eye(4); M[:3] = lever_pose(meta, ax, deg, 0.0, 0.3 if deg else 0.0); cap.apply_transform(M)
        parts = cutaway(body, "body", "cut") + cutaway(cap, "insert", "cut_insert") + cutaway(blade, "blade", "blade")
        tiles.append((title, look(parts, (900, 760), e0 - rd * 7 + ax * 2.5, 17.0, None, az=8, el=10, dist_k=1.0)[0]))
    sheet(tiles, 2).save(os.path.join(IMG, "cap_removal.png"))


def hunyuan_models():
    body, cap = [R.prep(scan_mesh(), "scan")], [R.prep(cap_scan(), "scan")]; S = (640, 640)
    up = dict(view=[0, 0.001, -1], up=(0, -1.0, 0))
    tiles = [("hunyuan_body.stl", look(body, S, az=-60, el=28)[0]), ("hunyuan_gear.stl, top: the digits are lost", look(cap, S, ground=None, **up)[0]),
             ("hunyuan_gear.stl, clips", look(cap, S, az=-50, el=12, ground=None)[0])]
    sheet(tiles, 3).save(os.path.join(IMG, "hunyuan_models.png"))


def sections(D, out):
    """Profiles on the symmetry plane and across the head: original with its cap, v03, v05 and this version."""
    import build
    cwd = os.getcwd(); os.chdir(ROOT); m = build.load_scan(); F = build.top_frame(m); coef, info = build.original_palm(m, F); os.chdir(cwd)
    V = name_of(D); fig, axs = plt.subplots(1, 2, figsize=(16, 9.2), facecolor="white", gridspec_kw=dict(width_ratios=(1.07, 1), wspace=0.05, left=0.03, right=0.99, top=0.86, bottom=0.05))
    models = [("v03", "#b9b9b9", 1.6), ("v05", "#f47230", 1.8), (V, "#257de0", 2.4)]
    from shapely.geometry import Polygon
    from shapely import contains_xy
    rim = Polygon(info["centre"] + info["outline"][:, None] * build.DIRS).buffer(-4.5)
    for a, (nn, o, k, t) in zip(axs, (([1.0, 0, 0], [0.01, 0, 0], 1, "along the symmetry plane (left: low side, gears 2 4 R)"), ([0, 1.0, 0], [0, -8.0, 0], 0, "across the head"))):
        for e in m.section(nn, o).discrete: a.plot(e[:, k], e[:, 2], color="#191919", lw=1.3, ls=(0, (4, 2)), zorder=4)
        s = np.linspace(-32, 22, 400); q = np.zeros((400, 2)); q[:, k] = s; q[:, 1] += 0 if k else (-8.0 - F["piv"][1]) / F["n"][2]
        q = q[contains_xy(rim, q[:, 0], q[:, 1])]; w = np.c_[q, build.poly_h(coef, q[:, 0], q[:, 1])] @ F["R"] + F["piv"]
        a.plot(w[:, k], w[:, 2], color="#191919", lw=1.3, ls=(0, (4, 2)), zorder=4)
        for v, c, lw in models:
            for mesh in load_parts(os.path.join(ROOT, "output", v))[:2]:
                for e in mesh.section(nn, o).discrete: a.plot(e[:, k], e[:, 2], color=c, lw=lw, zorder=3 if v == V else 2)
        a.set_aspect("equal"); a.set_ylim(-2, 97); a.set_title(t, fontsize=13, color="#666666", loc="left"); a.grid(color="#e7e7e7", lw=0.8); a.set_axisbelow(True)
        a.tick_params(colors="#666666", labelsize=10, length=0)
        for sp in a.spines.values(): sp.set_visible(False)
    h = [plt.Line2D([], [], color="#191919", lw=1.6, ls=(0, (4, 2)), label="original knob (scan + recovered cap)")] + [plt.Line2D([], [], color=c, lw=lw, label=v) for v, c, lw in models]
    fig.legend(handles=h, loc="upper left", bbox_to_anchor=(0.02, 0.945), ncols=4, frameon=False, fontsize=13, labelcolor="#191919")
    fig.text(0.026, 0.955, f"{V} follows the original knob; sections in mm, base at 0", fontsize=18, fontweight="bold", color="#191919")
    fig.savefig(out, dpi=100); plt.close(fig)


# ------------------------------------------------------------------ evolution cards
DIV = np.array([(15, 74, 150), (37, 125, 224), (157, 200, 247), (226, 226, 228), (246, 179, 174), (220, 60, 61), (143, 29, 32)]) / 255.0


def change_map(D, prev, span=5.0):
    """Outer surface of version D coloured by its signed distance from the previous version (None: from the scan)."""
    old = trimesh.util.concatenate(load_parts(prev)[:2]) if prev else scan_mesh()
    P, f = trimesh.sample.sample_surface(old, 1_200_000, seed=0); N = old.face_normals[f]; tree = cKDTree(P); out = []
    for m in load_parts(D)[:2]:
        d, i = tree.query(m.vertices, k=4, workers=-1); s = ((m.vertices[:, None] - P[i]) * N[i]).sum(2).mean(1)
        s = np.sign(s) * np.minimum(d[:, 0], 99); x = np.clip((s + span) / (2 * span), 0, 1) * (len(DIV) - 1)
        out.append(R.prep(m, "plain", colours=np.stack([np.interp(x, np.arange(len(DIV)), DIV[:, k]) for k in range(3)], -1)))
    return out


def bore_heights(body):
    """Underside and top of the neck: where a vertical line through the bore, beside the screw hole, meets the body."""
    z = np.sort(trimesh.ray.ray_triangle.RayMeshIntersector(body).intersects_location([[-4.31, 0.23, -10.0]], [[0, 0, 1.0]])[0][:, 2])
    return float(z[0]), float(z[1])


def section_panel(D, size):
    """Cutaway with the depth of the bore, the neck and the total height."""
    body, ins, meta = load_parts(D); parts = cutaway(body, "body", "cut") + cutaway(ins, "insert", "cut_insert")
    W, H = size; img, cam = look(parts, size, np.array([0, -7.0, 45.5]), 47.0, None, bg=FLAT, az=0, el=0, dist_k=1.24)
    im = Image.fromarray(img); d = ImageDraw.Draw(im); px = lambda y, z: tuple(R.project(np.array([0.0, y, z]), cam, size))
    z0, z1 = bore_heights(body); top = max(body.bounds[1, 2], ins.bounds[1, 2]); f = font(max(15, int(W * 0.036)), True); g = font(max(13, int(W * 0.031)))
    def dim(y, a, b, text, sub, side):
        (x, ya), (_, yb) = px(y, a), px(y, b); d.line([(x, ya), (x, yb)], fill=INK, width=2)
        for yy in (ya, yb): d.line([(x - 7, yy), (x + 7, yy)], fill=INK, width=2)
        ty = (ya + yb) / 2 - f.size; tx = x + 14 if side > 0 else x - 14 - max(d.textlength(text, f), d.textlength(sub, g))
        d.text((tx, ty), text, font=f, fill=INK); d.text((tx, ty + f.size * 1.2), sub, font=g, fill=INK2)
    for z in (z0, 0): d.line([px(-5.0, z), px(19.5, z)], fill=LINE, width=1)
    dim(18.0, 0, z0, f"{z0:.0f} mm", "bore", +1); dim(-26.0, 0, top, f"{top:.0f} mm", "height", -1)
    x, y = px(0, (z0 + z1) / 2); x2 = px(18.0, 0)[0]; d.line([px(7, (z0 + z1) / 2), (x2 - 4, y)], fill=INK, width=2)
    y -= f.size * 2.6; d.text((x2 + 4, y), f"{z1 - z0:.1f} mm", font=f, fill=INK); d.text((x2 + 4, y + f.size * 1.2), "neck", font=g, fill=INK2)
    return im


def card(D, section_only=None):
    """One big picture per version: general view, numbers, cutaway with dimensions, change map."""
    V = name_of(D)
    if section_only: section_panel(D, (1000, 1200)).save(section_only); return
    os.makedirs(EVO, exist_ok=True); vs = [name_of(v) for v in all_versions()]; k = vs.index(V); prev = os.path.join(ROOT, "output", vs[k - 1]) if k else None
    parts, meta, ax = scene(D); W, H, head = 1800, 1010, 110; im = Image.new("RGB", (W, H), PAPER); d = ImageDraw.Draw(im)
    c = np.array([0, -7.0, 46.0]); put = lambda a, x, y: im.paste(a if isinstance(a, Image.Image) else Image.fromarray(a), (x, y))
    put(look(parts, (700, 900), c, 52.0, az=-60, el=26, bg=FLAT, dist_k=1.0)[0], 0, head)
    put(top_view(parts, ax, (500, 450), k=0.60, bg=FLAT), 700, head)
    put(look(change_map(D, prev), (500, 450), c + [0, 0, 3], 52.0, None, az=-60, el=26, bg=FLAT, dist_k=1.14)[0], 700, head + 450)
    put(section_panel(D, (600, 900)), 1200, head)
    for x in (700, 1200): d.line([(x, head + 20), (x, H - 20)], fill=(225, 227, 231), width=2)
    d.line([(720, head + 450), (1180, head + 450)], fill=(225, 227, 231), width=2)
    d.text((36, 24), V, font=font(54, True), fill=(37, 125, 224)); d.text((190, 36), VERSIONS.get(V, ""), font=font(38), fill=INK)
    g = font(21); d.text((722, head + 14), "numbers", font=g, fill=INK2); d.text((1222, head + 14), "section", font=g, fill=INK2)
    d.text((722, head + 462), f"change from {vs[k - 1] if k else 'the worn scan'}", font=g, fill=INK2)
    for j in range(150):                                          # colour key of the change map
        x = j / 149 * (len(DIV) - 1); col = tuple(int(255 * np.interp(x, np.arange(len(DIV)), DIV[:, q])) for q in range(3)); d.line([(735 + j, H - 34), (735 + j, H - 22)], fill=col)
    s = font(17); d.text((735, H - 60), "-5", font=s, fill=INK2); d.text((735 + 64, H - 60), "0", font=s, fill=INK2); d.text((735 + 124, H - 60), "+5 mm", font=s, fill=INK2)
    out = os.path.join(EVO, f"{V}.png"); im.save(out, optimize=True); print("saved", out)


# ------------------------------------------------------------------ videos
_G = {}


def _encode(tmp, fps, mp4, gif=None, gif_w=900, gif_fps=8, colors=96):
    run = lambda *a: subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *a], check=True)
    run("-framerate", str(fps), "-i", os.path.join(tmp, "f%04d.png"), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-preset", "slow", "-movflags", "+faststart", mp4)
    if gif is None: print("saved", mp4, "%.1f MB" % (os.path.getsize(mp4) / 1e6)); return
    run("-framerate", str(fps), "-i", os.path.join(tmp, "f%04d.png"), "-vf", f"fps={gif_fps},scale={gif_w}:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors={colors}:stats_mode=diff[p];"
        "[b][p]paletteuse=dither=bayer:bayer_scale=5:diff_mode=rectangle", gif)
    print("saved", mp4, gif, "%.1f MB" % (os.path.getsize(gif) / 1e6))


def _init(Ds):
    for D in Ds: scene(D)
    _G["ev"] = Ds


# Script of the turntable, one row per key time: time (s), azimuth, elevation, look-at point (x, y, z), distance (as the radius
# of what fits in the frame), cap lifted along its axis, cap moved aside, "inside" look (lamp on, ground shadow off).
# Elevation +90 looks straight down the stem axis into the cavity, -90 straight up into the shaft bore.
SHOTS = np.array([
    #  t     az    el    x    y    z   rad  lift side  in
    [0.0,   -60,   24,   0,  -8,  49,  60,   0,   0,  0],
    [1.6,    15,   46,   0,  -8,  49,  60,   0,   0,  0],
    [3.6,   110,   20,   0,  -8,  49,  60,   0,   0,  0],
    [5.4,   200,   12,   0,  -8,  49,  60,   0,   0,  0],
    [6.8,   262,   30,   2,  -8,  50,  62,   0,   0,  0],
    [7.8,   270,   44,   8,  -7,  52,  66,  24,   0,  0.2],
    [9.0,   270,   70,  22,  -6,  58,  66,  26,  54,  0.8],
    [10.4,  270,   88,  14,  -3,  62,  52,  22,  54,  1],
    [11.4,  270,   90,   5,  -1,  63,  42,  20,  54,  1],
    [12.6,  270,   90,   5,  -1,  63,  42,  20,  54,  1],
    [14.6,  270,    0,  24,  -6,  52,  66,  18,  54,  1],
    [16.6,  270,  -88,  12,  -2,  30,  52,  18,  54,  1],
    [17.4,  270,  -90,   4,  -1,  20,  40,  18,  54,  1],
    [18.8,  270,  -90,   4,  -1,  20,  40,  18,  54,  1],
    [20.6,  270,    0,  18,  -7,  54,  68,  20,  44,  0.6],
    [21.8,  282,   26,   4,  -8,  55,  70,  18,   0,  0.1],
    [22.8,  296,   26,   0,  -8,  49,  60,   0,   0,  0],
    [23.2,  300,   24,   0,  -8,  49,  60,   0,   0,  0]])
NOTES = [(7.2, 9.6, "the cap snaps out"), (10.0, 13.2, "from above: cavity, screw seat and screw hole"),
         (16.2, 19.4, "from below: shaft bore with keyway, screw hole")]
TURN_S = float(SHOTS[-1, 0])


def _turn(args):
    i, fps, D, path = args; t = i / fps; parts, _, ax = scene(D); S = 960
    az, el, x, y, z, rad, lift, side, inside = PchipInterpolator(SHOTS[:, 0], SHOTS[:, 1:])(t)
    a, e = np.radians(az), np.radians(el); back = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
    up = np.array([-np.sin(e) * np.cos(a), -np.sin(e) * np.sin(a), np.cos(e)])                       # stays valid at the poles
    P = [parts[0]] + [R.moved(p, ax * lift + [side, 0, 0]) for p in parts[1:]]
    img = R.render(P, R.camera((x, y, z), rad, view=-back, up=up, dist_k=1.0), (S, S), ground=(*GROUND, 1 - inside), head=0.85 * inside)
    im = Image.fromarray(img)
    for t0, t1, text in NOTES:
        k = min(1, (t - t0) / 0.35, (t1 - t) / 0.35)
        if k > 0:
            o = im.copy(); d = ImageDraw.Draw(o); f = font(28); w = d.textlength(text, f)
            d.rounded_rectangle([S / 2 - w / 2 - 22, S - 78, S / 2 + w / 2 + 22, S - 26], 26, fill=(255, 255, 255)); d.text((S / 2, S - 52), text, font=f, fill=INK, anchor="mm")
            im = Image.blend(im, o, 0.92 * k)
    im.save(path, compress_level=1)


def save_webp(tmp, fps, out, width, out_fps, quality):
    """Animated WebP for the README: full colours and several times lighter than a GIF."""
    fs = sorted(os.path.join(tmp, f) for f in os.listdir(tmp) if f.endswith(".png")); n = int(len(fs) * out_fps / fps)
    def im(k):
        a = Image.open(fs[min(len(fs) - 1, round(k * fps / out_fps))]).convert("RGB"); return a.resize((width, round(width * a.height / a.width)), Image.LANCZOS)
    im(0).save(out, save_all=True, append_images=(im(k) for k in range(1, n)), duration=round(1000 / out_fps), loop=0, quality=quality, method=5)
    print("saved", out, "%.1f MB" % (os.path.getsize(out) / 1e6))


def video(D, fps=30):
    os.makedirs(MEDIA, exist_ok=True); tmp = tempfile.mkdtemp(prefix="knob_frames_"); n = round(TURN_S * fps)
    with Pool(max(1, os.cpu_count() - 2), initializer=_init, initargs=([D],)) as pool:
        for _ in pool.imap_unordered(_turn, [(i, fps, D, os.path.join(tmp, f"f{i:04d}.png")) for i in range(n)], chunksize=4): pass
    base = os.path.join(MEDIA, f"knob_{name_of(D)}"); _encode(tmp, fps, base + ".mp4"); save_webp(tmp, fps, base + ".webp", 720, 15, 82); shutil.rmtree(tmp)


HOLD, FADE, EFPS = 26, 8, 15                                      # frames per version, cross-fade, frames per second


def _evo_frame(args):
    i, path = args; Ds = _G["ev"]; N = len(Ds); W, H = 1200, 820; k = min(i // HOLD, N - 1); f = i - k * HOLD
    def view(j):
        parts, _, ax = scene(Ds[j]); az = -60 + 38 * np.sin(2 * np.pi * i / HOLD); a = Image.new("RGB", (W, H - 220), tuple(int(round(255 * q)) for q in FLAT[0]))
        a.paste(Image.fromarray(look(parts, (700, H - 220), np.array([0, -7.0, 47.0]), 52.0, az=az, el=24, bg=FLAT, dist_k=1.0)[0]), (0, 0))
        a.paste(Image.fromarray(top_view(parts, ax, (500, H - 220), k=0.76, bg=FLAT)), (700, 0)); return a
    a = view(k); w = 0.0
    if k + 1 < N and f >= HOLD - FADE: w = (f - (HOLD - FADE) + 1) / (FADE + 1); a = Image.blend(a, view(k + 1), w)
    im = Image.new("RGB", (W, H), tuple(int(round(255 * q)) for q in FLAT[0])); im.paste(a, (0, 110)); d = ImageDraw.Draw(im); s = k + (w > 0.5); V = name_of(Ds[s])
    d.text((36, 26), V, font=font(54, True), fill=(37, 125, 224)); d.text((190, 40), VERSIONS.get(V, ""), font=font(34), fill=INK)
    xs = np.linspace(90, W - 90, N); y = H - 66; d.line([(xs[0], y), (xs[-1], y)], fill=LINE, width=4); d.line([(xs[0], y), (np.interp(k + w, np.arange(N), xs), y)], fill=(37, 125, 224), width=6)
    for j, x in enumerate(xs):
        r = 13 if j == s else 9; d.ellipse([x - r, y - r, x + r, y + r], fill=(37, 125, 224) if j <= s else LINE)
        t = name_of(Ds[j]); g = font(22, j == s); d.text((x - d.textlength(t, g) / 2, y + 20), t, font=g, fill=INK if j == s else INK2)
    im.save(path, compress_level=1)


def evolution(D):
    os.makedirs(EVO, exist_ok=True); Ds = [v for v in all_versions() if name_of(v) <= name_of(D)]
    for v in Ds: card(v)
    tmp = tempfile.mkdtemp(prefix="knob_evo_"); n = HOLD * len(Ds) + 12
    with Pool(max(1, os.cpu_count() - 2), initializer=_init, initargs=(Ds,)) as pool:
        for _ in pool.imap_unordered(_evo_frame, [(i, os.path.join(tmp, f"f{i:04d}.png")) for i in range(n)], chunksize=3): pass
    _encode(tmp, EFPS, os.path.join(EVO, "evolution.mp4"), os.path.join(EVO, "evolution.gif"), 900, EFPS // 2 + 1, 80); shutil.rmtree(tmp)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "preview"
    D = os.path.abspath(sys.argv[2]) if len(sys.argv) > 2 else all_versions()[-1]
    for name, fn in (("preview", preview), ("gallery", gallery), ("evolution", evolution), ("video", video)):
        if cmd in (name, "all"): fn(D)
