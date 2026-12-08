"""Shaded renders of the knob: preview sheet, README gallery and turntable video.

Usage:
  .venv/bin/python scripts/render.py preview [output/vNN]   -> output/vNN/preview.png   (default: latest version)
  .venv/bin/python scripts/render.py gallery [output/vNN]   -> docs/images/*.png
  .venv/bin/python scripts/render.py video   [output/vNN]   -> docs/media/knob_vNN.mp4 (+ .gif preview)   needs ffmpeg
  .venv/bin/python scripts/render.py all     [output/vNN]

Small software renderer (perspective, back-face culling, painter's sort, smooth shading, 3 lights) drawn with
matplotlib - no GPU needed. Colours: body = anthracite, gear insert = silver, engraved numbers = black.
"""
import sys, os, glob, json, subprocess, tempfile, shutil
import numpy as np, trimesh, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from multiprocessing import Pool

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COL = dict(body=((0.27, 0.285, 0.31), 0.32, 35), insert=((0.80, 0.82, 0.85), 0.32, 30),
           engraved=((0.04, 0.04, 0.05), 0.05, 10), scan=((0.76, 0.69, 0.58), 0.15, 20))
FOV = np.radians(24)


# ------------------------------------------------------------------ scene
def latest():
    return sorted(glob.glob(os.path.join(ROOT, "output/v[0-9]*")))[-1]


def prep(mesh, faces=None, angle=35):
    if faces and len(mesh.faces) > faces:
        mesh = mesh.simplify_quadric_decimation(face_count=faces)
    sm = trimesh.graph.smooth_shade(mesh, angle=np.radians(angle))
    vn = sm.vertex_normals[sm.faces].mean(1)
    vn /= np.linalg.norm(vn, axis=1, keepdims=True)
    return dict(tri=sm.triangles, fn=sm.face_normals, sn=vn)


def load_scene(D, explode=0.0):
    meta = json.load(open(os.path.join(D, "meta.json"))) if os.path.exists(os.path.join(D, "meta.json")) else {}
    asm = trimesh.load(glob.glob(os.path.join(D, "assembled_preview_*.stl"))[0])
    body, ins = sorted(asm.split(), key=lambda p: -p.volume)[:2]
    ax = np.array(meta.get("insert_axis", [0, 0, 1.0]))
    parts = [(prep(body, 60000), "body")]
    eng = np.zeros(len(ins.faces), bool)
    if "insert_transform" in meta and "dome" in meta:           # classify engraved faces in the insert frame
        Ti = np.linalg.inv(np.array(meta["insert_transform"]))
        v = trimesh.transform_points(ins.vertices, Ti); c = v[ins.faces].mean(1)
        a, b = np.array(meta["lid_mm"]) / 2; L, E, Dm = meta["lid_thickness"], meta["engrave"], meta["dome"]
        u = np.clip(1 - (c[:, 0] / a) ** 2 - (c[:, 1] / b) ** 2, 0, 1)
        top = L + Dm * (1 - (1 - u) ** 2)
        eng = (c[:, 2] > top - E - 0.03) & (c[:, 2] < top - 0.04)
    ins = ins.copy(); ins.apply_translation(ax * explode)
    for mask, name in ((~eng, "insert"), (eng, "engraved")):
        if mask.any():
            sub = ins.submesh([np.where(mask)[0]], append=True)
            parts.append((prep(sub, None, angle=25), name))
    return parts, meta


def load_mesh_scene(path, colour="scan", faces=60000):
    return [(prep(trimesh.load(path), faces), colour)], {}


# ------------------------------------------------------------------ camera + drawing
def camera(target, radius, az=None, el=None, view=None, up=(0, 0, 1.0), dist_k=1.15):
    if view is None:
        az, el = np.radians(az), np.radians(el)
        view = -np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    f = np.asarray(view, float); f /= np.linalg.norm(f)
    up = np.asarray(up, float)
    if abs(f @ up) > 0.99: up = np.array([0, 1.0, 0])
    r = np.cross(f, up); r /= np.linalg.norm(r); u = np.cross(r, f)
    dist = radius / np.sin(FOV / 2) * dist_k
    return dict(eye=target - f * dist, f=f, r=r, u=u)


def shade(n, cam, base, spec, shin):
    lights = [(-0.5 * cam["r"] + 0.8 * cam["u"] - 0.6 * cam["f"], 0.75),   # key: upper left, front
              (0.9 * cam["r"] + 0.1 * cam["u"] - 0.3 * cam["f"], 0.30),    # fill: right
              (0.2 * cam["r"] + 0.9 * cam["u"] + 0.8 * cam["f"], 0.35)]    # rim: behind, above
    col = np.tile(np.array(base) * 0.22, (len(n), 1))
    vdir = -cam["f"]
    for l, k in lights:
        l = l / np.linalg.norm(l)
        dif = np.clip(n @ l, 0, None)[:, None]
        h = (l + vdir); h /= np.linalg.norm(h)
        sp = (np.clip(n @ h, 0, None) ** shin)[:, None]
        col += k * (dif * np.array(base) + spec * sp)
    return np.clip(col, 0, 1)


def draw(parts, cam, size=(1000, 1000), out=None, shadow_z=None, bg=((0.97, 0.97, 0.98), (0.84, 0.86, 0.89))):
    W, H = size
    fig = plt.figure(figsize=(W / 100, H / 100), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_axis_off()
    s = np.tan(FOV / 2); asp = W / H
    ax.set_xlim(-s * asp, s * asp); ax.set_ylim(-s, s)
    grad = np.linspace(0, 1, 256)[:, None, None] * (np.array(bg[1]) - bg[0]) + bg[0]
    ax.imshow(np.repeat(grad, 2, 1), extent=[-s * asp, s * asp, -s, s], aspect="auto", zorder=0)
    proj = lambda X: (np.stack([(X - cam["eye"]) @ cam["r"], (X - cam["eye"]) @ cam["u"]], -1)
                      / ((X - cam["eye"]) @ cam["f"])[..., None])
    if shadow_z is not None and cam["f"][2] < -0.05:        # soft contact shadow on the ground
        cx, cy, rr = shadow_z
        for k, rad in enumerate(np.linspace(rr, rr * 0.35, 14)):
            t = np.linspace(0, 2 * np.pi, 90)
            P3 = np.c_[cx + rad * np.cos(t), cy + rad * np.sin(t), np.zeros_like(t)]
            ax.fill(*proj(P3).T, color=(0, 0, 0), alpha=0.035, lw=0, zorder=1)
    tris, cols, depth = [], [], []
    for p, name in parts:
        base, spec, shin = COL[name]
        cen = p["tri"].mean(1)
        vis = (p["fn"] * (cam["eye"] - cen)).sum(1) > 0
        if not vis.any(): continue
        t = p["tri"][vis]
        tris.append(proj(t)); depth.append((cen[vis] - cam["eye"]) @ cam["f"])
        cols.append(shade(p["sn"][vis], cam, base, spec, shin))
    tris, cols, depth = np.concatenate(tris), np.concatenate(cols), np.concatenate(depth)
    o = np.argsort(-depth)
    pc = PolyCollection(tris[o], facecolors=cols[o], edgecolors=cols[o], linewidths=0.35, antialiaseds=False, zorder=2)
    ax.add_collection(pc)
    if out:
        fig.savefig(out, dpi=100); plt.close(fig); return out
    fig.canvas.draw(); img = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy(); plt.close(fig)
    return img


def bounds_of(parts):
    pts = np.concatenate([p["tri"].reshape(-1, 3) for p, _ in parts])
    lo, hi = pts.min(0), pts.max(0); c = (lo + hi) / 2
    return c, np.linalg.norm(pts - c, axis=1).max()


def render_view(parts, size=(1000, 1000), out=None, target=None, **kw):
    c, rad = bounds_of(parts)
    cam = camera(c if target is None else np.asarray(target), rad, **kw)
    return draw(parts, cam, size, out, shadow_z=(0.0, -6.0, 26.0))


# ------------------------------------------------------------------ products
def preview(D):
    V = os.path.basename(D)
    views = [("assembled", dict(az=-60, el=22), 0), ("rear three-quarter", dict(az=120, el=18), 0),
             ("gear insert (top)", "top", 0), ("exploded", dict(az=-35, el=28), 14),
             ("side: original 11 deg top tilt", dict(az=0, el=2), 0), ("bottom: shaft bore + keyway", dict(az=-90, el=-70), 0)]
    imgs = []
    for title, kw, ex in views:
        parts, meta = load_scene(D, explode=ex)
        if kw == "top":
            n = np.array(meta.get("insert_axis", [0, 0, 1.0]))
            T = np.array(meta.get("insert_transform", np.eye(4)))
            kw = dict(view=-n, up=T[:3, 1], target=T[:3, 3], dist_k=0.55)
        img = render_view(parts, (700, 700), **kw)
        imgs.append((title, img))
    fig, axs = plt.subplots(2, 3, figsize=(21, 14.6))
    for a, (t, im) in zip(axs.flat, imgs):
        a.imshow(im); a.set_title(t, fontsize=15); a.set_axis_off()
    fig.suptitle(f"Lancia Y gear knob - {V}", fontsize=20)
    plt.tight_layout(rect=[0, 0, 1, 0.96]); out = os.path.join(D, "preview.png"); fig.savefig(out, dpi=60); plt.close(fig)
    print("saved", out)


def gallery(D):
    img_dir = os.path.join(ROOT, "docs/images"); os.makedirs(img_dir, exist_ok=True)
    parts, meta = load_scene(D)
    n = np.array(meta.get("insert_axis", [0, 0, 1.0])); T = np.array(meta.get("insert_transform", np.eye(4)))
    render_view(parts, (1200, 1200), os.path.join(img_dir, "knob_hero.png"), az=-60, el=22)
    render_view(parts, (1200, 1200), os.path.join(img_dir, "knob_top_numbers.png"), view=-n, up=T[:3, 1], target=T[:3, 3], dist_k=0.5)
    render_view(parts, (1200, 1200), os.path.join(img_dir, "knob_side.png"), az=0, el=2)
    render_view(load_scene(D, explode=16)[0], (1200, 1200), os.path.join(img_dir, "knob_exploded.png"), az=-35, el=28)
    # print layout
    pl = trimesh.load(glob.glob(os.path.join(D, "knob_and_insert_*.stl"))[0])
    a, b = sorted(pl.split(), key=lambda p: -p.volume)[:2]
    render_view([(prep(a, 60000), "body"), (prep(b, None, 25), "insert")], (1400, 1000),
                os.path.join(img_dir, "print_layout.png"), az=-70, el=35)
    # original scan vs restored, same camera
    scan = scan_world()
    c, rad = bounds_of(parts)
    cam = camera(c, rad * 1.02, az=-60, el=18)
    i1 = draw([(prep(scan, 60000), "scan")], cam, (900, 1000), shadow_z=(0.0, -6.0, 26.0))
    i2 = draw(parts, cam, (900, 1000), shadow_z=(0.0, -6.0, 26.0))
    side_by_side([("Hunyuan 3D scan of the worn knob (scaled)", i1), ("restored knob + gear insert", i2)],
                 os.path.join(img_dir, "original_vs_restored.png"))
    # evolution strip
    vs = sorted(glob.glob(os.path.join(ROOT, "output/v[0-9]*")))
    ims = [(os.path.basename(v), render_view(load_scene(v)[0], (600, 700), az=-60, el=18)) for v in vs]
    side_by_side(ims, os.path.join(img_dir, "evolution.png"))
    sections(D, os.path.join(img_dir, "sections_original_v03_latest.png"))
    shutil.copy(os.path.join(ROOT, "reports/comfort_test.png"), os.path.join(img_dir, "comfort_test.png"))
    print("gallery written to", img_dir)


def scan_world():
    sys.path.insert(0, os.path.dirname(__file__))
    import build
    cwd = os.getcwd(); os.chdir(ROOT)
    try: return build.load_scan()
    finally: os.chdir(cwd)


def side_by_side(items, out):
    h, w = items[0][1].shape[:2]
    fig, axs = plt.subplots(1, len(items), figsize=(4.2 * len(items), 4.2 * h / w + 0.45))
    for a, (t, im) in zip(np.atleast_1d(axs), items):
        a.imshow(im); a.set_title(t, fontsize=12); a.set_axis_off()
    plt.tight_layout(); fig.savefig(out, dpi=110); plt.close(fig)


def sections(D, out):
    """Meridian sections in the original top-plane frame: original scan, v03 and the given version."""
    meta = json.load(open(os.path.join(D, "meta.json")))
    nP = np.array(meta["top_plane"]["normal"]); hc = meta["top_plane"]["centre"]; A = meta["top_plane"]["apex_mm"]
    e1 = np.array([1.0, 0, 0]) - nP[0] * nP; e1 /= np.linalg.norm(e1); e2 = np.cross(nP, e1)
    R = np.vstack([e1, e2, nP]); piv = np.array([hc[0], hc[1], A])
    def tf(mesh):
        t = mesh.copy(); t.vertices = (t.vertices - piv) @ R.T; return t
    V = os.path.basename(D)
    models = [(tf(scan_world()), "#d62728", 1.6, "original scan (worn)"),
              (tf(trimesh.load(glob.glob(os.path.join(ROOT, "output/v03/assembled_preview_*.stl"))[0])), "0.55", 1.0, "v03 (flat top at 77 mm)"),
              (tf(trimesh.load(glob.glob(os.path.join(D, "assembled_preview_*.stl"))[0])), "#1f50c8", 1.2, f"{V}")]
    c = np.array([-1.3, 3.0])
    fig, axs = plt.subplots(1, 4, figsize=(22, 6.5))
    for a, ang in zip(axs, (0, 90, 180, 270)):
        t = np.radians(ang); u = np.array([np.cos(t), np.sin(t), 0]); nn = np.array([-np.sin(t), np.cos(t), 0])
        for mesh, col, lw, lab in models:
            s = mesh.section(nn, [c[0], c[1], 0])
            if s is None: continue
            for k, e in enumerate(s.discrete):
                r = (e[:, :2] - c) @ u[:2]
                a.plot(np.where(r > -4, r, np.nan), e[:, 2], color=col, lw=lw, label=lab if k == 0 else None)
        a.set_aspect("equal"); a.set_xlim(-4, 34); a.set_ylim(-32, 6); a.grid(alpha=.3)
        a.set_title(f"section at azimuth {ang} deg (top-plane frame, mm)")
    axs[0].legend(loc="lower left")
    plt.tight_layout(); fig.savefig(out, dpi=80); plt.close(fig)


# ------------------------------------------------------------------ video
_G = {}


def _init(D):
    _G["parts"], _G["meta"] = load_scene(D)
    _G["c"], _G["rad"] = bounds_of(_G["parts"])


def _frame(args):
    i, n, path = args
    t = i / n
    az = -60 + 360 * t                                   # one full turn
    el = 22 + 40 * np.sin(2 * np.pi * t)                 # slowly tilts: up to look at the numbers, down below, back
    cam = camera(_G["c"], _G["rad"], az=az, el=el)
    draw(_G["parts"], cam, (960, 960), path, shadow_z=(0.0, -6.0, 26.0))
    return path


def video(D, seconds=14, fps=30):
    V = os.path.basename(D)
    media = os.path.join(ROOT, "docs/media"); os.makedirs(media, exist_ok=True)
    tmp = tempfile.mkdtemp(prefix="knob_frames_")
    n = seconds * fps
    jobs = [(i, n, os.path.join(tmp, f"f{i:04d}.png")) for i in range(n)]
    with Pool(max(1, os.cpu_count() - 2), initializer=_init, initargs=(D,)) as pool:
        for k, _ in enumerate(pool.imap_unordered(_frame, jobs, chunksize=4)):
            if k % 60 == 0: print(f"  frame {k}/{n}", flush=True)
    mp4 = os.path.join(media, f"knob_{V}.mp4"); gif = os.path.join(media, f"knob_{V}.gif")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps), "-i", os.path.join(tmp, "f%04d.png"),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-preset", "slow", "-movflags", "+faststart", mp4], check=True)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", mp4, "-vf",
                    "fps=12,scale=420:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=96[p];[b][p]paletteuse=dither=bayer:bayer_scale=4",
                    gif], check=True)
    shutil.rmtree(tmp)
    print("saved", mp4, gif)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "preview"
    D = os.path.abspath(sys.argv[2]) if len(sys.argv) > 2 else latest()
    if cmd in ("preview", "all"): preview(D)
    if cmd in ("gallery", "all"): gallery(D)
    if cmd in ("video", "all"): video(D)
