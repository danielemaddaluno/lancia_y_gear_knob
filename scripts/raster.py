"""Small software renderer used by render.py: numpy z-buffer, smooth (Phong) shading, 3 lights, ambient occlusion,
soft ground shadow, supersampled edges. No GPU and no extra packages needed.

A scene is a list of parts made by prep(); a part is a dict with
  tri (n, 3, 3) triangle corners, vn (n, 3, 3) corner normals, fn (n, 3) face normals, col (n, 3, 3) corner colours,
  spec / shin: strength and sharpness of the highlights.
"""
import numpy as np, trimesh
from scipy.ndimage import gaussian_filter

FOV = np.radians(24)
MATERIAL = dict(                       # base colour, specular strength, shininess
    body=((0.215, 0.23, 0.255), 0.30, 28), insert=((0.78, 0.80, 0.83), 0.35, 40),
    engraved=((0.035, 0.035, 0.045), 0.05, 10), scan=((0.74, 0.66, 0.54), 0.12, 18),
    cut=((0.93, 0.50, 0.16), 0.02, 8), cut_insert=((0.98, 0.80, 0.36), 0.02, 8), plain=((0.7, 0.7, 0.7), 0.06, 12),
    blade=((0.40, 0.56, 0.78), 0.25, 25))


def prep(mesh, material="body", angle=30, colours=None):
    """Mesh -> part. Edges sharper than `angle` (deg) stay sharp. colours: optional (n_vertices, 3) array."""
    base, spec, shin = MATERIAL[material]
    tri, fn = mesh.triangles, mesh.face_normals
    ok = mesh.area_faces > 1e-9
    tri, fn, faces, area = tri[ok], fn[ok], mesh.faces[ok], mesh.area_faces[ok]
    # corner normal = area-weighted mean of the faces around the vertex that are within `angle` of this face
    _, vid = np.unique(np.round(mesh.vertices, 4), axis=0, return_inverse=True); vid = vid.ravel()[faces]
    nf = len(faces); flat = vid.ravel(); fid = np.repeat(np.arange(nf), 3)
    order = np.argsort(flat, kind="stable"); fs, ids = flat[order], fid[order]
    start = np.searchsorted(fs, flat); count = np.searchsorted(fs, flat, side="right") - start
    acc = np.zeros((nf * 3, 3)); ca = np.cos(np.radians(angle))
    for k in range(min(int(count.max()), 64)):
        s = np.where(count > k)[0]; other = ids[start[s] + k]
        keep = (fn[other] * fn[fid[s]]).sum(1) > ca
        acc[s[keep]] += fn[other[keep]] * area[other[keep], None]
    acc += fn[fid] * 1e-9
    vn = (acc / np.linalg.norm(acc, axis=1, keepdims=True)).reshape(-1, 3, 3)
    col = np.broadcast_to(np.array(base), tri.shape) if colours is None else np.asarray(colours)[faces]
    return dict(tri=tri, vn=vn, fn=fn, col=col, spec=spec, shin=shin)


def moved(part, offset):
    return dict(part, tri=part["tri"] + np.asarray(offset))


def camera(target, radius, az=None, el=None, view=None, up=(0, 0, 1.0), dist_k=1.12):
    if view is None:
        az, el = np.radians(az), np.radians(el)
        view = -np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    f = np.asarray(view, float); f = f / np.linalg.norm(f)
    up = np.asarray(up, float)
    if abs(f @ up) > 0.995: up = np.array([0, 1.0, 0])
    r = np.cross(f, up); r = r / np.linalg.norm(r); u = np.cross(r, f)
    return dict(eye=np.asarray(target, float) - f * radius / np.sin(FOV / 2) * dist_k, f=f, r=r, u=u)


def project(X, cam, size):
    """World points -> pixel coordinates (x right, y down) of an image of the given (width, height)."""
    W, H = size; d = np.asarray(X, float) - cam["eye"]; z = d @ cam["f"]; s = 0.5 * H / np.tan(FOV / 2)
    return np.stack([W / 2 + s * (d @ cam["r"]) / z, H / 2 - s * (d @ cam["u"]) / z], -1)


def bounds_of(parts):
    pts = np.concatenate([p["tri"].reshape(-1, 3) for p in parts])
    lo, hi = pts.min(0), pts.max(0); c = (lo + hi) / 2
    return c, float(np.linalg.norm(pts - c, axis=1).max())


def _fragments(P, Z, W, H):
    """Rasterise triangles P (n, 3, 2) with depths Z (n, 3): pixel index, depth, triangle index, barycentrics."""
    lo, hi = np.floor(P.min(1) - 0.5).astype(int), np.ceil(P.max(1) - 0.5).astype(int)
    lo = np.maximum(lo, 0); hi = np.minimum(hi, [W - 1, H - 1])
    sz = (hi - lo + 1); ok = (sz > 0).all(1)
    a, b, c = P[:, 0], P[:, 1], P[:, 2]
    den = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    ok &= np.abs(den) > 1e-9
    out = []
    def emit(t, px, py):
        x, y = px + 0.5 - a[t, 0], py + 0.5 - a[t, 1]
        e1, e2, dn = b[t] - a[t], c[t] - a[t], den[t]
        v = (x * e2[..., 1] - y * e2[..., 0]) / dn; w = (y * e1[..., 0] - x * e1[..., 1]) / dn; u = 1 - v - w
        s = (u >= -1e-6) & (v >= -1e-6) & (w >= -1e-6)
        if s.any():
            t, u, v, w = t[s], u[s], v[s], w[s]
            iz = u / Z[t, 0] + v / Z[t, 1] + w / Z[t, 2]          # perspective-correct
            out.append((py[s] * W + px[s], 1 / iz, t, np.stack([u / Z[t, 0], v / Z[t, 1], w / Z[t, 2]], -1) / iz[:, None]))
    big = sz.max(1)
    for lim, prev in ((2, 0), (4, 2), (8, 4), (16, 8), (32, 16)):
        idx = np.where(ok & (big <= lim) & (big > prev))[0]
        if not len(idx): continue
        for dy in range(lim):
            for dx in range(lim):
                t = idx[(sz[idx, 0] > dx) & (sz[idx, 1] > dy)]
                if len(t): emit(t, lo[t, 0] + dx, lo[t, 1] + dy)
    for t in np.where(ok & (big > 32))[0]:
        X, Y = np.meshgrid(np.arange(lo[t, 0], hi[t, 0] + 1), np.arange(lo[t, 1], hi[t, 1] + 1))
        emit(np.full(X.size, t), X.ravel(), Y.ravel())
    return [np.concatenate(k) for k in zip(*out)]


def render(parts, cam, size=(1000, 1000), ss=2, bg=((0.975, 0.977, 0.985), (0.83, 0.85, 0.885)), ground=None, ao=1.0, head=0.0):
    """Returns an (H, W, 3) uint8 image. ground = (x, y, radius[, strength]) of the soft shadow on the plane z = 0, or None.
    head: strength of a lamp next to the camera, to look into holes."""
    W, H = size[0] * ss, size[1] * ss
    tri, vn, col, sp, sh = [], [], [], [], []
    for p in parts:
        vis = ((cam["eye"] - p["tri"].mean(1)) * p["fn"]).sum(1) > 0
        tri.append(p["tri"][vis]); vn.append(p["vn"][vis]); col.append(p["col"][vis])
        sp.append(np.full(vis.sum(), p["spec"])); sh.append(np.full(vis.sum(), float(p["shin"])))
    tri, vn, col, sp, sh = map(np.concatenate, (tri, vn, col, sp, sh))
    z = (tri - cam["eye"]) @ cam["f"]
    pix, dep, t, bary = _fragments(project(tri, cam, (W, H)), z, W, H)
    o = np.argsort(-dep); first = np.full(W * H, -1); first[pix[o]] = o       # the nearest fragment is written last
    hit = np.where(first >= 0)[0]; k = first[hit]
    depth = np.full(W * H, np.inf); depth[hit] = dep[k]
    img = _background(cam, W, H, bg, ground)
    b = bary[k][:, :, None]; tt = t[k]
    n = (vn[tt] * b).sum(1); n /= np.linalg.norm(n, axis=1, keepdims=True)
    img[hit] = _shade(n, (col[tt] * b).sum(1), sp[tt], sh[tt], cam, head)
    img = img.reshape(H, W, 3)
    if ao: img *= _occlusion(depth.reshape(H, W), ss, ao)[..., None]
    img = img.reshape(size[1], ss, size[0], ss, 3).mean((1, 3))
    return (np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8)


def _background(cam, W, H, bg, ground):
    g = np.linspace(0, 1, H)[:, None, None]
    img = np.broadcast_to(np.array(bg[0]) * (1 - g) + np.array(bg[1]) * g, (H, W, 3)).reshape(-1, 3).copy()
    if ground is not None and cam["f"][2] < -0.03:
        s = np.tan(FOV / 2) / (H / 2)
        X, Y = np.meshgrid((np.arange(W) + 0.5 - W / 2) * s, (H / 2 - np.arange(H) - 0.5) * s)
        d = cam["f"] + X[..., None] * cam["r"] + Y[..., None] * cam["u"]
        dz = d[..., 2]; k = np.where(dz < -1e-4, -cam["eye"][2] / np.minimum(dz, -1e-4), np.inf)
        q = np.hypot(cam["eye"][0] + k * d[..., 0] - ground[0], cam["eye"][1] + k * d[..., 1] - ground[1]) / ground[2]
        sh = 0.42 * (ground[3] if len(ground) > 3 else 1.0) * np.exp(-np.minimum(q, 9) ** 2 * 1.6) * min(1, (-cam["f"][2] - 0.03) / 0.1)
        img *= (1 - sh.reshape(-1, 1))
    return img


def _shade(n, base, spec, shin, cam, head=0.0):
    lights = [(-0.55 * cam["r"] + 0.85 * cam["u"] - 0.6 * cam["f"], 0.82),   # key: upper left, front
              (0.95 * cam["r"] + 0.15 * cam["u"] - 0.35 * cam["f"], 0.34),   # fill: right
              (0.25 * cam["r"] + 0.9 * cam["u"] + 0.75 * cam["f"], 0.42)]    # rim: behind, above
    out = base * (0.26 + 0.10 * (n @ cam["u"])[:, None])
    if head: out = out + head * np.clip(-(n @ cam["f"]), 0, None)[:, None] * base * np.clip(1 - 1.25 * base.mean(1, keepdims=True), 0, 1)   # dark parts only
    for l, k in lights:
        l = l / np.linalg.norm(l); h = l - cam["f"]; h = h / np.linalg.norm(h)
        out = out + k * (np.clip(n @ l, 0, None)[:, None] * base + (spec * np.clip(n @ h, 0, None) ** shin)[:, None])
    return out


def _occlusion(d, ss, strength):
    """Screen-space ambient occlusion from the depth buffer (darkens grooves, seams, cavities)."""
    hit = np.isfinite(d); far = np.where(hit, d, 1e6); occ = np.zeros_like(d); n = 0
    for r in (3 * ss, 7 * ss, 14 * ss):
        for a in np.arange(8) * np.pi / 4 + r:
            dx, dy = int(round(r * np.cos(a))), int(round(r * np.sin(a)))
            diff = far - np.roll(far, (dy, dx), (0, 1))           # > 0: the neighbour is in front
            occ += np.clip((diff - 0.15) / 2.5, 0, 1) * (diff < 12); n += 1
    occ = gaussian_filter(np.where(hit, occ / n, 0), 1.2 * ss)
    return np.where(hit, 1 - strength * 0.95 * np.clip(occ, 0, 0.8), 1.0)
