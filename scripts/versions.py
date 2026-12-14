"""Shared loader for the archived versions (output/vNN): returns body and gear insert in the assembled position."""
import glob, json, os
import numpy as np, trimesh, manifold3d as mf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def all_versions():
    return sorted(glob.glob(os.path.join(ROOT, "output/v[0-9]*")))


def load_parts(D):
    """(body, insert, meta). v04+: single STLs + meta["insert_transform"]; v01-v03: split of the assembled preview.
    (The assembled preview of v06+ cannot be split: cap and seat touch and share vertices.)"""
    D = D.rstrip("/"); f = os.path.join(D, "meta.json")
    meta = json.load(open(f)) if os.path.exists(f) else {}
    one = lambda pat: trimesh.load(glob.glob(os.path.join(D, pat))[0])
    if "insert_transform" in meta:
        ins = one("gear_insert_v*.stl"); ins.apply_transform(np.array(meta["insert_transform"]))
        return one("knob_body_v*.stl"), ins, meta
    body, ins = sorted(one("assembled_preview_v*.stl").split(), key=lambda p: -p.volume)[:2]
    return body, ins, meta


def lever_pose(meta, ax, deg, slide=0.0, lift=0.0):
    """Transform (3x4) of the cap when its notch side is levered up by deg about its far edge (v06+)."""
    p0 = np.array(meta["far_edge_world"]); rd = np.array(meta["pry_slots"][0]["radial_world"]); t = np.cross(ax, rd)
    a = np.radians(deg); K = np.array([[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]])
    R = np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K
    if (R @ rd) @ ax < 0: R = R.T
    return np.c_[R, p0 - R @ p0 + slide * rd + lift * ax]


def blade_mesh(meta, ax, r0, lean, thick=0.8, width=5.0, length=30.0):
    """Flat screwdriver blade standing on the floor of the removal notch: inner corner of the tip r0 mm from the edge of
    the pocket (negative = under the cap), leaning outwards by `lean` degrees."""
    s = meta["pry_slots"][0]; e0, rd, tg = (np.array(s[k]) for k in ("edge_world", "radial_world", "tangent_world"))
    a = np.radians(lean); up = np.sin(a) * rd + np.cos(a) * ax; out = np.cos(a) * rd - np.sin(a) * ax
    m = trimesh.creation.box((thick, width, length)); m.apply_translation([thick / 2, 0, length / 2])
    T = np.eye(4); T[:3, :3] = np.c_[out, tg, up]; T[:3, 3] = e0 + r0 * rd + (0.05 + thick * np.sin(a)) * ax
    m.apply_transform(T); return m


def blade_reach(B, I, meta, ax):
    """Deepest position of a straight blade under the cap without touching anything: (reach mm, r0, lean)."""
    s = meta["pry_slots"][0]; near = mf.Manifold.sphere(14.0, 24).translate(tuple(s["edge_world"])); both = (B ^ near) + (I ^ near)
    for r0 in np.arange(-3.0, 0.5, 0.1):
        for lean in np.arange(0, 56, 2.5):
            if (both ^ manifold(blade_mesh(meta, ax, r0, lean))).volume() < 0.01: return -s["clear"] - r0, r0, lean
    return 0.0, 0.0, 0.0


def manifold(m):
    return mf.Manifold(mf.Mesh(vert_properties=np.asarray(m.vertices, np.float32), tri_verts=np.asarray(m.faces, np.uint32)))
