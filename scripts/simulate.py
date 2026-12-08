"""Usage: simulate.py output/vNN
Rigid fit simulation of the gear insert in the knob body, using assembled_preview_vNN.stl.
The insert is pushed along its insertion axis (meta.json "insert_axis"; vertical for v01-v03) and the
interference volume with the body is measured at each offset:
  - offset 0 = design position, + = lifted out, - = pushed deeper
Checks: free seat, snap interference while entering, hard stop below the seat, no free play above it.
"""
import sys, glob, json, os, numpy as np, trimesh, manifold3d as mf

D = sys.argv[1].rstrip("/")
t = trimesh.load(glob.glob(f"{D}/assembled_preview_*.stl")[0])
meta = json.load(open(f"{D}/meta.json")) if os.path.exists(f"{D}/meta.json") else {}
ax = np.array(meta.get("insert_axis", [0, 0, 1.0])); ax /= np.linalg.norm(ax)
parts = sorted(t.split(), key=lambda p: -p.volume)
body, ins = parts[0], parts[1]
M = lambda m: mf.Manifold(mf.Mesh(vert_properties=np.asarray(m.vertices, np.float32), tri_verts=np.asarray(m.faces, np.uint32)))
B, I = M(body), M(ins)
print(f"[{D}] insertion axis {np.round(ax, 3).tolist()}, insert extent along axis {np.ptp(ins.vertices @ ax):.1f} mm")
res = []
for dz in np.arange(12, -6.01, -0.25):
    v = (B ^ I.translate(tuple(ax * dz))).volume()
    res.append((round(dz, 2), v))
    if "-v" in sys.argv: print(f"  offset {dz:+6.2f} mm: interference {v:8.2f} mm3")
r = dict(res)
play = 0.0
for dz, v in sorted(res):                       # contiguous free travel upward from the seat
    if dz <= 0: continue
    if v > 0.5: break
    play = dz
ok = dict(seat=r[0.0] < 0.5, snap=max(v for dz, v in res if 0.4 < dz < 12) > 0.5, stop=r[-0.5] > 5, retained=r[0.5] > 0.5)
print("RESULT")
print(f"  seated without interference: {ok['seat']} ({r[0.0]:.2f} mm3)")
print(f"  snap interference while entering: {ok['snap']} (max {max(v for dz, v in res if 0.4 < dz < 12):.1f} mm3)")
print(f"  hard stop (0.5 mm deeper collides): {ok['stop']} ({r[-0.5]:.1f} mm3)")
print(f"  retained (0.5 mm lifted collides = no play): {ok['retained']} ({r[0.5]:.1f} mm3)")
print(f"  free axial play above the seat: {play:.2f} mm")
# screwdriver removal (v05+): flat blade 3.5 x 0.6 mm slid down the notch, then its tip pushed under the lid
for k, sl in enumerate(meta.get("pry_slots", [])):
    e0, rd, tg = np.array(sl["edge_world"]), np.array(sl["radial_world"]), np.array(sl["tangent_world"])
    def box(r0, r1, w, z0, z1):           # box in (radial, tangential, axial) around the notch, as manifold
        R = np.c_[rd, tg, ax]; cube = mf.Manifold.cube((r1 - r0, w, z1 - z0)).translate((r0, -w / 2, z0))
        return cube.transform(np.c_[R, e0])
    gap0, gap1 = -sl["clear"] + 0.1, sl["out"] - 0.1          # between lid edge and notch wall
    blade = box(gap0 + 0.1, gap0 + 0.7, 3.5, 0.05, 20.0)       # 0.6 mm thick blade standing in the notch
    tip = box(-1.2, gap0 + 0.7, 3.5, 0.05, sl["below"] - 0.05)  # tip pushed 1.2 mm under the lid edge
    lid_lift = box(-1.2, -0.2, 3.5, sl["below"], sl["below"] + 0.6)  # lid material right above the tip
    free_b, free_i = (B ^ blade).volume() + (B ^ tip).volume(), (I ^ blade).volume() + (I ^ tip).volume()
    grabs = (I ^ lid_lift).volume()
    ok[f"pry{k}"] = free_b < 0.05 and free_i < 0.05 and grabs > 0.5
    print(f"  screwdriver notch {k}: blade+tip clear of body {free_b:.2f} mm3, of insert {free_i:.2f} mm3; "
          f"lid material above the tip {grabs:.1f} mm3 -> {'OK' if ok[f'pry{k}'] else 'NO'}")
print("  VERDICT:", "PASS" if all(ok.values()) else "FAIL")
