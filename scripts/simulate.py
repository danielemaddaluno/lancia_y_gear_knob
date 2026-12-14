"""Usage: simulate.py output/vNN [-v]
Fit simulation of the gear insert / cap in the knob body.

1. Straight insertion: the insert is pushed along its axis (meta.json "insert_axis"; vertical for v01-v03) and the
   interference volume with the body is measured at each offset (0 = design position, + = lifted, - = deeper).
   Checks: free seat, snap interference while entering, hard stop below the seat, no free play above it.
2. Side play: the seated insert is shifted 0.3 mm in 8 directions; it must touch the body (v06+).
3. Screwdriver access in the removal notch: v05 checks an idealised blade, v06+ searches how far a straight rigid blade
   really gets under the cap edge without touching anything.
4. Removal (v06+): the cap is tilted about its far edge, as when it is levered out from the notch. At every angle the
   position with the least interference is searched; it must stay at the level of the straight insertion snap
   (= nothing jams, only the tabs have to flex) and the cap must come free.
5. Snap forces (v06+): cantilever-beam estimate for PETG from the tab dimensions in meta.json "snap".
"""
import sys
import numpy as np
import manifold3d as mf
from versions import blade_reach, lever_pose, load_parts, manifold

E_PETG, MU = 1900.0, 0.30                 # MPa, friction coefficient PETG on PETG
STRAIN_OK = 2.0                           # %, repeated assembly, printed PETG

D = sys.argv[1].rstrip("/")
body, ins, meta = load_parts(D)
ax = np.array(meta.get("insert_axis", [0, 0, 1.0])); ax /= np.linalg.norm(ax)
B, I = manifold(body), manifold(ins)
new = "snap" in meta                      # checks that only make sense for the v06+ cap

# ---- 1. straight insertion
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
snap_v = max(v for dz, v in res if 0.4 < dz < 12)
ok = dict(seat=r[0.0] < (1.5 if new else 0.5), snap=snap_v > 0.5, stop=r[-0.5] > 5, retained=r[0.5] > 0.5)
print("RESULT")
print(f"  seated without interference{' (light preload of the tabs included)' if new else ''}: {ok['seat']} ({r[0.0]:.2f} mm3)")
print(f"  snap interference while entering: {ok['snap']} (max {snap_v:.1f} mm3)")
print(f"  hard stop (0.5 mm deeper collides): {ok['stop']} ({r[-0.5]:.1f} mm3)")
print(f"  retained (0.5 mm lifted collides = no play): {ok['retained']} ({r[0.5]:.1f} mm3)")
print(f"  free axial play above the seat: {play:.2f} mm")

# ---- 2. side play
e1 = np.cross([0, 1.0, 0], ax); e1 /= np.linalg.norm(e1); e2 = np.cross(ax, e1)
if new:
    side = [(B ^ I.translate(tuple(0.3 * (np.cos(a) * e1 + np.sin(a) * e2)))).volume() for a in np.arange(8) * np.pi / 4]
    ok["side"] = min(side) > r[0.0] + 0.2
    print(f"  no side play beyond 0.3 mm in any direction: {ok['side']} (min {min(side):.2f} mm3)")

# ---- 3. screwdriver access
if new:
    reach, r0, lean = blade_reach(B, I, meta, ax)
    ok["blade"] = reach >= 1.0
    print(f"  screwdriver (straight 5 x 0.8 mm blade) leans in by {lean:.0f} deg and reaches {reach:.1f} mm under the cap edge (needs 1.0) -> {'OK' if ok['blade'] else 'NO'}")
for k, sl in enumerate([] if new else meta.get("pry_slots", [])):        # v05
    e0, rd, tg = np.array(sl["edge_world"]), np.array(sl["radial_world"]), np.array(sl["tangent_world"])
    def box(r0, r1, w, z0, z1):           # box in (radial, tangential, axial) around the notch, as manifold
        R = np.c_[rd, tg, ax]; cube = mf.Manifold.cube((r1 - r0, w, z1 - z0)).translate((r0, -w / 2, z0))
        return cube.transform(np.c_[R, e0])
    gap0 = -sl["clear"] + 0.1
    blade = box(gap0 + 0.1, gap0 + 0.7, 3.5, 0.05, 20.0)       # 0.6 mm thick blade standing in the notch
    tip = box(-1.2, gap0 + 0.7, 3.5, 0.05, sl["below"] - 0.05)  # tip pushed 1.2 mm under the lid edge
    lid_lift = box(-1.2, -0.2, 3.5, sl["below"], sl["below"] + 0.6)  # lid material right above the tip
    free_b, free_i = (B ^ blade).volume() + (B ^ tip).volume(), (I ^ blade).volume() + (I ^ tip).volume()
    grabs = (I ^ lid_lift).volume()
    ok[f"pry{k}"] = free_b < 0.05 and free_i < 0.05 and grabs > 0.5
    print(f"  screwdriver notch {k}: blade+tip clear of body {free_b:.2f} mm3, of insert {free_i:.2f} mm3; "
          f"lid material above the tip {grabs:.1f} mm3 -> {'OK' if ok[f'pry{k}'] else 'NO'}")

# ---- 4. levering the cap out: rotation about the far edge, with the least-interference shift at each angle
if new:
    p0 = np.array(meta["far_edge_world"])
    path, s, l = [], 0.0, 0.0
    for deg in np.arange(1, 26, 1.0):
        best = min(((B ^ I.transform(lever_pose(meta, ax, deg, s + ds, l + dl))).volume(), s + ds, l + dl)
                   for ds in (-0.3, -0.15, 0, 0.15, 0.3) for dl in (0, 0.1, 0.25))
        s, l = best[1], best[2]; path.append((deg, *best))
        if "-v" in sys.argv: print(f"  tilt {deg:4.0f} deg: interference {best[0]:6.2f} mm3 (slide {s:+.2f}, lift {l:.2f})")
    worst = max(path, key=lambda q: q[1]); free = [q[0] for q in path if all(x[1] < 0.3 for x in path if x[0] >= q[0])]
    ok["lever"] = worst[1] <= 1.1 * snap_v and bool(free)      # 10 % tolerance on the volume measurement
    print(f"  levering out: interference never above {worst[1]:.1f} mm3 (at {worst[0]:.0f} deg; straight snap {snap_v:.1f}), "
          f"free from {free[0] if free else float('nan'):.0f} deg -> {'OK, nothing jams' if ok['lever'] else 'NO'}")

    # ---- 5. forces
    q = meta["snap"]; L, t, w, y = q["length"], q["thickness"], q["width"], q["deflection"]
    strain = 1.5 * t * y / L ** 2 * 100; bend = w * t ** 2 * E_PETG * strain / 100 / (6 * L)
    fz = lambda deg: bend * q["tabs"] * (MU + np.tan(np.radians(deg))) / (1 - MU * np.tan(np.radians(deg)))
    push, pull = fz(q["lead_deg"]), fz(q["back_deg"])
    arm = 2 * np.linalg.norm(np.array(meta["pry_slots"][0]["edge_world"]) - p0) / 2
    ring = np.linalg.norm(np.array(meta["insert_transform"])[:3, 3] - p0)
    lever = pull * ring / arm; blade = lever * 4.0 / 100                        # 4 mm tip arm, 100 mm handle
    ok["strain"] = strain < STRAIN_OK; ok["hold"] = 35 < pull < 120
    print(f"  tabs (PETG, {q['tabs']} x {w:.1f} x {t} mm, {L:.1f} mm long): bending strain {strain:.2f} % (limit {STRAIN_OK} %) -> {'OK' if ok['strain'] else 'NO'}")
    print(f"  estimated forces: push in {push:.0f} N, straight pull-out {pull:.0f} N, at the notch edge at most {lever:.0f} N"
          f" = about {blade:.0f} N on a screwdriver handle -> {'OK' if ok['hold'] else 'NO'}")
print("  VERDICT:", "PASS" if all(ok.values()) else "FAIL " + str([k for k, v in ok.items() if not v]))
