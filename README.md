# Lancia Y gear knob: restored and 3D printable

This is a 3D-printable replacement for the gear knob of a Lancia Y (Ypsilon 840). It was rebuilt from a 3D
model of my own worn knob. The project has two parts:

- **The knob body.** The worn top is rebuilt "as new" while keeping the original ergonomics. It has the shaft
  bore with its keyway and a hole for the fixing screw.
- **A snap-in gear insert** with the shift pattern `1 3 5 / 2 4 R`. The numbers are large and engraved, so they
  stay readable without being felt under the palm. A flat screwdriver can pop the insert out.

Both parts come in one STL, ready to slice: [`output/v05/knob_and_insert_v05.stl`](output/v05/knob_and_insert_v05.stl).

## How it was made

1. **Real knob → 3D model with Hunyuan 3D.** I took the worn knob off the car, removed the gear-pattern top, and
   generated a realistic 3D model with [Hunyuan 3D](https://3d.hunyuan.tencent.com/)
   ([`input/hunyuan.stl`](input/hunyuan.stl)). The shape is right, but the model has no real size, the top rim
   is worn and chipped, and the inner bore is missing.
2. **Claude for the engineering.** [Claude Code](https://claude.com/claude-code) took over from there, with
   [`input/Pomello Lancia.stl`](input/Pomello%20Lancia.stl), a similar existing knob, as the reference for the
   gear-number insert. Starting from a few measurements taken with a caliper (stem Ø22 mm; shaft bore Ø11 mm,
   13 mm measured across the 3 mm wide keyway), the Python pipeline in [`scripts/`](scripts):
   - scales the scan so the stem is exactly Ø22 mm and finds the stem axis;
   - reslices the scan with planes that tilt smoothly from horizontal (stem) to the original top plane (head).
     Each slice is cleaned (chips filled, Fourier low-pass) and the stack is smoothed;
   - fits the **original top plane** on the rim (tilted 11°, apex about 85.5 mm above the base). Wear only
     removes material, so the fit uses an upper envelope. It then rebuilds the worn top analytically: original
     slope, uniform edges, and a shoulder rounded with R6 where the palm rests;
   - adds the shaft bore, keyway and screw hole, and the pocket with a ledge for the insert;
   - builds the insert: lid, short skirt with 8 snap tabs, numbers auto-sized to the lid and engraved 0.8 mm,
     a gentle 1.4 mm dome;
   - checks every version: watertight meshes, a **fit simulation** for the insert and a **palm-comfort test**
     against the original;
   - renders the images and the video in this README.
3. **Iterations.** Every design iteration is kept in `output/vNN/`, with the STLs, a preview and the exact
   script that generated it.

| Version | What changed |
|---|---|
| v01 | First rebuild: clean body, top cut flat at 77 mm, shaft bore + keyway, screw hole, snap-in gear insert |
| v02 | Smoother head, top edge rounded with R6 |
| v03 | Insert fit redesigned after the fit simulation found ~8 mm of play and no stop: a ledge for the lid plus 8 short snap tabs |
| v04 | **Original ergonomics restored** after the comfort test: v03 was 8–11 mm too low and flat, while the original top is tilted 11° and rises to ~85–88 mm. The original slope and shoulder were rebuilt from the scan |
| v05 | **Bigger numbers** (7.25 mm instead of 5.5 mm) thanks to an insert opening 3 mm wider per side. **Screwdriver removal**: two 5 mm notches at the lid edge, a softer snap back angle (29°) and a relief groove under the ledge |

## Print

| File (latest: `output/v05/`) | Content |
|---|---|
| `knob_and_insert_v05.stl` | **Both parts**, laid out for printing |
| `knob_body_v05.stl` / `gear_insert_v05.stl` | Single parts |
| `assembled_preview_v05.stl` | Insert mounted in the body, for checking only (**do not print**) |

- **Material:** PETG or ASA. A car interior gets hot, so avoid PLA.
- **Body:** stands upright on its base. Use 4 perimeters and 30–40 % infill. Use tree supports from the build
  plate under the head, which overhangs on the front side.
- **Insert:** numbers up, tabs down, layer height 0.12–0.16 mm for crisp digits. The engraved digits can be
  filled with paint, or printed in another colour by changing filament at the last 0.8 mm.
- **Fit tuning:** if the insert is too tight or too loose, change `SNAP` / `CLEAR` in `scripts/build.py` and
  regenerate.

### Assembly and removal

1. Slide the body onto the gear lever. The keyway sets the rotation.
2. Through the opening, put the fixing screw in and tighten it (M6 assumed, Ø6.5 mm hole, Ø13 mm seat). The
   screw head fits through the opening.
3. Press the insert in until the lid sits on the ledge, and the tabs click under it. It fits both ways round
   (it is symmetric under a 180° turn).
4. **To remove it**, put a small flat screwdriver into one of the two notches at the sides of the lid. Slide the
   tip under the lid edge and twist or lever it. The 29° back angle on the tabs lets the insert pop out without
   breaking them.

## Key dimensions (mm)

| | |
|---|---|
| Stem / shaft bore | Ø22 outside, Ø11 bore + 3 mm keyway (13 mm across), 28 deep, entry chamfer |
| Screw | vertical Ø6.5 hole from the bore to the cup floor, Ø13 flat seat |
| Height | 88 (top plane tilted 11°, as the original) |
| Insert | lid 26.8 × 26.7, 2.6 thick + 1.4 dome, flush with the lip; skirt 4.6 deep, 8 tabs, 0.25 radial snap |
| Numbers | 7.25 high, bold, engraved 0.8, with a small H gate |

## Verification

- **Fit** (`scripts/simulate.py output/v05`): the insert is pushed along its tilted axis and its overlap with
  the body is measured. **v05 passes every check:** it seats without interference, hits a hard stop 0.5 mm
  deeper, has no axial play, and snaps in while entering. A 3.5 × 0.6 mm screwdriver blade fits in both
  notches, and its tip reaches 1.2 mm under the lid.
- **Palm comfort** (`scripts/comfort.py`, full results in [`reports/comfort_test.md`](reports/comfort_test.md)):
  each version is compared with the original scan, in the frame of the original top. The contact test models a
  cupped palm pressing on a soft-tissue layer. It is a simple model, good for comparing versions, not a
  validated biomechanical simulation.

| model | rim apex / tilt | palm-surface deviation RMS | flank deviation RMS | 20 N palm contact: area / peak pressure |
|---|---|---|---|---|
| original scan | 85.6 mm / 11° | – | – | 19.5 cm² / 23 kPa |
| v03 | 77.0 mm / 0° | 6.7 mm | 2.1 mm | 19.8 cm² / 24 kPa (off-centre by 18 mm) |
| v05 | 84.8 mm / 10.8° | 1.7 mm | 0.6 mm | 22.1 cm² / 18 kPa |

## Assumptions to check on the car

- The fixing screw is **vertical**, reached through the insert opening. If yours is a cross pin, a transverse
  hole has to be added.
- Bore depth (28 mm) and screw size (M6) are estimates.
- The keyway direction (`KEY_ANGLE`) and the gear pattern (`GEAR_ROWS`, R bottom right) are set in
  `scripts/build.py`.

## Regenerate

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt     # ffmpeg is also needed for the video
.venv/bin/python scripts/analyze.py                 # scale + axis of the scan -> build/profiles_raw.npz
.venv/bin/python scripts/build.py                   # STLs -> output/vNN/ (NN = VERSION in build.py)
.venv/bin/python scripts/simulate.py output/v05     # insert fit + screwdriver access
.venv/bin/python scripts/comfort.py                 # palm comfort vs the original -> reports/
.venv/bin/python scripts/render.py all output/v05   # preview.png, docs/images/*, docs/media/*.mp4
```

For a new version, bump `VERSION` and run `bash scripts/release.sh`: it builds, verifies, archives and regenerates every image and the video.

All parameters (measurements, insert, numbers, notches, smoothing…) are in the `P` dictionary at the top of
`scripts/build.py`. For a new iteration, bump `VERSION`, rebuild, run the simulation and the comfort test, copy
the script to `output/vNN/build_vNN.py` and add a row to the version table. The archived `build_v01.py` to
`build_v03.py` are snapshots from before the files were moved and renamed. They used the old paths and file
names.

```
input/      hunyuan.stl (Hunyuan 3D model of the worn knob), Pomello Lancia.stl (reference knob)
scripts/    analyze.py, build.py, simulate.py, comfort.py, render.py
output/vNN/ STLs, preview.png, meta.json, build_vNN.py   (v01 ... v05)
reports/    comfort_test.md / .png
docs/       images/ and media/ used by this README
```

## Gallery (v05)

| | |
|---|---|
| ![restored knob](docs/images/knob_hero.png) | ![gear insert, top view](docs/images/knob_top_numbers.png) |
| ![insert lifted out](docs/images/knob_exploded.png) | ![side view: the 11° top tilt](docs/images/knob_side.png) |

**Hunyuan 3D model of the worn knob vs the restored knob**
![original vs restored](docs/images/original_vs_restored.png)

**Evolution v01 → v05**
![evolution](docs/images/evolution.png)

**Sections in the original top-plane frame: original scan (red), v03 (grey), v05 (blue)**
![sections](docs/images/sections_original_v03_latest.png)

**Palm comfort test: height map and palm pressure at 20 N**
![comfort test](docs/images/comfort_test.png)

**Print layout**
![print layout](docs/images/print_layout.png)

### Video

Turntable with a slow tilt: body in anthracite, gear insert in silver, engraved numbers in black.

![turntable](docs/media/knob_v05.gif)

▶ Full-quality MP4: [`docs/media/knob_v05.mp4`](docs/media/knob_v05.mp4)
