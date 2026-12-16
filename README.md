# Lancia Y gear knob: restored and 3D printable

A 3D-printable replacement for the gear knob of a Lancia Y (Ypsilon 840), rebuilt from photos of my own worn knob.

[![the restored knob turns, the cap comes off, and the hollow inside is shown from above and from below](docs/media/knob_v06.webp)](docs/media/knob_v06.mp4)

The cap comes off and the knob shows its inside: from above the cavity with the flat screw seat, from below the shaft bore
with its keyway. Along the stem axis the screw hole goes right through. (Click for the full-quality video.)

It is made of two parts:

- **The knob body**: the worn head rebuilt "as new" with the original ergonomics, the shaft bore with its keyway, and
  the neck that the fixing screw clamps on the gear lever.
- **A snap-in gear cap** with the pattern `1 3 5 / 2 4 R`. The numbers are 9 mm high and centred on the head. They are
  engraved, so the palm does not feel them. The cap clicks in firmly and comes out with a flat screwdriver.

**Ready to slice:** [`output/v06/knob_and_insert_v06.stl`](output/v06/knob_and_insert_v06.stl) (GitHub shows STL files in
an interactive 3D viewer).

| | |
|---|---|
| ![restored knob](docs/images/knob_hero.png) | ![gear cap seen from above](docs/images/knob_top_numbers.png) |
| ![cap lifted](docs/images/knob_exploded.png) | ![side view](docs/images/knob_side.png) |

**Contents:** [How it was made](#how-it-was-made) · [Evolution](#evolution) · [Print](#print) ·
[Assembly and removal](#assembly-and-removal) · [Dimensions](#key-dimensions) · [Verification](#verification) ·
[Regenerate](#regenerate) · [Final result](#final-result)

## How it was made

### 1. From 8 photos to a 3D model, with Hunyuan 3D

The knob was taken off the car and separated into its two pieces, the worn body and the gear cap. Each piece was turned
into a 3D model from ordinary photos, with the online studio of Tencent's Hunyuan 3D:
**<https://3d.hunyuan.tencent.com/studio/creation/model/high>**

[![in the Hunyuan 3D studio: 8 photos of the gear cap, the 3D model being generated, the finished model of the knob body](docs/media/hunyuan_3d_studio.webp)](docs/media/hunyuan_3d_studio.mp4)

The clip comes from a recording of my own session (click for the full-quality video): the 8 photos of the gear cap in their
slots, the cap being generated as a cloud of points, and the finished model of the knob body, which I had generated before
it in the same way. The dark 3D view is brightened and cleaned of video noise to make it readable. The steps were:

1. Take **8 photos** of the piece from different sides: all around it, plus top and bottom.
2. In the studio choose 模型生成 (*model generation*) → 高模生成 (*high-detail model*) → 图生3D (*image to 3D*).
3. Select **多视图** (*multi-view*) and drop each photo into the slot of its point of view (2 to 8 photos are accepted).
4. Model version: 3D生成 V3.6. Set **模型面数** (*number of faces*) to **50k**, which is plenty for this shape and keeps the
   files light.
5. Press 立即生成 (*generate now*), then download the result as STL.

**The gear cap: the 8 photos in the multi-view slots, with 50k faces selected**

![Hunyuan 3D, multi-view input of the gear cap](input/hunyuan_gear_from_2d.png)

**The knob body: the generated model in the studio**

![Hunyuan 3D, generated model of the knob body](input/hunyuan_body.png)

**The two models as downloaded**: [`input/hunyuan_body.stl`](input/hunyuan_body.stl) and
[`input/hunyuan_gear.stl`](input/hunyuan_gear.stl)

![the two Hunyuan 3D models](docs/images/hunyuan_models.png)

The shape is faithful, including the wear: chipped rim, scratches, the ring marks on the stem. What the models do not
have is a real size, the shaft bore and the digits on the cap, which were lost.

### 2. From the 3D model to a printable part, with Claude

[Claude Code](https://claude.com/claude-code) did the engineering, from the two models, a few caliper measurements and
[`input/initial_proj_gear_and_body.stl`](input/initial_proj_gear_and_body.stl), a similar knob that gave the first idea
for a separate part with the numbers. The Python pipeline in [`scripts/`](scripts):

- **scales** the scan to the real stem (Ø22 mm) and corrects its height (+3.3 %) so that the screw opening matches the
  caliper: 28 mm above the screw seat on the high side, 24 mm on the low side;
- **recovers the original palm surface**. The original cap covered almost the whole head, so the surface under the palm is
  the top of the cap, not the rim of the body. It is rebuilt from the seat of the cap in the body scan, plus the 2 mm
  thickness of the cap;
- **rebuilds the head** as one smooth closed solid, without the wear: smooth side walls and a rounded shoulder;
- **cuts the gear cap out of that solid**, so cap and body are flush by construction. The outline of the cap is the outline
  of the head, 5 mm further in, and the numbers are centred on it;
- adds the **bore, keyway, screw neck**, snap tabs and screwdriver notch;
- **checks every version**: fit simulation, caliper check of the STL files, palm comfort against the original;
- renders every picture and video on this page.

| Hunyuan 3D model → restored knob | Sections: original, v03, v05, v06 |
|---|---|
| ![before and after](docs/images/original_vs_restored.png) | ![sections](docs/images/profiles.png) |

The requests that drove each step are in [`Prompts.txt`](Prompts.txt).

## Evolution

![the six versions, one after the other](docs/evolution/evolution.gif)

Each card shows the knob, its numbers, what changed on the surface since the previous version (red = higher, blue = lower)
and a dimensioned section. Every version is kept in `output/vNN/` with its STL files and the script that generated it.

<details open>
<summary><b>v06: full-size cap, centred numbers, real depths</b> (current)</summary>
<br>

![v06](docs/evolution/v06.png)

- **Fits the lever**: the bore is 61 mm deep (it was 28) and the screw neck is 2 mm thick (it was 6.6). Stem, bore and
  keyway widths are unchanged, because they were printed and fit perfectly.
- **Better grip**: the scan of the cap showed that v04 and v05 had copied the seat *under* the original cap. They were
  almost 5 mm too low under the palm. v06 follows the real palm surface.
- **Numbers centred** on the head, and bigger (9 mm instead of 7.25).
- **Cap**: no play, one way round only, one screwdriver notch with an undercut where the blade gets a real grip.

[`knob_and_insert_v06.stl`](output/v06/knob_and_insert_v06.stl) · [all files](output/v06)
</details>

<details>
<summary><b>v05: bigger numbers, screwdriver notches</b></summary>
<br>

![v05](docs/evolution/v05.png)

Opening 3 mm wider per side, so the numbers grow from 5.5 to 7.25 mm. Two notches for a screwdriver and softer snap tabs.

[`knob_and_insert_v05.stl`](output/v05/knob_and_insert_v05.stl) · [all files](output/v05)
</details>

<details>
<summary><b>v04: tilted top, as on the original</b></summary>
<br>

![v04](docs/evolution/v04.png)

A comfort test showed that the flat top was much lower than the original. The top is now tilted 11° with the original slope.

[`knob_and_insert_v04.stl`](output/v04/knob_and_insert_v04.stl) · [all files](output/v04)
</details>

<details>
<summary><b>v03: the insert gets a ledge and real snap tabs</b></summary>
<br>

![v03](docs/evolution/v03.png)

A fit simulation found that the insert of v02 had nothing to rest on. It now sits on a ledge, held by 8 short snap tabs.

[`knob_and_insert_v03.stl`](output/v03/knob_and_insert_v03.stl) · [all files](output/v03)
</details>

<details>
<summary><b>v02: smoother head, rounded top edge</b></summary>
<br>

![v02](docs/evolution/v02.png)

The top edge is rounded with a 6 mm radius where the hand rests.

[`knob_and_insert_v02.stl`](output/v02/knob_and_insert_v02.stl) · [all files](output/v02)
</details>

<details>
<summary><b>v01: first rebuild, flat top, snap-in insert</b></summary>
<br>

![v01](docs/evolution/v01.png)

Clean body from the scan, top cut flat at 77 mm, shaft bore with keyway, screw hole and a separate insert with the numbers.

[`knob_and_insert_v01.stl`](output/v01/knob_and_insert_v01.stl) · [all files](output/v01)
</details>

## Print

| File in [`output/v06/`](output/v06) | Content |
|---|---|
| [`knob_and_insert_v06.stl`](output/v06/knob_and_insert_v06.stl) | **Both parts**, laid out for printing |
| [`knob_body_v06.stl`](output/v06/knob_body_v06.stl), [`gear_insert_v06.stl`](output/v06/gear_insert_v06.stl) | Single parts |
| [`gear_numbers_inlay_v06.stl`](output/v06/gear_numbers_inlay_v06.stl) | Optional: the digits as a solid that fills the engraving, for two-colour printing |
| [`assembled_preview_v06.stl`](output/v06/assembled_preview_v06.stl) | Cap mounted on the body, for checking only (**do not print**) |

![print layout](docs/images/print_layout.png)

- **Material:** PETG or ASA. A car interior gets hot, so avoid PLA.
- **Body:** upright on its base, 4 perimeters, 30–40 % infill, tree supports from the build plate under the head. The inner
  cavity is shaped to print without supports. The underside of the screw neck is a small ring over the bore that the
  slicer bridges. The neck carries the screw, so print the layers from 58 to 66 mm with 100 % infill.
- **Cap:** numbers up, tabs down, 0.12 mm layers for a smooth dome, supports under the wings around the tabs. Fill the
  engraved digits with paint, or use the inlay STL with a second colour.
- **Fit tuning:** if the cap is too tight or too loose on your printer, change `SNAP` (tabs) or `CLEAR` (gap around the
  cap) in `scripts/build.py` and regenerate.

## Assembly and removal

1. Slide the body onto the gear lever. The keyway sets the rotation.
2. Put the screw in through the opening and tighten it on the flat seat. A washer spreads the load on the 2 mm neck. Use
   moderate torque: it is plastic, not metal as in the original.
3. Press the cap in, `1 3 5` on the high side where the notch is, until it clicks. It fits only this way round.
4. **To remove it**, put a flat screwdriver (blade up to 5 × 0.8 mm) into the notch behind `3`, lean it outwards so that
   the tip goes under the cap, and push the handle down. The cap pops out and can be pressed in again.

![how to remove the cap](docs/images/cap_removal.png)

![underside of the cap: 8 snap tabs](docs/images/cap_underside.png)

## Key dimensions

<img src="docs/images/section_dimensions.png" alt="dimensioned section" width="420">

| mm | v06 | |
|---|---|---|
| Stem, outer diameter | 22 | measured on the real knob, printed and verified |
| Shaft bore | Ø11, 13 across the keyway, keyway 3 wide | measured, printed and verified |
| Base → underside of the screw neck | 61 | measured |
| Screw neck | 2 thick, Ø6.5 hole | 1 mm of metal in the original; hole printed and verified |
| Screw seat → edge of the opening | 28 high side, 24 low side | measured |
| Overall height | 94 | about 1 more than the original, because of the thicker neck |
| Gear cap | 37.6 × 41.9, 2.6 thick, 0.2 gap all around | |
| Numbers | 9 high, engraved 0.8 | |

## Verification

These are checks on the digital model (see [Final result](#final-result) below for the printed part installed in the car).

- **Caliper check** (`scripts/measure.py`): measures the exported STL files. Every measured dimension above is within 0.1 mm,
  the cross-section of the stem is identical to v05, and the numbers are centred on both the head and the cap.
- **Fit** (`scripts/simulate.py`): pushes the cap in along its axis and measures the overlap with the body. It seats without
  interference, stops hard, has no play in any direction, and snaps. A straight 5 × 0.8 mm blade reaches 1.8 mm under
  the edge, and the cap levers out without jamming. Estimated forces in PETG: about 77 N to push it in, 65 N to pull it
  straight out, and about 1 N on the handle of a screwdriver. The tabs bend 1.3 %, below the 2 % limit used for PETG.
- **Palm comfort** (`scripts/comfort.py`, [full report](reports/comfort_test.md)): compares each version with the original
  knob, cap included.

| | palm height / tilt | distance from the original palm surface (RMS) | flanks (RMS) | palm contact at 20 N: area / peak |
|---|---|---|---|---|
| original | 90.7 mm / 16.5° | – | – | 18.1 cm² / 18 kPa |
| v03 | 77.9 mm / 2.4° | 12.7 mm | 3.1 mm | 20.0 cm² / 23 kPa |
| v05 | 85.5 mm / 13.9° | 4.9 mm | 1.1 mm | 22.2 cm² / 18 kPa |
| **v06** | **91.3 mm / 17.0°** | **0.65 mm** | **0.6 mm** | **18.4 cm² / 17 kPa** |

![palm comfort](docs/images/comfort_test.png)

v06 is built from the same recovered surface it is compared with, so a small distance is expected: it shows that the
original shape was kept, not that a hand has tested it. The contact test is a simple model of a cupped palm on soft
tissue. It is good for comparing versions, not a validated biomechanical simulation.

## Assumptions to check on the car

- Screw size: the Ø6.5 hole suits an M6. The head or washer can be up to Ø12 to pass straight through the opening.
- Keyway direction (`KEY_ANGLE`): it faces the high side, gears 1 3 5. Change it if your lever has it elsewhere.

## Regenerate

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt     # ffmpeg is also needed for the videos
.venv/bin/python scripts/analyze.py                 # scale and axis of the scan -> build/profiles_raw.npz
.venv/bin/python scripts/build.py                   # STL files -> output/vNN/ (NN = VERSION in build.py)
.venv/bin/python scripts/simulate.py output/v06     # cap fit, screwdriver access, forces
.venv/bin/python scripts/measure.py output/v06      # caliper check of the STL files
.venv/bin/python scripts/comfort.py                 # palm comfort against the original -> reports/
.venv/bin/python scripts/render.py all output/v06   # preview, gallery, evolution cards, videos
```

Every parameter is in the `P` dictionary at the top of `scripts/build.py`. For a new version, bump `VERSION`, add its title
to `VERSIONS` in `scripts/render.py` and run `bash scripts/release.sh`: it builds, verifies, archives the script and
regenerates every picture. The archived `build_vNN.py` files are snapshots and still use the file names of their time.

```
input/       hunyuan_body.stl, hunyuan_gear.stl     Hunyuan 3D models of the worn knob and of its gear cap
             hunyuan_body.png, hunyuan_gear_from_2d.png   screenshots of the Hunyuan 3D studio
             initial_proj_gear_and_body.stl         similar knob, first idea for the gear insert
scripts/     analyze, build, simulate, measure, comfort, render; versions and raster are helpers; release.sh;
             hunyuan_clip (cuts the clip of the Hunyuan 3D studio from the screen recording, not in the repository: 125 MB)
output/vNN/  STL files, preview.png, meta.json, build_vNN.py   (v01 ... v06)
reports/     comfort_test.md / .png
docs/        images/, evolution/ and media/ (clips) used by this README
```

## Final result

v06 was 3D-printed (black body, white snap-in gear cap) and installed on the Lancia Y gear lever.

[![removing the worn knob, fitting the v06 body and tightening the screw, and snapping the gear cap in place](docs/media/installation.gif)](docs/media/installation.mp4)

4× timelapse of the installation in the car: removing the old worn knob with a hex key, sliding the new body onto the lever, tightening the fixing screw, and snapping the gear cap into place ([watch the full-speed video with audio](docs/media/installation.mp4)).

| Front view (`1 3 5 / 2 4 R`) | Side view | Angled view |
|---|---|---|
| ![printed v06 gear knob installed in the car, front view](docs/images/result_1.jpg) | ![printed v06 gear knob installed in the car, side view](docs/images/result_2.jpg) | ![printed v06 gear knob installed in the car, angled view](docs/images/result_3.jpg) |

**Full-quality videos:** [restored knob](docs/media/knob_v06.mp4) · [Hunyuan 3D studio](docs/media/hunyuan_3d_studio.mp4) · [evolution](docs/evolution/evolution.mp4) · [installation in the car](docs/media/installation.mp4)