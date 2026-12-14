# CLAUDE.md: context for resuming this project

3D-printable gear knob for a Lancia Y (Ypsilon 840): the knob body, restored from Hunyuan 3D models of the user's worn
knob, plus a snap-in gear cap with the numbers. The project will be published on GitHub.

- **Language:** the user writes in Italian, so chat replies are in Italian. **All project files (code, comments, docs, file
  names, script output) are in English** (user request, 2026-12-08).
- **Request log:** `Prompts.txt` (the user's requests in order, in English). Add every new request there, translated. User
  documentation and the GitHub page: `README.md`.

## Inputs (`input/`, do not modify)
- `hunyuan_body.stl` (was `hunyuan.stl`): Hunyuan 3D model of the worn body, cap removed. Arbitrary units, Z up, solid stem
  (no bore), worn rim. About 3 % too short compared with the caliper.
- `hunyuan_gear.stl`: Hunyuan 3D model of the original gear cap. Digits lost. Own scale and orientation. Four clips.
- `hunyuan_body.png`, `hunyuan_gear_from_2d.png`: screenshots of the Hunyuan studio, used in the README. The second one shows
  the 8 photos of the cap: the only pictures of the real part, and proof of the pattern `1 3 5 / 2 4 R`.
- `hunyuan_3d_studio.mov`: the user's screen recording of the Hunyuan studio (24 s, 125 MB). **Gitignored: GitHub refuses files
  above 100 MB.** Only its short clip is published (`scripts/hunyuan_clip.py`).
- `initial_proj_gear_and_body.stl` (was `Pomello Lancia.stl`): similar knob, only inspiration for v01. Origin and licence
  unknown: check them before publishing.

## Measurements from the user (caliper, real knob)
- Stem outer Ø22, bore Ø11, 13 across the keyway, keyway 3 wide, screw hole Ø6.5. **Printed and perfect: NEVER change these
  widths** (`CYL_R`, `BORE_D`, `KEY_W`, `KEY_R`, `SCREW_D`). `measure.py` compares the stem section with v05.
- Base → underside of the screw neck 61. Neck 2 thick (1 in the original, metal).
- Flat screw seat → edge of the screw opening: 28 on the high side, 24 on the low side. This reading was confirmed by the scan,
  whose opening edges differ by 4.01 mm.

## Frames and names
- World: Z up, stem axis at x=y=0, base z=0, head symmetric about x=0. **+y = high side** (gears 1 3 5, removal notch),
  −y = low side with the bulge (2 4 R).
- "Top frame": plane through the scan rim, tilt 11.40°, height 88.34, centre y=−8.46 (`TW` / `insert_transform`). Slices tilted
  relative to it need `shift(s)` to be converted to top-frame xy.
- "Insert", "lid" and "cap" are the same part. File names keep `gear_insert`.

## Pipeline (Python 3.15 in `.venv`, `requirements.txt`, ffmpeg for the videos)
1. `scripts/analyze.py` → `build/profiles_raw.npz` (gitignored): scale, stem axis, opening edges, slices.
2. `scripts/build.py` (all parameters in the `P` dict; current VERSION=6) → `output/vNN/`:
   - z of the scan stretched by 1.0332 so that the opening edges match 61+2+28 / 61+2+24.
   - `original_palm()`: **the original cap covered almost the whole head**, so the original palm surface = seat in the scan +
     2.0 mm cap (`CAP_T_ORIG`), fitted with a polynomial. v04/v05 had copied the seat itself.
   - Head wall: one smooth robust fit (cos series × cubic in z, upper envelope because wear only removes material), closed by
     the palm surface with a rounded shoulder (`SHOULDER_R` 8).
   - Cap cut out of the closed solid, so it is flush by construction. Outline = head silhouette offset inwards by `RIM`,
     hence centred. Numbers auto-sized and centred on it. R is condensed to the width of the left column for symmetry.
   - Snap: skirt with 8 tabs (`SNAP*`, `PRELOAD`), 6 centring ribs. One notch (`PRY_*`) at 90° with an undercut in the cap.
   - Cavity with a 45° cone up to the catch edge: prints without supports.
   - Outputs: `knob_body`, `gear_insert`, `knob_and_insert` (print layout), `gear_numbers_inlay` (optional, two colours),
     `assembled_preview` (do not print), `meta.json`.
3. `scripts/simulate.py output/vNN`: fit along the insertion axis (seat, stop, play, snap), reach of a straight 5 × 0.8 blade
   under the cap, levering out, tab strain and forces (PETG beam estimate).
4. `scripts/measure.py output/vNN`: caliper check of the exported STL files, centring, clean meshes. For v06 and later.
5. `scripts/comfort.py`: every version against the original knob **with its cap** → `reports/comfort_test.md` / `.png`, plus
   `docs/images/comfort_test.png`.
6. `scripts/render.py preview|gallery|evolution|video|all [output/vNN]` → `output/vNN/preview.png`, `docs/images/*`,
   `docs/evolution/vNN.png` + `evolution.gif/.mp4`, `docs/media/knob_vNN.mp4/.webp`. Card titles in its `VERSIONS` dict.
   The knob video follows the key frames in `SHOTS`: turntable, cap off and aside, straight look into the cavity from above,
   into the bore and keyway from below (screw hole seen right through), cap back on. The user asked for this sequence: keep it.
7. `scripts/hunyuan_clip.py` → `docs/media/hunyuan_3d_studio.mp4/.webp`: captioned clip for the README, from the recording.
   Independent of the knob version, so `release.sh` does not run it.
- Helpers: `versions.py` (loading parts of any version, lever pose, blade), `raster.py` (numpy z-buffer renderer).

## AUTOMATIC RULE: new knob version => regenerate the README assets
Whenever a new knob version is generated (any design change), ALWAYS do, without being asked:
1. bump `VERSION` in `scripts/build.py` and add the title of the version to `VERSIONS` in `scripts/render.py`;
2. run `bash scripts/release.sh` (about 5 minutes: analyze → build → simulate and measure must PASS → archive
   `build_vNN.py` → comfort → all pictures and videos);
3. look at the new pictures, then update README.md (links to `output/vNN/` and `knob_vNN`, new card on top of the Evolution
   section, dimension and verification tables) and the Status here. Delete the old `docs/media/knob_v*` files once the README
   no longer links them.

## Rules agreed with the user
- **Never overwrite a released version.** Each iteration gets a new number and keeps its script in `output/vNN/`.
- Never change the printed widths listed above.
- Comfort is judged against the ORIGINAL ergonomics: height, tilt and shape of the palm surface with the cap on. Smooth and
  rounded where the palm rests.
- Numbers well readable, centred on the head, engraved (not felt by the palm).
- The cap must be firmly snapped in and easy to remove with a screwdriver.

## Status (2026-12-14)
- v01 flat top; v02 smoother head; v03 ledge + snap tabs; v04 tilted top; v05 bigger numbers, two notches. Against the original
  palm surface they are 12.7 (v01–v03) and 4.9 mm (v04–v05) RMS off. v01 and v02 fail `simulate.py` (poor insert fit).
- **v06 (current):** real depths (61 / 2 / 28 / 24), recovered palm surface, full-size cap 37.6 × 41.9, numbers 9 mm centred, one
  notch. simulate PASS, measure PASS. Palm deviation 0.65 mm RMS, overall height 94. **Not printed yet.**
- Waiting for the user: test print of v06 (cap snap force, 2 mm neck, depth on the lever).

## Pitfalls
- README animations: use animated WebP (`save_webp`), not GIF. Same clip: 3 MB in full colour against 13–24 MB with banding.
  GitHub serves WebP files unchanged, so they animate. Videos in the repository do not play inside a README, only as links.
- `trimesh.split()` of the assembled preview works only for v01–v03 (later, cap and seat share vertices): use
  `versions.load_parts()`, which loads the single STLs and places the cap with `insert_transform`.
- Coincident faces in booleans give non-manifold edges in the STL. Export through `to_clean_tm()`, use smooth lofts instead
  of stacked prisms, make cutting tools taller than the part, and check the reloaded file (`measure.py` does).
- A blade modelled as an ideal L shape passed the v05 access check, but a real straight one hardly got a grip. Always test with
  `blade_reach()`.
- Archived `build_v01..v05.py` are snapshots and use old input names and paths: they do not run as they are.
- Open assumptions: M6 screw, keyway angle 90° (+y).
