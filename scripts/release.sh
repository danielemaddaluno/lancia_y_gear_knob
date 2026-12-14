#!/usr/bin/env bash
# Full release sequence for a new knob version. Run after bumping VERSION in scripts/build.py and adding the title of
# the new version to VERSIONS in scripts/render.py:
#   bash scripts/release.sh
# Builds the version, verifies it, archives the script and regenerates every README asset.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=".venv/bin/python -W ignore"
$PY scripts/analyze.py
V=$(grep -oE 'VERSION=[0-9]+' scripts/build.py | head -1 | cut -d= -f2); D=$(printf "output/v%02d" "$V")
[ -e "$D" ] && { echo "ERROR: $D already exists - bump VERSION in scripts/build.py (never overwrite a version)"; exit 1; }
grep -q "\"$(basename "$D")\":" scripts/render.py || { echo "ERROR: add the title of $(basename "$D") to VERSIONS in scripts/render.py"; exit 1; }
$PY scripts/build.py
$PY scripts/simulate.py "$D" | tee /dev/stderr | grep -q "VERDICT: PASS" || { echo "ERROR: fit simulation FAILED for $D"; exit 1; }
$PY scripts/measure.py  "$D" | tee /dev/stderr | grep -q "VERDICT: PASS" || { echo "ERROR: caliper check FAILED for $D"; exit 1; }
cp scripts/build.py "$D/build_v$(printf %02d "$V").py"
$PY scripts/comfort.py                     # reports/comfort_test.md/.png (all versions)
$PY scripts/render.py all "$D"             # preview.png, docs/images/*, docs/evolution/*, docs/media/knob_vNN.mp4/.webp
echo "DONE $D. Now update README.md by hand: file links (vNN), evolution section (new card on top, old one into <details>),"
echo "video links, results tables, key dimensions; and the Status in CLAUDE.md. Delete the old docs/media/knob_v* files."
