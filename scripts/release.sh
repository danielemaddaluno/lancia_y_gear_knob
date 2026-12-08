#!/usr/bin/env bash
# Full release sequence for a new knob version. Run after bumping VERSION in scripts/build.py:
#   bash scripts/release.sh
# Builds the version, verifies it, archives the script and regenerates every README asset.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
[ -f build/profiles_raw.npz ] || $PY scripts/analyze.py
V=$(grep -oE 'VERSION=[0-9]+' scripts/build.py | head -1 | cut -d= -f2); D=$(printf "output/v%02d" "$V")
[ -e "$D" ] && { echo "ERROR: $D already exists - bump VERSION in scripts/build.py (never overwrite a version)"; exit 1; }
$PY scripts/build.py
$PY scripts/simulate.py "$D" | tee /dev/stderr | grep -q "VERDICT: PASS" || { echo "ERROR: fit simulation FAILED for $D"; exit 1; }
cp scripts/build.py "$D/build_v$(printf %02d "$V").py"
$PY scripts/comfort.py                     # reports/comfort_test.md/.png (all versions)
$PY scripts/render.py all "$D"             # preview.png, docs/images/*, docs/media/knob_vNN.mp4/.gif
echo "DONE $D. Now update README.md by hand: version table, file links (vNN), gallery/video links, results tables, key dimensions; and the Status in CLAUDE.md."
