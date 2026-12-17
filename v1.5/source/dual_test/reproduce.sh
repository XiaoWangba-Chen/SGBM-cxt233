#!/usr/bin/env bash
# Run from a patched S checkout. Create a fresh sibling directory every time.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
S=$(cd "$here/../../.." && pwd)
W=$(dirname "$S")
R=$W/rk3576-short-20261215
sdk=$W/.unav-local/sdk/lib/cmake/uav_nav
test -f "$sdk/uav_navConfig.cmake"
test "$(df --output=avail -k "$W" | tail -1)" -gt 11534336
E=$(mktemp -d "$W/dual-replay-XXXXXXXX")
echo "$E"
cp "$here"/*.py "$here"/{build,rebuild,safety,reject}.sh "$E/"
mkdir "$E/base"
git -C "$S" archive f4faf528591524dbdfde2543c6bc635fce04c773 v1.5/source calibration.hpp | tar -xC "$E/base"
ln -s "$S/vendor" "$E/base/vendor"
cp "$R/audit_build.py" "$E/base/"
cp "$E/build.sh" "$E/base/"
cd "$E/base"
sha256sum -c "$R/source.sha256"
bash build.sh "$sdk" >build.log 2>&1
python3 audit_build.py >>build.log 2>&1
cd "$E"
bash rebuild.sh >rebuild.log 2>&1
bash safety.sh >safety.log 2>&1
bash reject.sh >reject.log 2>&1
python3 run.py trial2 | tee trial2.txt
python3 summary.py
