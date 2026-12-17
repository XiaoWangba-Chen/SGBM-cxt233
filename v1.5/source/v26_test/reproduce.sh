#!/bin/bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
S=$(cd "$here/../../.." && pwd)
W=$(dirname "$S")
frozen=${1:-$W/v26-desktop}
test "$(df --output=avail -k "$W"|tail -1)" -gt 11534336
(cd "$frozen/v25"; sha256sum -c ../v25.sha256 >/dev/null)
E=${2:-$(mktemp -d "$W/v26-replay-XXXXXXXX")}
echo "$E"
cd "$E"
test ! -e trial
cp "$here"/*.py "$here"/*.sh .
if ! test -d base; then
 mkdir -p base/v1.5
 cp -a "$frozen/v25" base/v1.5/source
 cp "$S/calibration.hpp" base
 ln -s "$S/vendor" base/vendor
 cp base/v1.5/source/dual_test/{build.sh,audit_build.py} base
 (cd base; bash build.sh "$W/.unav-local/sdk/lib/cmake/uav_nav"; python3 audit_build.py) >baseline.log 2>&1
fi
(cd base/v1.5/source; sha256sum -c "$frozen/v25.sha256" >/dev/null)
bash rebuild.sh >entry-build.log 2>&1
python3 budget.py |tee final-safety.log
python3 run.py trial |tee trial.log
python3 summary.py trial |tee summary.log
test ! -s trial/failures.log
