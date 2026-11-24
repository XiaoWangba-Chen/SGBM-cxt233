#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
trap 'sudo -n python3 control_frequency.py restore > frequency-restore.log 2>&1' EXIT
export SGBM_FREQUENCY_PROTOCOL='locked-big1608-little1008'
# Cool the initial compilation load without disabling any thermal protection.
while [ "$(cat /sys/class/thermal/thermal_zone1/temp)" -gt 72000 ]; do sleep 2; done
./run_measurements.sh
