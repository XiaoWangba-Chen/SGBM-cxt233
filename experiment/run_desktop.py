#!/usr/bin/env python3
"""Reuse N6 correctness and metrics; RK3576 thermal thresholds do not apply."""
import sys
import run_n6

def desktop_thermal(samples):
    temps = [s["temp_x86_pkg_temp"] for s in samples if "temp_x86_pkg_temp" in s]
    return dict(thermal_disturbed=None, thermal_reasons=["RK3576 thresholds inapplicable"],
                max_gpu_mc=None, first_throttle_offset_s=None,
                max_cpu_package_mc=max(temps) if temps else None,
                sample_count=len(samples))

if __name__ == "__main__":
    if "--thermal-gate" in sys.argv:
        raise RuntimeError("RK3576 thermal gate cannot be applied on x86")
    if "selftest" not in sys.argv and "--phase=selftest" not in sys.argv:
        run_n6.evaluate_thermal_samples = desktop_thermal
    run_n6.main()
