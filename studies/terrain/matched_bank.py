"""Run OMR-B, Graded Continue and independent Nav2 on the same sand cases."""
import argparse
import fcntl
from pathlib import Path
import subprocess
import sys

import terrain_bank
import terrain_study
from benchmark import doctor, prepare, run_bank
from focused_study import preflight
from nav2_profiles import profile

ROOT = Path(__file__).resolve().parent
NAV2 = "nav2_ind_speed_matched"

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    maps = parser.add_mutually_exclusive_group()
    maps.add_argument("--maps", nargs="+")
    maps.add_argument("--levels", nargs="+", type=int, choices=(3, 4))
    parser.add_argument("--seed", type=int, default=2026121124)
    parser.add_argument("--domain", type=int, default=97)
    parser.add_argument("--plan", action="store_true", help="Print selected map IDs without ROS or physics")
    args = parser.parse_args()
    if args.seed < 0 or not 0 <= args.domain <= 232:
        parser.error("seed must be nonnegative and ROS domain must be 0–232")
    selected = set(args.maps or ([] if args.levels else ["L4_06"]))
    cases = [case for case in terrain_bank.missions(args.seed, "crossing")
             if case["level"] in (args.levels or [3, 4])
             and (not selected or case["map_id"] in selected)]
    if not cases or (selected and selected != {case["map_id"] for case in cases}):
        parser.error("select valid Level 3 or Level 4 map IDs")
    print(f"{len(cases)} maps × 3 methods = {3 * len(cases)} episodes", flush=True)
    if args.plan:
        print("\n".join(case["map_id"] for case in cases))
        return 0
    out = args.out.expanduser().resolve()
    r, environment = doctor(out)
    out.mkdir(parents=True, exist_ok=True)
    from benchmark import OMR
    methods = ["omr_b", "graded_continue", NAV2]
    native = {"omr_b": OMR, "graded_continue": terrain_study.read(ROOT / "graded_continue_profile.json")}
    nav = {NAV2: profile("independent", 95., hard_contact=True, speed=2.)}
    with (out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        d, manifest = prepare(out, r, environment, cases, methods, native_profiles=native, nav_profiles=nav)
        preflight(out, d, manifest, 120)
        subprocess.run([sys.executable, str(ROOT / "engine/nav2/costmap_check.py"),
                        "--params", str(out / f"profiles/{NAV2}.yaml"),
                        "--out", str(out / "preflight-nav2"), "--domain", str(args.domain)],
                       check=True, timeout=240)
        run_bank(out, d, manifest, range(len(cases)), args.domain)

if __name__ == "__main__":
    raise SystemExit(main())
