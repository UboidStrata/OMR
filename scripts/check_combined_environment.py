#!/usr/bin/env python3
"""Check combined NumPy/AVLite/native interfaces without running a mission.

Each probe runs in a child using the current venv entry point. Import crashes,
missing wheels and timeouts become failed checks; installed-but-broken modules
are never treated as optional skips. Reports do not qualify navigation.
"""
from __future__ import annotations

import argparse
from importlib import metadata
import json
import math
from pathlib import Path
import subprocess
import sys
import time
import tomllib

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from omr import runtime


def pinned_versions():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    actual, mismatches = {}, []
    for requirement in project["dependencies"]:
        name, expected = requirement.split("==")
        try:
            value = metadata.version(name)
        except metadata.PackageNotFoundError:
            value = None
        actual[name] = value
        if value != expected:
            mismatches.append(f"{name}: expected {expected}, installed {value}")
    if sys.version_info[:2] != (3, 11):
        mismatches.append(f"Python: expected 3.11, running {sys.version.split()[0]}")
    if mismatches:
        raise RuntimeError("; ".join(mismatches))
    return actual


def scientific_kernels():
    import numpy as np
    from scipy import ndimage
    from scipy.integrate import trapezoid
    from scipy.stats import beta

    smoothed = ndimage.gaussian_filter(np.eye(7), .7)
    posterior = beta.pdf(np.linspace(.01, .99, 99), 2., 3.)
    if not np.isfinite(smoothed).all() or not np.isfinite(posterior).all():
        raise RuntimeError("Nonfinite geometry or belief kernel output")
    if not math.isclose(float(trapezoid([0., 1.], [0., 1.])), .5):
        raise RuntimeError("Unexpected quadrature result")
    return dict(numpy=np.__version__, geometry_and_belief="finite", quadrature="passed")


def planner_backend():
    import numpy as np
    from skimage.graph import MCP_Geometric

    costs = np.ones((7, 7))
    costs[1:6, 3] = np.inf
    search = MCP_Geometric(costs, fully_connected=True)
    cumulative, _ = search.find_costs([(0, 0)], [(6, 6)])
    path = search.traceback((6, 6))
    if path[0] != (0, 0) or path[-1] != (6, 6) or not np.isfinite(cumulative[6, 6]):
        raise RuntimeError("Planner backend did not produce a finite connected route")
    if any(not np.isfinite(costs[cell]) for cell in path):
        raise RuntimeError("Planner traversed a blocked cell")
    return dict(path_points=len(path), cost=float(cumulative[6, 6]))


def native_buffers():
    import numpy as np
    import pybullet as bullet

    client = bullet.connect(bullet.DIRECT)
    if client < 0:
        raise RuntimeError("PyBullet DIRECT connection failed")
    try:
        shape = bullet.createCollisionShape(
            bullet.GEOM_HEIGHTFIELD, meshScale=[1., 1., 1.],
            heightfieldData=np.zeros((4, 4), dtype=np.float32).ravel().tolist(),
            numHeightfieldRows=4, numHeightfieldColumns=4, physicsClientId=client,
        )
        if shape < 0:
            raise RuntimeError("Native heightfield creation failed")
        bullet.createMultiBody(baseMass=0, baseCollisionShapeIndex=shape, physicsClientId=client)
        bullet.stepSimulation(physicsClientId=client)
        _, _, rgba, depth, _ = bullet.getCameraImage(
            4, 4, renderer=bullet.ER_TINY_RENDERER, physicsClientId=client,
        )
        if np.asarray(rgba).size != 64 or np.asarray(depth).size != 16:
            raise RuntimeError("Unexpected native camera buffer size")
        return dict(api=bullet.getAPIVersion(), heightfield="passed", camera_buffers="passed")
    finally:
        bullet.disconnect(physicsClientId=client)


def avlite_models():
    from omr.avlite import Observation, to_avlite

    sys.path.insert(0, str(ROOT / "integrations/avlite"))
    from omr_observer import OMRObserver

    app = OMRObserver()
    ego, command = to_avlite(Observation(0., 1., 2., .3, .4, 0., .5, -.6, 0.))
    if (ego.x, ego.y, ego.theta, ego.velocity) != (1., 2., .3, .4):
        raise RuntimeError("AVLite ego model contract changed")
    if (command.linear, command.angular) != (.5, -.6) or app.cli_name != "omr-observe":
        raise RuntimeError("AVLite command or application contract changed")
    return dict(avlite=metadata.version("avlite"), models="passed", app="instantiated")


PROBES = dict(pins=pinned_versions, kernels=scientific_kernels, planner=planner_backend,
              pybullet=native_buffers, avlite=avlite_models)


def run_probe(name, timeout):
    """Preserve sys.executable exactly, including a venv's symlink path."""
    started = time.perf_counter()
    command = [sys.executable, str(Path(__file__).absolute()), "--probe", name]
    try:
        result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return dict(name=name, passed=False, error=f"Probe exceeded {timeout:g} s")
    record = dict(name=name, passed=result.returncode == 0, exit_code=result.returncode,
                  wall_s=time.perf_counter() - started)
    if record["passed"]:
        # Native imports may write a startup banner before the final JSON line.
        try:
            record["details"] = json.loads(result.stdout.splitlines()[-1])
        except (IndexError, json.JSONDecodeError):
            record.update(passed=False, error="Probe returned no valid result")
    if not record["passed"]:
        record.setdefault("error", (result.stderr or result.stdout)[-12000:])
    return record


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="results/combined_environment")
    parser.add_argument("--timeout", type=float, default=45., help="Per-probe timeout in seconds")
    parser.add_argument("--probe", choices=PROBES, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout must be finite and positive")
    if args.probe:
        print(json.dumps(PROBES[args.probe](), allow_nan=False))
        return 0
    directory = runtime.destination(args.out)
    records = []
    for name in PROBES:
        record = run_probe(name, args.timeout)
        records.append(record)
        print(f"{name}: {'pass' if record['passed'] else 'FAIL'}", file=sys.stderr)
    report = dict(
        passed=all(record["passed"] for record in records), checks=records,
        python=sys.version, executable=sys.executable, native_missions=0,
        scope="Combined dependency/API smoke checks; no navigation or checkpoint qualification",
    )
    target = directory / "checks.json"
    target.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(target)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
