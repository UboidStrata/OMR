"""Locations and provenance for the isolated terrain-study runtime."""
from copy import deepcopy
import hashlib
from pathlib import Path
import sys

ENGINE = Path(__file__).resolve().parent
TERRAIN_STUDY = ENGINE.parent
REPO = TERRAIN_STUDY.parents[1]
DECISION = TERRAIN_STUDY / "runtime/decision"
PHYSICS = TERRAIN_STUDY / "runtime/physics"

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def design(template, old_root=DECISION, new_root=PHYSICS):
    from fresh_pp_hybrid import stable

    result = deepcopy(template)
    old, new = Path(old_root).resolve(), Path(new_root).resolve()
    result.update(old_root=str(old), new_root=str(new), python=sys.executable)
    roots = {"old": old, "new": new, "controller": ENGINE / "reference_runner"}
    result["source_hashes"] = {
        key: digest(roots[key.split(":", 1)[0]] / relative)
        for key, relative in result["source_files"].items()
    }
    result["simulator_sha256"] = result["source_hashes"]["new:omr/sim.py"]
    result["id"] = stable({k: v for k, v in result.items() if k != "id"})[:20]
    return result

def load_wheel_physics(sim, old_root, new_root):
    """Keep one shared robot-model asset tree while preserving wheel physics."""
    source = Path(new_root) / "omr/sim.py"
    if not (Path(old_root) / "assets/husky/husky_payload.urdf").is_file():
        sim.__file__ = str(REPO / "omr/sim.py")
    exec(compile(source.read_bytes(), str(source), "exec"), sim.__dict__)
    return source

def recorded(name):
    path = REPO / "evidence/08-replay-fixtures/policy-diagnostics" / name
    if not path.is_file():
        raise FileNotFoundError(f"This replay uses {name} from the evidence edition")
    return path

def predictor_inputs_match(actual, expected):
    """Check model-transfer inputs separately from launchers and report code."""
    required = ("new:omr/sim.py", "new:omr/terrain.py", "new:omr/energy.py")
    return all(k in expected and actual.get(k) == expected[k] for k in required) and all(
        actual.get(k) == value for k, value in expected.items() if k.startswith("old:")
    )
