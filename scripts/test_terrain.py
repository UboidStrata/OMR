"""Run the terrain and mobility tests with their own benchmark runtime."""
from pathlib import Path
import os
import subprocess
import sys

def main():
    study = Path(__file__).resolve().parents[1] / "studies/terrain"
    decision = str(study / "runtime/decision")
    env = os.environ.copy()
    env["OMR_NATIVE_ROOT"] = decision
    env["PYTHONSAFEPATH"] = "1"
    env["PYTHONPATH"] = os.pathsep.join((decision, str(study), str(study / "engine"), str(study / "engine/reference_runner")))
    status = 0
    for folder in (study, study / "engine"):
        result = subprocess.run(
            [sys.executable, "-m", "unittest", "discover", "-s", str(folder)],
            cwd=study, env=env, check=False,
        )
        status |= result.returncode != 0
    controller_tests = study / "engine/reference_runner"
    for script in sorted(controller_tests.glob("test_*.py")):
        result = subprocess.run([sys.executable, str(script)], cwd=controller_tests, env=env, check=False)
        status |= result.returncode != 0
    return int(status)

if __name__ == "__main__":
    raise SystemExit(main())
