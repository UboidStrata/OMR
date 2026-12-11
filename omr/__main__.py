"""One entry point for the existing experiment tools, with their native options.

Run ``python -m omr --help`` from the repository root. Legacy script paths remain
valid; dispatching does not alter configuration, random seeds or tool status.
Tools are imported under their real names so spawned workers are picklable.
"""
from __future__ import annotations

from importlib import import_module
from pathlib import Path
import subprocess
import sys


COMMANDS = {
    "profile": ("omr.profile_study", "qualified spatial terrain profiles and finite contact-memory study"),
    "verify": ("omr.verification", "offline release contracts and measured mission-budget estimates"),
    "stage2a": ("stage2a", "offline forensics and stratified development gates"),
    "report": ("report_results", "offline HTML analysis across supported result formats"),
    "run": ("run_headless", "one ordinary native episode"),
    "mission": ("run_mission", "saved mission selection or listing"),
    "escape": ("omr.combined_escape", "validated terrain, continuous scouting and paired recovery acceptance"),
    "benchmark": ("benchmark", "saved-suite evaluation and preservation comparison"),
    "audit-runtime": ("audit_preservation", "same-host current versus earlier engine diagnosis"),
    "compare": ("compare_stack", "paired policy/profile design, run and report"),
    "checkpoint": ("checkpoint", "audit or prospective static OMR qualification"),
    "package": ("package_project", "source and selected result packaging"),
    "observe": ("avlite_observe", "AVLite API check, replay or live observation"),
    "video": ("run_video", "native camera rerun and encoding"),
    "ablate": ("ablate", "matched mechanism experiments"),
    "configure": ("configure", "finite static parameter search and shortlist"),
    "learn": ("learn_parameters", "SAC, TD3 and PPO training or evaluation"),
    "evaluate-learning": ("evaluate_learning_batch", "matched actors and static control"),
    "study": ("research", "failure bank and information controls"),
    "dataset": ("dataset", "external dataset preparation and inspection"),
    "plot": ("plot_results", "figures from supported saved campaign formats"),
}


STUDY_SCRIPTS = {
    "terrain-bank": ("run_omr.py", "run Graded Continue or a comparator on the 60-map bank"),
    "roam": ("roaming_study.py", "persistent terrain observations and paired held-out routes, Levels 1–4"),
    "roam-level5": ("level5_roaming.py", "direct-evidence mapping and held-out navigation, Level 5"),
    "nav2-bank": ("matched_bank.py", "matched OMR-B, Graded Continue and ROS 2 Nav2 RPP"),
    "traction-study": ("engine/mobility_study.py", "controlled traction trials and progress prediction"),
    "transition-study": ("engine/transition_study.py", "short-horizon mobility predictor evaluation"),
    "predictive-navigation": ("engine/predictive_navigation_study.py", "experimental observer, speed cap and active probe"),
}
COMMANDS.update({name: (None, help_text) for name, (_, help_text) in STUDY_SCRIPTS.items()})

COMMAND_GROUPS = (
    ("Run a mission", ("run", "mission", "escape", "video", "observe")),
    ("Terrain and mobility studies", tuple(STUDY_SCRIPTS)),
    ("Evaluate", ("compare", "benchmark", "profile", "report", "plot", "ablate")),
    ("Develop and reproduce", ("configure", "checkpoint", "learn", "evaluate-learning",
                               "dataset", "study", "verify", "audit-runtime", "stage2a", "package")),
)

def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] in ("-h", "--help"):
        print("Usage: python -m omr COMMAND [OPTIONS]\n")
        for title, names in COMMAND_GROUPS:
            print(title)
            for name in names:
                print(f"  {name:19s} {COMMANDS[name][1]}")
            print()
        print("Use COMMAND --help for available options.")
        return 0
    command = args.pop(0)
    if command not in COMMANDS:
        print(f"Unknown command {command!r}; use python -m omr --help", file=sys.stderr)
        return 2
    if command in STUDY_SCRIPTS:
        script = Path(__file__).resolve().parents[1] / "studies/terrain" / STUDY_SCRIPTS[command][0]
        return subprocess.run([sys.executable, str(script), *args], check=False).returncode
    implementation = COMMANDS[command][0]
    module = implementation if "." in implementation else "scripts." + implementation
    previous = sys.argv
    try:
        sys.argv = [module, *args]
        # Running the tool as __main__ makes its worker functions unresolvable
        # through omr.__main__ when a spawn executor serializes them.
        return import_module(module).main()
    except (ValueError, RuntimeError, OSError, KeyError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 2
    finally:
        sys.argv = previous


if __name__ == "__main__":
    raise SystemExit(main())
