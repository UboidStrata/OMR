#!/usr/bin/env python3
"""Evaluate saved learners against one matched static control without shell loops."""
import argparse
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from omr import calibration as c, benchmarking as b, runtime
from omr.learning import TASK_VERSION, require_disjoint_worlds
from omr.rl_support import latest
from omr.progress import BatchProgress, aggregate_progress, message
from scripts.learn_parameters import main as learn
from scripts.compare_learning import compare


def resume_evaluation(path):
    """Retain a torn initialization without losing the intended output path."""
    if not path.exists():
        return False
    if (path / "metadata.json").is_file():
        return True
    archive = runtime.destination(path.with_name(path.name + "_interrupted"))
    path.rename(archive)
    message(f"Retained incomplete initialization {archive}")
    return False


def learners(training, batches):
    paths = [Path(x) for x in training]
    for folder in batches:
        root = Path(folder)
        plan = c.read_json(root / "batch_plan.json")
        paths += [root / value for key, value in sorted(plan.items())]
    if not paths or len({p.resolve() for p in paths}) != len(paths):
        raise ValueError("Supply distinct learner folders through --training or --batch")
    result = []
    for index, path in enumerate(paths):
        metadata = c.read_json(path / "metadata.json")
        if metadata.get("task_version") != TASK_VERSION:
            raise ValueError("A learner uses a different navigation task")
        # A previously completed root policy can be stale after an interrupted
        # extension of training. Prefer the latest complete atomic bundle.
        if (path / "checkpoints").is_dir():
            bundle, _ = latest(path)
            checkpoint = bundle / "policy.zip"
        else:
            checkpoint = path / "policy.zip"
            if not checkpoint.is_file():raise ValueError("Learner has no complete policy: " + str(path))
        result.append(dict(label=f"{metadata['algorithm']}_{metadata['training_seed']}_{index}",
                           checkpoint=str(checkpoint.resolve()), metadata=metadata))
    first = result[0]["metadata"]
    for item in result[1:]:
        for key in ("cfg", "task_version", "observation_version", "features", "history", "action_bounds", "reward"):
            if item["metadata"][key] != first[key]:
                raise ValueError("Learners use different tasks: " + key)
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--training", nargs="*", default=[])
    p.add_argument("--batch", nargs="*", default=[])
    p.add_argument("--static", help="Reuse a complete static evaluation of the same task and cases")
    p.add_argument("--seed0", type=int, default=1600000)
    p.add_argument("--worlds", type=int, default=2)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--out", required=True)
    p.add_argument("--resume", action="store_true")
    a = p.parse_args(argv)
    if min(a.worlds, a.workers) < 1:
        p.error("Positive worlds and workers required")
    items = learners(a.training, a.batch)
    cases = b.canonical_cases(a.seed0, a.worlds)
    for item in items:
        require_disjoint_worlds(item["metadata"]["cases"],cases)
    target = runtime.destination(a.out, resume=a.resume)
    cfg = items[0]["metadata"]["cfg"]
    reward = items[0]["metadata"]["reward"]
    plan = dict(learners=[{k:v for k,v in x.items() if k != "metadata"} for x in items],
                cases=cases, cfg=cfg, reward=reward, static=str(Path(a.static).resolve()) if a.static else None)
    if a.resume and c.read_json(target / "plan.json") != plan:
        raise ValueError("Resume the saved evaluation inputs")
    print(f"Output {target}", file=sys.stderr, flush=True)
    total=len(cases)*(len(items)+(not bool(a.static)))
    count=runtime.workers(a.workers,len(cases))
    with c.run_lock(target),runtime.native_logs(target),BatchProgress(
            "Learning comparison",total,workers=count) as progress,aggregate_progress(progress):
        c.write_json(target / "plan.json", plan)
        c.write_json(target / "task_configuration.json", cfg)
        common = ["--cfg-file", str(target / "task_configuration.json"), "--seed0", str(a.seed0),
                  "--worlds", str(a.worlds), "--workers", str(a.workers), "--device", a.device,
                  "--energy-coefficient", str(reward["energy_coefficient"]),
                  "--reward-mode",reward.get("mode","legacy")]
        if reward["work_scale_j"] is not None:
            common += ["--work-scale-j", str(reward["work_scale_j"])]
        static = Path(a.static) if a.static else target / "static"
        if a.static:
            saved = c.read_json(static / "metadata.json")
            first = items[0]["metadata"]
            if any(saved[k] != v for k, v in (("cfg", cfg), ("cases", cases), ("reward", reward), ("task_version", TASK_VERSION),
                                             ("observation_version", first["observation_version"]), ("features", first["features"]), ("history", first["history"]), ("action_bounds", first["action_bounds"]))):
                raise ValueError("Reused static evaluation uses different cases or task settings")
            old = c.read_json(static / "evaluation.json")
            rows=old.get("results",[])
            if (old.get("software_errors") or old.get("episodes") != len(cases) or len(rows) != len(cases)
                    or {r["case"]["id"] for r in rows} != {x["id"] for x in cases}
                    or any(r["status"] != "complete" or r["strategy"] != "static_parameters" for r in rows)):
                raise ValueError("Reused static evaluation is incomplete")
        else:
            message("Evaluating static parameters")
            command = ["evaluate", "--constant", "--out", str(static), *common]
            if a.resume and resume_evaluation(static):
                command.append("--resume")
            if learn(command):
                return 2
        comparisons = []
        for index, item in enumerate(items):
            message(f"Evaluating learner {index+1}/{len(items)} {item['label']}")
            out = target / item["label"]
            command = ["evaluate", "--out", str(out), *common]
            if a.resume and resume_evaluation(out):
                command.append("--resume")
            else:
                command += ["--checkpoint", item["checkpoint"]]
            if learn(command):
                return 2
            comparison = compare(out, static)
            c.write_json(out / "comparison.json", comparison)
            comparisons.append(dict(label=item["label"], **comparison))
        c.write_json(target / "batch_evaluation.json", dict(status="complete", comparisons=comparisons,
                     static_reused=bool(a.static), additional_native_missions=len(cases)*(len(items)+(not bool(a.static)))))
    print(f"Done; {target / 'batch_evaluation.json'}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, RuntimeError, FileNotFoundError) as error:
        print(str(error), file=sys.stderr)
        raise SystemExit(2)
