# Project mandate

OMR studies uncertainty-aware slip navigation in sand and desert terrain. The
original objective remains the reference for deciding what the system adds.

## Original task verbatim

This project targets the Off-Road Autonomous Driving and intends to monitor uncertainty to do informed actions when autonomous driving. Autonomous vehicles operating in desert and off-road environments face highly uncertain and rapidly changing terrain conditions. This project investigates how uncertainty-aware perception can enable a robot to continuously reassess its decisions while they are being executed. Rather than waiting for a failure to occur, the system will detect early signs that the assumptions behind the current plan are no longer valid and proactively decide whether to continue, replan, or revert to a previously safe decision point. Using updated perception, the robot will then select and execute an alternative strategy. Students will design, implement, and evaluate this cognitive decision-making framework and compare it against conventional approaches such as periodic replanning and fixed uncertainty-threshold methods. The project explores a key question in cognitive robotics: Can a robot recognize and correct a poor decision before it becomes a failure?
•Simulator & Devices Used: ROS2 Gazebo simulator, IsaacSim, Carla Simulator

## Advisor feedback verbatim

Also mitigate the failed/hardest seeds, see what the main issues are and how to fix them (since we can't assume our simulation is perfect, it might have underlying issues that episodes can show). Explain how we could be better than oracle is some tests, and Reactive and other stacks beat our OMR in our tests? These need thorough investigation.
Don't randomly sample, build up best seeds don't keep guessing, maybe find a smarter way to pick configurations from all configurations
Add energy as a metric, and maybe as a profile too
Focus on what matters in terms of tests or "strategies" as he calls it These are the tests, ablations, baselines, benchmarks, etc. These can come from other research papers mainly, other implementations, systems, etc.
Introduce a method where reinforcement learns the parameters (a teammate is using PPO, see if you would like to try another, if PPO is the best this try 2nd best, if not, try best RL methods for this repo)
Clean the repository and remove all the excess things. Keep the best from everything. Make the repo clean enough that only the necessary stuff are there. There are no need for too many extra checks or extra unncessary files if they don't impact the overall features and purpose of the repo. Remove all the weak text and extra file generation of there is a more compact way to do things, you know LLMs tend to overthink and write cautious messages even in status messages which usually are better left as short 1-2 words. Make sure the changes do not affect the functionality of the repo.

## Current implementation instruction

The user authorized implementation of as much of the reviewed plan as can be
completed without compromising quality, followed by clear update instructions,
grouped setup and experiment commands, and an implementation summary. A fresh
project folder is acceptable. Preserve research quality and allow a later
integration pass for independent teammate work. Distinguish implemented code,
logic checks, native evidence and research claims.

## Current investigation and guide preferences

The user returned the v2 results and authorized a thorough failure, timing and
learning investigation with justified repairs. Avoid further broad campaigns
until the actual failed cases are understood. Rank decisive tests by value
and cost, explain purpose before commands, state project and environment
locations, and make output dependencies and candidate IDs explicit. Preserve
the CPU and CUDA learning configuration. Provide progress and ETA, sensible
workers, grouped numbered outputs, checkpoints and an easy ZIP command. The
user currently does not use Git. Keep an aggregation of substantive changes
since the 2 November presentation until a new presentation is explicitly
accepted. Preserve the original snapshots and distinguish old evidence from
new unmeasured behavior.

## Integration instruction on 9 November 2026

The user authorized selective integration of the incoming work's useful ideas,
with uncertain choices retained as explicit baselines or ablations. Update
the implementation record and cumulative presentation log, preserve useful
research capabilities, and provide the most relevant remaining commands in
priority order with clear purposes, costs and output dependencies. Deferred
RL, baseline, independent-validation and energy tests remain part of that
guide. Preserve the original snapshots and avoid copying implementation
mistakes or claiming unmeasured gains.


## Canonical integration requested on 16 November 2026

Combine the four named source versions using Tasneem’s repaired engine and mitigations as the navigation contract. Restore compatible capabilities rather than replacing the engine wholesale. Investigate decision tick search bursts with source inspection and offline tests; no native physics environment is available here. Deliver one repository, a critical 27-publication literature comparison, a template-based presentation retaining opening and closing slides, and a separate decisions/run guide. Native no-regression and performance qualification remain runtime acceptance tasks.


## Returned native results and current mandate

The user supplied the tested unified repository and requested a complete gains/maintenance/losses audit, a reusable empirically qualified parameter checkpoint, conservative cleanup, corrected command output, private GitHub collaboration guidance, an updated presentation and a fresh-chat handoff with advisor feedback. The returned full suite reaches 89 raw/88 safe versus the prior historical 93/92. Do not claim the integration is no worse until the discrepancy is resolved with same-host evidence.

Prioritize gap and novelty within two weeks. Strong prior art includes event/learned replanning, runtime monitors and memory-based feasible backtracking. Current development data do not establish a strategic-return benefit. Keep cleanup separate from operational changes; preserve all original task/advisor text above verbatim.

## AVLite and evaluation mandate on 17 November 2026

The user authorized careful AVLite integration, a code/documentation review,
improved ablations and benchmarks, useful external dataset/SOTA implementation
hooks, and confirmation or implementation of operational checkpoints. Preserve
navigation performance and flag integration choices that could worsen it.
Keep code compact, clear, documented and testable. Inspect existing features
before adding duplicates. Offline checks are not native performance evidence.

## Combined base environment authorized on 17 November 2026

The user authorized combining base OMR and AVLite in one environment, upgrading
NumPy and necessary dependencies, fixing affected code, inspecting/testing
compatibility, updating pyproject.toml and documenting uv lock/setup commands.
The optional learning CPU/CUDA environment may remain separate. Preserve the
original task, advisor text, native defaults and honest evidence boundaries.

## Reversible traction and execution mandate on 17 November 2026

The user authorized implementing the researched evidence, spatial-inference,
tracking, recovery, terrain and visualization improvements as selectable
contenders, with matched tests before selecting winners. Keep AVLite connected
to the actual native components and maintain operational-checkpoint evaluation.
The implementation plan is STACK_UPGRADE_PLAN.md; commands and limitations are
in STACK_EXPERIMENTS.md. Historical defaults remain the reference until native
evidence supports promotion. Do not turn offline tests into mission claims.


## Review aggregation and implementation on 18 November 2026

The user authorized aggregating the three independent reviews, inspecting their
claims against source/evidence, and implementing justified improvements. The
ordered plan, decisions and commands are REVIEW3_IMPLEMENTATION_PLAN.md,
REVIEW3_DECISIONS.md and REVIEW3_COMMANDS.md. Shared selection/command correctness
fixes are implemented; larger navigation/model changes remain selectable.
Preserve the parent source and existing native results. No qualified checkpoint
or native mission gain is claimed from editing-host tests or recorded prefixes.
