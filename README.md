# CMU VLA Challenge 2026 — project documentation

This repository holds our entry for the
[CMU Vision-Language-Navigation Challenge 2026](https://www.ai-meets-autonomy.com/cmu-vln-challenge)
([official repository](https://github.com/Yuxin916/CMU-VLN-Challenge-2026)).
This file is the single starting point. It tells what the project is,
how the system works, how to run it, what we measured, and how the
project ended. Each section links to the detailed documents.

**Status (22 Dec 2026): closed.** We submitted an entry before the
15 Aug 2026 deadline. The organizers did not shortlist it for the
next phase (real-robot evaluation).

## Contents

1. [The challenge](#1-the-challenge)
2. [The approach](#2-the-approach)
3. [Repository layout](#3-repository-layout)
4. [How to run](#4-how-to-run)
5. [Development history](#5-development-history)
6. [Results](#6-results)
7. [Outcome](#7-outcome)
8. [Open items](#8-open-items)
9. [Document index](#9-document-index)

## 1. The challenge

A wheeled robot in an unknown indoor Unity scene gets one
natural-language question. The robot must explore and answer in
10 minutes. The full rules are in `docs/challenge_brief.md`.

| Question type | Example | Output | Points |
|---|---|---|---|
| Numerical | "How many blue chairs are between the table and the wall?" | an integer | 0 to 1 |
| Object reference (OR) | "Find the potted plant on the kitchen island closest to the fridge" | a bounding-box marker | 0 to 2 |
| Instruction-following (IF) | "Take the path near the window to the fridge" | a waypoint route | 0 to 6 |

IF carries most of the points (70.6 % of the training-question points,
`docs/question_analysis.md`). The inputs are a 360° camera, a 3D
lidar, a terrain map and odometry. LLMs and online APIs are allowed.
Only the `ai_module/` folder of the challenge repository may change.

## 2. The approach

The design is "deterministic geometry first, bounded language
reasoning" (`docs/architecture.md`). Three proposals and a
cross-critique produced it (`docs/proposals/`).

- **Perception.** Lidar and an open-vocabulary detector
  (GroundingDINO) build a tracked 3D instance map.
- **Geometry.** Code does all counting, distance, corridor and
  avoid-zone calculations. The LLM never does geometry.
- **Parsing.** An LLM parses the question into a typed plan. The
  parse ladder is: cloud API, then a local `qwen2.5vl:3b` model in
  the image, then a regex parser. The module answers with the
  network down.
- **Navigation.** A frontier explorer and an A* planner on a costmap
  drive the robot. Avoid zones are hard costs. Corridor gates are
  mandatory via-segments.
- **Control.** A finite-state machine runs each question. A watchdog
  makes sure that each question gets a legal answer before the time
  limit.

The as-built reference, with file and line anchors, is in
`architecture/` (chapters 01 to 10). `architecture/10-gaps-and-risks.md`
lists where the build differs from the design.

## 3. Repository layout

| Path | Contents |
|---|---|
| `src/core/` | The pure-Python module: `parsing`, `geometry`, `nav`, `fsm`, `perception`, `heads`, `llm`, `runner`, `groundtruth`, `replay`, `mocks`. See `src/README.md`. |
| `src/ros_adapter/` | The ROS 2 node that connects the topics to `core/`. |
| `src/tests/` | The test suite (135 test files). |
| `tools/` | Offline tools: replay, scoring, perception evaluation, GPU hardening. |
| `tools/cluster/` | Scripts for live runs on the NUS SoC Slurm cluster. |
| `tools/live_harness/` | The live-run harness. |
| `docker/ai_module_fork/` | The submission packaging (Dockerfile, compose files, sync script). |
| `docs/` | Plans, guides, research and decisions (see section 9). |
| `architecture/` | The as-built architecture reference. |
| `reports/` | Measurement artifacts: GT batteries, cluster sweeps, studies. |
| `LOG.md` | The session log, one entry for each session. |
| `upstream/` | A read-only clone of the challenge repository (not in git). |

## 4. How to run

**Tests.** Run these from `src/`:

```bash
pytest                    # fast tier, about 40 s
pytest -m "" -n auto      # full gate, about 2.5 min (needs the dev extra)
```

**Host development loop.** Run the adapter and perception natively
with `tools/run_host_node.sh`. Set it up with `tools/setup_host_node.sh`.
The steps are in `docs/ubuntu_setup.md` §8b.

**Machine setup.** `docs/ubuntu_setup.md` gives the install order:
OS, NVIDIA driver, Docker, the challenge stack, then our module.
`docs/phase2_playbook.md` gives the gates from a fresh install to a
scored dry-run.

**Live runs on the cluster.** `docs/soc_cluster_guide.md` and
`tools/cluster/` give the procedure.

**Submission image.** `docs/submission_docker_guide.md` gives the
procedure: choose the commit, prepare the public fork, build, smoke
test, push the image, submit. The build container on the Ubuntu
machine cannot resolve host names. Build with `--network=host`.

## 5. Development history

`LOG.md` has the full history (about 100 entries).
`docs/project_record.md` has the summary.

| Dates | Phase | Main result |
|---|---|---|
| 10 Jul | Research and architecture | Prior-art research. The three-proposal debate gave `docs/architecture.md` v1.0. |
| 10–17 Jul | Core build on Windows | The pipeline answers end to end. Red-team findings H1 to H15 implemented. |
| 18–19 Jul | Move to Ubuntu | Gates 1 to 4 passed: simulator, module swap, live detector, local LLM. |
| 19–20 Jul | Offline IF work | The IF score on the ground-truth (GT) battery rose from 0.117 to 0.611. |
| 20–22 Jul | Go-live | Live scores were far below offline scores. A laptop GPU fault (#86) blocked live runs. A power-drain reset cleared it. |
| 26 Jul | Cluster offload | Full-stack live runs on the NUS SoC cluster. |
| 26 Jul–10 Aug | Live campaign | Cluster sweeps, issue intake, fixes, verification. The vehicle-stop fault (#205 to #208) and the map-ingestion regression (#211) were fixed. |
| 11–12 Aug | Submission | Submission images built. Last fixes #213 and #215 merged. #216 and #217 refuted. |

The project used a fixed process. Each defect became a GitHub issue.
A separate verification pass checked each fix before merge. All
documentation follows ASD-STE100. `CLAUDE.md` has the rules.

## 6. Results

The submission decision used the live IF mean, because IF carries 36
of the rubric points (`docs/submission_plan.md`).

| Tree | IF mean | OR mean | Note |
|---|---|---|---|
| `0d20d6c` | 0.4928 | not measured | The vehicle stops on 13 of 20 slots. |
| `f52c908` | 0.3235 | 0.0186 | |
| `5786dd4` | 0.3696 | not measured | The vehicle drives correctly. |
| `f8002d4` | not measured | 0.0265 | Best OR mean. |

The newest tree drives correctly but scores lower than `0d20d6c`.
Some points of the old tree come from a stopped vehicle inside the
rubric region. The `LOG.md` entry of 11 Aug splits the deficit (#202):
35 % resolver (#215), 53 % perception track flicker, 12 % variance.

## 7. Outcome

We submitted an entry before the 15 Aug 2026 deadline. The organizers
did not shortlist it for the next phase. The repository does not
record which commit we submitted. Two submission images were built on
11 Aug: `vla-ai_module:submission-056a826` and
`vla-ai_module:submission-9a0f367`.

## 8. Open items

19 GitHub issues stay open. The main themes are:

- Perception track fragmentation and flicker: #219, #220, #218, #187.
- Wrong OR answers: #118, #195, #206.
- Navigation and exploration: #193, #175, #103.
- Measurement noise: #202.

The #218 fix is on the branch `fix/218-obs-floor` and is not merged.
Unmerged experiments and uncommitted work from old worktrees are
kept on `archive/*` branches. `docs/project_record.md` §6 has the
full list.

## 9. Document index

| Need | Document |
|---|---|
| Closing summary of the project | `docs/project_record.md` |
| Challenge rules and I/O contract | `docs/challenge_brief.md`, `docs/io_contract_crosscheck.md` |
| Training-question analysis | `docs/question_analysis.md` |
| Design and its rationale | `docs/architecture.md`, `docs/proposals/` |
| As-built architecture | `architecture/README.md` |
| Phased plan | `docs/master_plan.md` |
| Machine setup | `docs/ubuntu_setup.md`, `docs/phase2_playbook.md` |
| Simulator checks | `docs/sim_verification.md` |
| Calibration rules | `docs/calibration.md` |
| Local LLM tier | `docs/local_llm_plan.md` |
| Cluster use | `docs/soc_cluster_guide.md` |
| Submission | `docs/submission_plan.md`, `docs/submission_docker_guide.md`, `SUBMISSION_SNAPSHOT.md` |
| Prior art and 2025 results | `docs/prior_art.md`, `docs/prior_art/README.md`, `docs/organizer_playbook.md` |
| Task records | `docs/tasks/INDEX.md` |
| Session history | `LOG.md` |
| Rules for contributors | `CLAUDE.md` |
