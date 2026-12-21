# Project record: CMU VLA Challenge 2026

Written 22 Dec 2026. This file is the closing record of the project.
It tells what the project did, what it measured, how it ended, and
which items stay open. The detailed history is in `LOG.md` (101
entries). The design is in `docs/architecture.md`. Do not repeat
their content here; this file points to them.

## 1. Summary

The project built an AI module for the CMU Vision-Language-Navigation
Challenge 2026 (`docs/challenge_brief.md`). A wheeled robot in an
unknown indoor Unity scene gets one question. The module must answer
in 10 minutes. There are three question types:

| Type | Output | Points |
|---|---|---|
| Numerical | an integer | 0 to 1 |
| Object reference (OR) | a bounding-box marker | 0 to 2 |
| Instruction-following (IF) | a waypoint route | 0 to 6 |

The design is "deterministic geometry first, bounded language
reasoning". Lidar and an open-vocabulary detector (GroundingDINO)
build a tracked 3D instance map. Code does all counting, distance and
corridor geometry. An LLM parses the question into a typed plan. It
is consulted again only at fixed checkpoints. A watchdog makes sure
that every question gets a legal answer before the time limit. The
LLM ladder is: cloud API, then a local `qwen2.5vl:3b` in the image,
then a regex parser.

The submission deadline was 15 Aug 2026 AoE. The project submitted an entry.
The organizers did not shortlist it for the next phase (section 5).

## 2. Numbers

These counts are from the repository on 22 Dec 2026.

| Item | Count |
|---|---|
| Commits on `main` | 707 (138 merges) |
| Merged pull requests | 11 (most work merged locally from worktree branches) |
| Closed issues | 190 |
| Open issues | 19 (with #218, reopened 22 Dec) |
| Python files under `src/` | 253 (135 test files) |
| Log entries in `LOG.md` | 101 |
| Task folders in `docs/tasks/` | 20 (T13 is used twice) |

## 3. Timeline

| Dates | Phase | Main result |
|---|---|---|
| 10 Jul | Bootstrap, prior-art research, architecture debate | Three proposals and a cross-critique merged into `docs/architecture.md` v1.0. |
| 10–11 Jul | Core sprint on Windows | Pipeline answers end to end. First ground-truth (GT) accuracy numbers. Code pushed to GitHub. |
| 14–17 Jul | Red-team backlog (H1–H15) and PR review | Red-team findings implemented. Calibration ledger added. |
| 18–19 Jul | Ubuntu move, Gates 1–4 | Stock simulator runs. Our module replaces the dummy module. Detector runs live. Local LLM tier added. |
| 19–20 Jul | Offline IF work on the GT battery | IF score on the GT battery rose from 0.117 to 0.611. The 20 Jul analysis found 0.611 to be the ceiling of the current architecture. |
| 20–22 Jul | Go-live baseline; GPU wedge (#86) | The live score was far below the offline score. A laptop GPU wedge blocked live runs. The cause was the embedded controller's 15 W power grant. A power-drain reset cleared it. |
| 26 Jul | Cluster offload (T19) | Full-stack live runs on the NUS SoC Slurm cluster. Detector and LLM split from the laptop. |
| 26 Jul–5 Aug | Live campaign | Chained cluster sweeps, harvest, scoring, issue intake, fix, verify, merge. 21 issues closed in the 3 Aug sprint alone. |
| 8 Aug | Vehicle wedge (#205, #207, #208) | The vehicle froze on most runs. This defect cost the most points of any defect found. It is fixed. |
| 10 Aug | Map-ingestion regression (#211); parse resilience (#213) | Exploration regression traced and fixed. LLM parse retry made reachable. |
| 11 Aug | Submission preparation | Submission plan and Docker export guide written. Build DNS failure solved with `--network=host`. Images built. |
| 11–12 Aug | Last fixes | #215 reverted the #186 superlative pick. The #216 proof refuted the suspected track-flicker cause. Both #217 fixes failed on real GT and were dropped. |

## 4. Measured results

The decision metric was the IF mean, because IF carries 36 of the
rubric points (`docs/submission_plan.md`). These are the live
cluster measurements of the candidate trees:

| Tree | IF mean | OR mean | Note |
|---|---|---|---|
| `0d20d6c` (before batch 6) | 0.4928 | not measured | The vehicle freezes on 13 of 20 slots. Some points come from a stopped vehicle inside the rubric region. |
| `f52c908` | 0.3235 | 0.0186 | |
| `5786dd4` (wedge fix + throttle) | 0.3696 | not measured | The vehicle drives correctly. |
| `f8002d4` (+#213) | not measured | 0.0265 | Best OR mean. |

The newest tree drives correctly but scores lower than the old tree.
Issue #202 tracks the deficit. The 11 Aug entry in `LOG.md` splits it: 35 % to the resolver (#215), 53 %
to perception track flicker (#216, #217), 12 % to variance. #215 is
merged. The flicker fixes failed on real GT and were dropped. #220 stays
open for a new design. The planned IF sweep on the fixed tree was not recorded as
done.

## 5. How the project ended

On 11 Aug two submission images were built on the Ubuntu machine:

- `vla-ai_module:submission-056a826`
- `vla-ai_module:submission-9a0f367` (the last `main` commit)

**The project submitted an entry before the 15 Aug deadline.** The
organizers did not shortlist it for the next phase (real-robot
evaluation). The user confirmed this on 22 Dec 2026. The repository
does not record which commit was submitted. No fork of
`Yuxin916/CMU-VLN-Challenge-2026` exists now under the GitHub account.

## 6. Open items found on 22 Dec 2026

1. **#218 fix not on `main`.** Commit `83b6d18` ("drop the answer
   n_obs floor to 1") is only on the local branch
   `fix/218-obs-floor`. It was never merged or pushed. Issue #218 was
   closed on GitHub; it is reopened on 22 Dec 2026 to track this. A replay found that the fix recovers 113 of
   128 real objects that the old floor rejected. It was never gated
   or measured live.
2. **Raw cluster harvests not in git.** About 190 MB of raw logs,
   captures and debug files under `reports/cluster_verify/` (jobs
   699819 to 712075) stay untracked. This follows the convention:
   scores are committed, raw files are not. The files are only on
   the local disk.
3. **Worktrees and branches (cleaned up on 22 Dec 2026).** All 41
   extra worktrees are removed. Merged branches are deleted. Work
   that was not on `main` is kept on `origin` as 16 `archive/*`
   branches. Do not merge them:
   - Unmerged commits: `archive/126-terminal-standoff`,
     `archive/128-assoc-gate`, `archive/195-196-198-if-selection`,
     `archive/99-tiebreak-gate`, `archive/box-geometry`,
     `archive/fusion-lateral-clustering`,
     `archive/point-overlap-merge`, `archive/pre-reboot-draft-a37b4db`,
     `archive/pre-reboot-draft-a5997e8`.
   - Uncommitted worktree changes: `archive/wip-128-gate-report`,
     `archive/wip-133-fusion`, `archive/wip-146-leg-ceiling-test`,
     `archive/wip-153-toolbox`, `archive/wip-155-verify-report`,
     `archive/wip-162-rubric-goal`, `archive/wip-mainstate-replay`.
   - The #218 fix stays on `fix/218-obs-floor` on `origin`.
   The cleanup did not keep local Python environments, detector
   caches, usage-ledger lines, or copies of cluster harvests that
   `main` already has.
4. **18 other open issues.** The largest themes:
   - Perception track fragmentation and flicker: #219, #220, #187,
     #179, #212, #210, #194.
   - OR answers wrong, not only unscoreable: #118, #195, #206, #190.
   - Navigation and exploration: #193, #175, #103, #174.
   - Measurement noise: #202 (IF group means move 0.20 between runs).
   - Plumbing: #214, #209.

## 7. Where to find things

| Need | File |
|---|---|
| Full session history | `LOG.md` |
| Design and its rationale | `docs/architecture.md`, `docs/proposals/` |
| Challenge rules | `docs/challenge_brief.md` |
| Submission decision | `docs/submission_plan.md` |
| Image build and export | `docs/submission_docker_guide.md`, `SUBMISSION_SNAPSHOT.md` |
| Cluster access and use | `docs/soc_cluster_guide.md`, `tools/cluster/` |
| Prior art and 2025 results | `docs/prior_art/`, `docs/prior_art.md` |
| Task records | `docs/tasks/INDEX.md` |
| Measurement reports | `reports/` |
