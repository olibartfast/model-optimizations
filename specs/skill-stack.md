# Project Skill Stack — 2026-12-31

Selected with [select-project-skill-stack](https://github.com/olibartfast/ai-engineering-skills/blob/master/ai-coding-workflows/select-project-skill-stack/SKILL.md). This is the project's skill-bundle recommendation and operating record; it does not mean every skill is installed, and selectors are advisory rather than execution or repository-editing tools. Install or launch a skill only when its trigger is active and authorized.

## Classification and assumptions

- **Starting state:** Brownfield — existing cases, consumers, Git history, CI, and `master` trunk.
- **Product kind:** Research/model-optimization case-study catalog with ML evaluation evidence. It is not a production AI/ML product, persistent/multi-agent platform, or model-porting effort.
- **Coordination:** One maintainer, occasional coding-agent sessions/subagents, and multi-session handoffs. Small sequential work can run in one agent; delegated work uses the repo's existing orchestrator/specialist roles.
- **Existing conventions:** Trunk branch `master`, GitHub Actions CI, model-free checks, incremental specs under `specs/`, no `develop`/Gitflow, no release/changelog process.
- **Ownership:** Maintainer approves specs, shared checks/CI, merges, pushes, external side effects, and published claims.

## Start-now bundle (ordered)

1. **`apply-spec-driven-development`** — brownfield-adoption mode. **Active now:** use `specs/inventory.md`, the minimal constitution, and dated active packets; define validation before implementation. Do not write whole-system specs for untouched code.
2. **`select-development-methodologies`** — advisory practice selector. Activate before the next code or refactor change; install only when needed: `npx skills@latest add olibartfast/ai-engineering-skills --skill select-development-methodologies`. Start behavior-preserving/legacy refactors with characterization tests; use Demonstration-Driven golden/reference checks when clearer, BDD for shared domain behavior, ADD/ATDD when acceptance is disputed, and EDD only for statistical model quality.
3. **`orchestrate-ai-coding-workflows`** — long-lived delegation contract when an approved phase is delegated or spans handoffs (roles, permissions, handoff packets, acceptance outside writer reach, measurement). Skip for small sequential single-agent work.
4. **`launch-subagents`** — operational execution skill for read-only fan-out, isolated parallel edits, and parent-owned verification. Install when delegated execution is actually needed: `npx skills@latest add olibartfast/ai-engineering-skills --skill launch-subagents`.
5. **`manage-trunk-based-development`** — operating guidance matching the existing `master` branch convention. Never switch this repo to Gitflow during an unrelated change.

`choose-agent-workflow` is optional advice only when coordination topology is unclear; the current and near-term slices are small, sequential, and clearly single-agent, so skip it now.

## Add later / explicit skips

| Trigger | Skill(s) | Current decision and reason |
| --- | --- | --- |
| Production AI/ML system needs architecture review or evolution plan | `design-ai-systems` | Skip — this is a research case-study catalog, not a production AI/ML system. Revisit if it becomes one. |
| Persistent or multi-agent platform exists | `audit-agent-platform` | Skip — ordinary coding-agent delegation/subagents do not make a platform. Revisit before scaling a real persistent platform. |
| Multiple maintainers, shared review, or decision/review bottleneck | `adapt-ai-assisted-teamwork` | Skip — single maintainer with no measured review bottleneck. |
| Topology is genuinely uncertain | `choose-agent-workflow` | Skip for current sequential slices; revisit for read-only fan-out or parallel work-package decisions. |
| Versioned releases begin | `generate-changelog` | Skip until release notes are needed. |
| Repository adopts Gitflow with merged `develop` branches | `manage-gitflow-workflow`, `cleanup-merged-git-branches` | Skip — repo uses `master` trunk. Do not run branch cleanup on trunk history. |
| Assigning free OpenCode models to roles | `select-opencode-free-models` | Skip — no free-model role routing decision is active. |
| Local model serving / VRAM / privacy constraints | `select-local-llm-models` | Skip — not a local-serving selection task. |
| PyTorch/Python vision model port to C++ | `port-model-to-cpp` | Skip — no active porting effort. |
| Completed NVIDIA Brev job instances | `cleanup-brev-job-instances` | Skip — no active Brev job cleanup. |

## First move, artifacts, and gates

- **Next slice:** choose one roadmap phase (RF-DETR dynamic-engine accuracy, AO comparison, or YOLO rerun), activate `select-development-methodologies` before code/refactor work, and create that slice's dated Standard packet with validation before implementation.
- **Current refactor:** documentation-only skill-stack alignment recorded in `specs/2026-12-31-project-skill-stack/`; no skills installed, no agents launched, no code/metrics changed.
- **Single source of truth:** this file owns skill activation/skip decisions; [specs/README.md](README.md) owns packet tiers/workflow, and each active packet records its own methodology selection.
- **Gates:** `python3 scripts/check_registry.py`, `python3 scripts/check_specs.py`, and `python3 -m unittest discover -s tests -v`; case-study checks remain authoritative for their code.
- **Owner:** maintainer approves activation, packets, and merges; parent/maintainer verifies results.

## Conflicts, overlap, and revisit triggers

- The selector routes; `apply-spec-driven-development` writes/maintains specs; `orchestrate-ai-coding-workflows` defines delegation contracts; `launch-subagents` executes bounded work. None substitutes for another, and no skill launches agents or installs itself from this record.
- Only one branch model: **trunk-based `master`**, not Gitflow; `cleanup-merged-git-branches` is not applicable without merged `develop` branches.
- Skip `audit-agent-platform` and `design-ai-systems` for this repo until product/platform triggers are true; skip `adapt-ai-assisted-teamwork` until team/review triggers are true.
- Revisit this bundle when the repo gains a production serving/architecture surface, a persistent/multi-agent runtime, multiple maintainers or review queues, versioned releases, or delegated parallel work.

_Revision: 2026-12-31 — selected for the brownfield case-study catalog; explicit skips and triggers recorded._
