# Requirements — Project Skill-Stack Alignment

Spec: `specs/2026-12-31-project-skill-stack/requirements.md` · Branch: `master` · Roadmap: Phase 2

**Tier: Standard** — multi-file shared workflow/documentation change with a future-executor handoff; no runtime, architecture, or irreversible data change. No high-assurance staging is required.

## Goal

Refactor the repository's workflow documentation to record the smallest coherent skill stack selected by `select-project-skill-stack` for this brownfield repo, make that record the single source of truth for skill activation/skips, and remove duplicated or conflicting guidance.

## In Scope

- [R-1] **Skill-stack record:** add `specs/skill-stack.md` with classification/assumptions, ordered start-now bundle, explicit add-later/skip decisions and triggers, first move, artifacts/gates, and conflict/revisit rules. Record that selectors are advisory and skills are not installed or launched by this change.
- [R-2] **Documentation refactor:** update `specs/README.md`, `AGENTS.md`, `CONTRIBUTING.md`, and root `README.md` to link to the skill-stack record as the single source for activation/skips and remove duplicated/conflicting skill/methodology prose. Preserve existing brownfield packet workflow, evidence rules, specialist roles, compatibility symlinks, and check commands.
- [R-3] **Living roadmap and validation:** add this active Standard packet, update `specs/roadmap.md` statuses/numbering, run the defined checks, and record exact evidence and deviations in `validation.md`. Keep the change documentation-only: no quantization code, metrics, CI logic, dataset, or generated artifact changes.

## Out of Scope

- Installing or running skills (`select-development-methodologies`, `launch-subagents`, etc.), launching subagents/agents, or changing model-role routing.
- Adding advisory-only files such as teamwork redesign, production AI/ML architecture reviews, or persistent agent-platform audits; those remain conditional recommendations in `specs/skill-stack.md`.
- Introducing Gitflow/`develop`, `generate-changelog`, release automation, or branch cleanup; this repo uses trunk `master`.
- Editing quantization pipelines, tests of production code, recorded evidence metrics, or CI behavior.

## Decisions

- [D-1] **Apply selector output as an operating record, not execution:** record the bundle and triggers in `specs/skill-stack.md`; do not install or launch anything in this change. Rationale: `select-project-skill-stack` routes the bundle and is advisory.
- [D-2] **Keep the current slice single-agent and parent-verified:** `orchestrate-ai-coding-workflows` and `launch-subagents` remain available for future delegated/multi-session work, but are not triggered for this small documentation refactor. Rationale: selector skips subagent/coordination ceremony when work is small, sequential, and one-agent.
- [D-3] **Single source of truth:** `specs/skill-stack.md` owns skill activation/skip decisions; entry docs point to it instead of repeating methodology lists. Rationale: prevent overlapping/conflicting instructions and ceremony.
- [D-4] **Match existing Git convention:** trunk `master`; explicitly skip both `manage-gitflow-workflow` and `cleanup-merged-git-branches` because there is no `develop`; no changelog/release work yet.
- [D-5] **Methodology for this active slice:** Standard SDD packet plus existing deterministic spec/link checks; no TDD/code change required (no production code), no EDD (no statistical model output), no BDD/ADD (acceptance is clear for a solo maintainer), no Demonstration-Driven reference needed for documentation routing.

## Constraints

- Documentation-only change; preserve existing specs/packets, checks, case-study paths, symlinks, roles, and recorded metrics.
- All local Markdown links resolve; validation remains traceable to `R-1`..`R-3`.
- Do not discard unrelated or dirty work; commit locally on `master`, do not push.

## Dependencies and context

- **Evidence:** selector guidance at `https://github.com/olibartfast/ai-engineering-skills/blob/master/ai-coding-workflows/select-project-skill-stack/SKILL.md` and its stack-composition reference.
- **Evidence:** current repository is brownfield with `master` trunk, CI checks, incremental specs, and no production AI/ML or persistent agent platform (`specs/inventory.md`, `specs/tech-stack.md`, `.github/workflows/code-quality.yml`, `git branch -a`).
- **Evidence:** current entry docs repeat methodology/skill guidance in `AGENTS.md`, `CONTRIBUTING.md`, and `specs/README.md`.
- **Inference:** consolidating activation/skip rules into one record reduces overlap and makes future skill decisions reviewable.
- **Assumption [A-1]:** single maintainer remains responsible for activation/approval; no separate platform/team triggers exist yet.

## Open Questions

- `[Q-1]` When the next roadmap slice starts, should `select-development-methodologies` be installed/activated before coding or is the active packet note sufficient? Owner: maintainer; use the selector trigger and install only if needed.
- `[Q-2]` Revisit the skipped bundle entries only when their triggers in `specs/skill-stack.md` become true.

## Definition of Done (requirements level)

- [x] Every `[R-n]` is implemented or explicitly deferred with a tracked location.
- [x] No In Scope behavior is silently dropped and no Out of Scope work is included.
