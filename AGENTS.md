# Repository Agent Instructions

All agents working in `neuroroute-snh26` must strictly enforce the following rules:

## 1. Knowledge Base First (`docs/` Obsidian Vault)
- **Before any code change:** Read the relevant specs in `docs/` (`docs/PRD.md`, `docs/Architecture.md`, `docs/Rules.md`, `docs/Phases.md`, `docs/Design.md`, and `docs/Memory.md` once created in Phase 1) to align with exact contracts, dataset split isolation (`eval/calibration.jsonl` 40 vs. `eval/test.jsonl` 120), and zero-hardcoding boundaries.
- **Strictly enforce `docs/Rules.md`:** Never hardcode API keys, model IDs, pricing, timeouts, or synthetic outputs; never install `litellm==1.82.8` (CVE-2026-42208) or use raw `eval()`/`exec()`; never contaminate `eval/test.jsonl`.
- **Strictly enforce `docs/Design.md`:** All `frontend/` work must pass `unslop-anything` rules—precision hardware/systems observability aesthetic, tabular monospace metrics, native HTML controls, and zero AI-slop templates.
- **After code changes:** Update `docs/Memory.md` (with verified test/benchmark evidence), `docs/Build-Tracker.base` status frontmatter, and any affected architecture docs.

## 2. Engineering Discipline (`gravitas`, `ponytail`, & `code-review-and-quality`)
- **Inspect before editing:** Always read target files, symbols, and callers before mutating code. Never guess interfaces.
- **Root-cause minimal fixes (`ponytail`):** Fix bugs once at the root cause with the smallest complete diff—no speculative abstractions, duplicate logic, or hardcoded workarounds.
- **Prove completion with evidence (`gravitas`):** Never claim a task, fix, or phase gate is complete without running relevant tests/builds after your final edit and reporting exact commands and observed outputs.
- **Pre-merge review (`code-review-and-quality`):** Audit changes across correctness, readability, architecture, security, and performance before closing a phase.

## 3. Git Policy (Strict Read-Only / No History Mutation)
- **NEVER run `git commit`, `git push`, or `git tag`.**
- **NEVER add `Co-authored-by` trailers** (or any commit trailers/attribution).
- All Git staging (`git add`), commits, tags, and pushes are performed manually by the user. Read-only inspection commands (`git status --short`, `git diff`, `git log`) are permitted.
