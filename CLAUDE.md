# Project Instructions for AI Agents

This file provides instructions and context for AI coding agents working on this project.

<!-- BEGIN BEADS INTEGRATION v:1 profile:minimal hash:cdcea925 -->
## Beads Issue Tracker

This project uses **bd (beads)** for issue tracking. Run `bd prime` to see full workflow context and commands.

### Quick Reference

```bash
bd ready              # Find available work
bd show <id>          # View issue details
bd update <id> --claim  # Claim work
bd close <id>         # Complete work
```

### Rules

- Use `bd` for ALL task tracking — do NOT use TodoWrite, TaskCreate, or markdown TODO lists
- Run `bd prime` for detailed command reference and session close protocol
- Use `bd remember` for durable project facts — not per-tool memory files, which fragment across accounts; keep per-operator preferences in your harness's own memory

**Architecture in one line:** issues live in a local Dolt DB; sync uses `refs/dolt/data` on your git remote; `.beads/issues.jsonl` is a passive export. See https://github.com/gastownhall/beads/blob/main/docs/core-concepts/sync-concepts.md for details and anti-patterns.

## Agent Context Profiles

The managed Beads block is task-tracking guidance, not permission to override repository, user, or orchestrator instructions.

- **Conservative (default)**: Use `bd` for task tracking. Do not run git commits, git pushes, or Dolt remote sync unless explicitly asked. At handoff, report changed files, validation, and suggested next commands.
- **Minimal**: Keep tool instruction files as pointers to `bd prime`; use the same conservative git policy unless active instructions say otherwise.
- **Team-maintainer**: Only when the repository explicitly opts in, agents may close beads, run quality gates, commit, and push as part of session close. A current "do not commit" or "do not push" instruction still wins.

## Session Completion

This protocol applies when ending a Beads implementation workflow. It is subordinate to explicit user, repository, and orchestrator instructions.

1. **File issues for remaining work** - Create beads for anything that needs follow-up
2. **Run quality gates** (if code changed) - Tests, linters, builds
3. **Update issue status** - Close finished work, update in-progress items
4. **Handle git/sync by active profile**:
   ```bash
   # Conservative/minimal/default: report status and proposed commands; wait for approval.
   git status

   # Team-maintainer opt-in only, unless current instructions forbid it:
   git pull --rebase
   git push
   git status
   ```
5. **Hand off** - Summarize changes, validation, issue status, and any blocked sync/commit/push step

**Critical rules:**
- Explicit user or orchestrator instructions override this Beads block.
- Do not commit or push without clear authority from the active profile or the current user request.
- If a required sync or push is blocked, stop and report the exact command and error.
<!-- END BEADS INTEGRATION -->


## Build and test

```bash
uv sync                                          # uv 0.14.0, Python 3.13
uv run ruff check && uv run ruff format --check
uv run ty check
uv run pytest                                    # offline: no API key, no network
```

## Conventions

- Configuration: one `Settings` (`src/agentic_credit_rag/settings.py`), built once in `cli.main()`. Never read or write environment variables anywhere else; ruff and `tests/unit/test_no_env_access.py` enforce it. Two-choice settings are booleans named for what `true` means, `false` by default.
- Swappable parts sit behind a `typing.Protocol` (`protocols.py`, `keys.py`). Tests pass fakes from `tests/fakes.py`.
- credit-agreement-rag is a dependency pinned to one commit and is the plain-RAG baseline. Import its library functions; don't change that repo from here. When the pin moves, re-copy the files listed in `corpus/SOURCE.md`.
- The agent's permissions are `src/agentic_credit_rag/options.py`, pinned by `tests/unit/test_options.py`. When an SDK bump changes behaviour, `tests/integration/test_bundled_cli.py` runs the real bundled CLI against a scripted API on localhost.
- Tests never call Claude, sec.gov or a model download. Tests that call Claude are marked `live` and need `ACR_TESTS_USE_LIVE_API=true`, because they cost money.
- Any fake key or password contains `FAKEFAKEFAKE`; gitleaks allows only those.
- GitHub Actions: pin actions to commit SHAs, and never use `pull_request_target`.
- Times shown to people are US Eastern, labelled EST.
