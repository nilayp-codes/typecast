# CLAUDE.md

This repo is the **Structured Output Agent** (package `soa` in `src/soa/`, CLI `soa`), a uv workspace with one
published member: `typecast-mcp` in `packages/typecast-mcp/` (import `typecast_mcp`: schemas, validation error lines,
the MCP validator and server; depends only on `pydantic` and `mcp`, never on `soa` or litellm).

Read `docs/ARCHITECTURE.md` and `docs/DESIGN.md` before changing code. Don't assume anything. If it isn't in the docs
or the code, ask.

## Hard constraints
- Pydantic v2 only. No raw dicts across module boundaries; pass models.
- `mypy --strict` must pass on `src/`.
- Functions ≤ 40 lines.
- LLM calls go only through `soa/llm.py`.
- Tests never hit a real LLM; mock `llm.call()`.
- Prompts are module-level constants in `agent.py`.
- The schema shown to the model comes from `Model.model_json_schema()`, never hand-written.

## Workflow
1. Make one change at a time.
2. Run `uv run pytest` and `uv run mypy --strict src/ packages/typecast-mcp/src/`. Both must pass.
   Never pipe test, lint or check commands through tail/head/grep; run them directly so a failing exit code stops the chain.
3. Commit as `type: summary` (e.g. `feat: add schema validator`).

- Any architecture change → update `docs/ARCHITECTURE.md` in the same commit.
- Stop and ask if a task is ambiguous or conflicts with a doc.

## Commands
```
uv run pytest               # tests
uv run mypy --strict src/ packages/typecast-mcp/src/   # type check
uv run soa ...              # run the CLI
```
