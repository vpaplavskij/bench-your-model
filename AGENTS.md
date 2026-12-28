# AGENTS.md — bench-your-model

Benchmark harness for local LLM servers exposing an OpenAI-compatible API.
Single Python package `src/bench/` (uv, Python ≥3.10, deps: httpx). Linux only —
the `dev` exec timeout uses SIGALRM, which macOS/Windows don't have.

## Commands

```bash
uv sync
uv run bench all --model <name> --endpoint http://localhost:8080/v1 \
    --quant <Q> --reasoning-level <lvl> --reasoning-budget <n> --preserve-thinking
```

- `bench all` runs **quality → perf → dev → ab** back-to-back into ONE run folder, then writes `compare.md` and a consolidated `report.md`. It is the only command you normally need; `--skip-ab` gives the faster three-standard run.
- `bench report <run-folder>` rebuilds `report.md` from a run's saved JSON (no server needed).
- Subcommands: `quality` (default when no subcommand given), `perf`, `dev`, `ab`, `all`, `report`, `mock`, `compare`.
- The LLM-judge/open tasks (o1–o3) and the `bench judge` subcommand were removed in harness rev 3: self-judged prose was not discriminative. Quality is deterministic only (s2–s8 + a1–a6).
- Smoke test without a model: `uv run bench mock --port 8090 --model mock-model` (stdlib-only mock OpenAI server). Point a `bench all` run at it to verify plumbing (SSE parsing, scoring, result folders).
- The mock's answers are keyed on prompt substrings in `mockserver._detect`; unmatched prompts get a `tok tok…` filler that scores/fails. A full `bench mock` smoke run passes 13/13 structured (agent tasks s4/a1–a6 are driven conversationally), 13/13 dev, and 19/19 ab (13/13 code, mutation 3/3, four 1.00 rubrics, JSON 1.00).
- Test suite: `uv run pytest` (full, ~60 s incl. the slow dev-timeout test) or
  `uv run pytest -m "not slow"` for the quick set (what CI runs on push/PR; a
  nightly job runs `-m slow`). Tests live in `tests/` and drive the mock server
  on a free port. Still verify end-to-end with `bench all` against `bench mock`.
  No linter.

## Results layout (gitignored, never overwritten)

```
results/<MODEL>-<QUANT>/<run-ts>/    # <run-ts> = UTC timestamp; re-runs append
  quality.{json,md}  perf.{json,md}  dev.{json,md}  ab.{json,md}
  compare.md  report.md  run-status.json   # cross-run table, consolidated report, status
  ab-work/<task-id>/                  # only with --keep-work: answers, hidden tests, logs
```

- **Integrity:** the subject must see only the endpoint and prompts. `results/` holds model answers, and `ab-work/` (kept only with `--keep-work`) holds hidden tests and reference code — never expose either to a model under test. `bench all`/`bench ab` remove `ab-work/` by default. AB answers that reproduce hidden/reference source verbatim are flagged (`summary.integrity.reference_copies`) in `ab.json`, `ab.md` and `report.md`.

- Model id `/` is sanitized to `_`; the quant is part of the folder key — **one quant, one folder, never mix quants in one folder** (that's the historical failure mode that made old runs uninterpretable).
- No `--quant` → folder is `results/<MODEL>/` (no suffix) + stderr warning.
- Server settings used are stored in every `*.json` under `meta.settings`.

## REPORT_SPEC.md is the contract

- Every run must record how the **server** serves the model: `--quant`, `--reasoning-level`, `--reasoning-budget` (`-1` unlimited, `0` no thinking), `--preserve-thinking`/`--no-preserve-thinking`, `--context-length`.
- These values come from the inference server's (Unsloth Studio / llama.cpp) startup — **not** from any agent harness. Unknown → omit the flag (records `not recorded`); never guess.
- Each standard's `.md` must carry its own **Total execution time** line (quality/dev: sum of per-task `total_ms`; perf: estimated from point aggregates).

## Map: standard → code

| Standard | Code |
|---|---|
| quality (13 tasks: s2–s8 structured, a1–a6 agent) | `runner.py` (orchestrator, agent multi-turn loop), `tasks.py` (task defs), `scoring.py` (deterministic checkers), `client.py` (SSE client, token accounting) |
| perf (TTFT, prefill/decode tok/s, ITL, stalls, bottleneck diagnosis) | `perf.py` |
| dev (13 jobs, ids d1,d3–d5,d7–d12,d14–d16: code/debug/refactor/multi/thinking) | `dev.py` (runs model code, composite score), `devtasks.py` (task defs + checkers) |
| ab (19 model-ab jobs: 13 Python/PHP code, 1 mutation-test, 1 JSON, 4 rubric) | `ab.py` (subprocess execution, mutation/rubric/JSON scoring), `abtasks.py` (task defs + hidden tests) |
| shared | `cli.py` (argparse dispatch), `config.py` (`RunConfig`), `report.py` (result-folder paths + atomic writers), `runreport.py` (consolidated `report.md` from saved JSON), `humanize.py` (md formatters), `mockserver.py` |

## Adding / fixing tasks

- A task is a **plain dict** — quality tasks in `src/bench/tasks.py`, dev tasks in `src/bench/devtasks.py`, model-ab tasks in `src/bench/abtasks.py`.
- Quality task kinds: `tools` (native function calling, scored exactly; falls back to parsing `{"tool_calls": [...]}` from text if the server lacks native support), `agent` (multi-turn: harness drives the tool loop against `task["env_factory"]()` env, scored on final answer AND terminal env state), and structured JSON (JSON schema + exact match).
- Dev tasks need a `prompt` + `checker_src` string defining `check(code_src, run) -> {"pass": bool, "detail": str}`.
- **Keep task ids and names stable** so historical cross-run comparisons stay valid — fix tasks in place, don't renumber.
- Rev 5 dropped the zero-signal tasks `s1` (one-step arithmetic), `d2` (one-line fix), `d6` (literal duplicate of `s6`) and `d13` (trivial seating), and added `s7`/`s8`/`a6` + `d14`/`d15`/`d16`. Keep the remaining ids stable.
- Prompt wording is load-bearing for the mock: `_detect` matches substrings like `"shelves"`, `"notebooks"`, `"refund order"`, `"book a flight"`, `"train ride costs"`, `"lockers"`, dev function names, and the ab task markers. Editing a prompt (or its checker) silently breaks `bench mock` for that task.

## Docs hierarchy (read before acting)

- `RUN.md` — strict runbook for the *model* that runs a benchmark.
- `BENCHMARK_INSTRUCTIONS.md` — rules for the *model under test* (it is a subject, not an operator: no file edits, no commands, no re-runs).
- `REPORT_SPEC.md` — the reporting contract above, with legacy-run backfill procedure.

## Gotchas

- `--endpoint` must include `/v1` — `client.py` POSTs `/chat/completions` directly to it.
- Dead flags: none — `--concurrency` and `--out-dir` were removed (tasks run sequentially; folder is `--root`-based). `BENCH_ENDPOINT` / `BENCH_API_KEY` env vars are read by all subcommand parsers.
- `--temperature` applies to `quality` only — `dev`/`perf`/`ab` clients hardcode `0.0` (the `dev` parser no longer accepts the flag).
- The `ab` standard uses each task's own `max_tokens`; budgets are sized for reasoning + answer (16K `py_tests`, 12K long reviews, 4–6K code). `--max-tokens` on `bench ab` is an explicit all-task override. `php` must be on `PATH`; Python tasks run with `sys.executable`. Answers run as subprocesses (90 s cap), unlike dev's in-process sandbox. `ab-work/` is removed after the run unless `--keep-work`.
- perf/quality token counting only looks at `delta.content` (content chunks ≈ content tokens), so server-side thinking tokens are excluded from content-only `ttft_ms` / `decode_tps` / ITL / writing speed. Thinking deltas (`reasoning_content`, `vLLM/OpenRouter `reasoning`, `thinking`) are counted separately: `ttft_first_token_ms`, `reasoning_chunks`, and the thinking-inclusive `decode_tps_all` / `*_all` ITL metrics measure the whole generation phase. `completion_tokens` in the json still carries the server `usage` value, thinking included. Agent tasks sum content chunks across turns (older runs recorded the tool-call *count* there — not comparable).
- perf `diagnose` uses first-token time (thinking included) for the prefill/decode share and the `*_all` metrics when reasoning was streamed. If every run at a prompt size spends the cap on reasoning, `run_perf_sweep` retries that point at 4× the cap (up to 4096); the per-point cap is in `meta.output_tokens_by_point`.
- Scoring input goes through `textutil.strip_think()` (inline `<think>…</think>` chain-of-thought is removed before JSON/code parsing); records keep the raw content for auditability.
- dev `summary.truncated` counts answers cut off at `max_tokens` (`finish_reason == "length"`); their `checker_detail` is prefixed with the truncation note — scoring is unchanged.
- Result files are written atomically (`.tmp` + rename), and `bench all` writes `run-status.json` (`running`/`completed`/`aborted`) so an interrupted run is explicit, not a 0-byte phantom.
- AB `_flag_reference_copy` flags answers that reproduce `test_src`/`reference_src` verbatim; report it as invalid data, not a score.
- Exit codes are 0 even when tasks fail or hit runtime errors — only request/connection errors abort; failed tasks print a stderr WARNING. Read the `*.json`, not the exit code.
- `bench all` takes ~15–25 min against a real model (ab is the longest); `--skip-ab` gives the old ~5–10 min three-standard run. Run in background, don't poll.
- The dev harness executes model code in a guarded `exec` namespace (imports of fs/net/subprocess/threading/async modules — os, sys, socket, subprocess, shutil, tempfile, pathlib, urllib, asyncio, pickle, … — and `open()` are blocked; json/re/math/collections/itertools stay available). The blocklist does **not** stop attribute-level escapes (`().__class__.__mro__[1].__subclasses__()` etc.). Fine for trusted local models, **do not point it at untrusted remote endpoints**; a subprocess sandbox with rlimits is the upgrade path (brief C4).
- Don't kill processes on the machine while benchmarking (llama-server / Unsloth Studio / mock servers may be running).
- Prompt sizes in perf are approximate (~1 token/word filler); actual counts come from server `usage`.
- `compare.md` only treats a run as comparable when its suite sizes, harness rev, and all five server settings are recorded; unknown settings render as `?` and a `†`. Thinking-only perf rows fall back to `ttft_first_token_ms`/`decode_tps_all` and are marked `‡`.

## Agent skills

### Issue tracker

Issues live in GitHub Issues on `vpaplavskij/bench-your-model` (via `gh` CLI). See `docs/agents/issue-tracker.md`.

### Triage labels

Default five-role vocabulary: `needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-human`, `wontfix`. See `docs/agents/triage-labels.md`.

### Domain docs

Single-context: `GLOSSARY.md` + `docs/adr/` at the repo root. See `docs/agents/domain.md`.
