# How to judge a recorded run (for the judge model — do exactly this)

You are the judge: your server scores ANOTHER model's recorded answers (the
open tasks o1–o3). Do not search, explore, or read source code. Execute one
command, then read the report.

## 0. Values you need (ask if missing — do not guess)

| Value | What it is |
|---|---|
| **RUN_FOLDER** | The recorded run folder to judge, e.g. `results/<MODEL>-<QUANT>/<run-ts>` (must contain `quality.json`). |
| **ENDPOINT** | Base URL of **your own** server, e.g. `http://127.0.0.1:PORT/v1`. |
| **MODEL** | Your model name/alias. Optional — the harness takes the first model your server serves. |
| **API KEY** | Export as `BENCH_API_KEY` before running; omit if your server needs no key. |

## 1. Run the judge (the only command you need)

From the project root:

```bash
uv run bench judge <RUN_FOLDER> --endpoint <ENDPOINT> --model <MODEL> > /tmp/judge-run.log 2>&1
```

- Takes seconds — just three scored answers. No need to background it.
- `judge.{json,md}` are written into `<RUN_FOLDER>`; the original `quality.{json,md}` are never modified.
- If the harness prints `WARNING: judge model/endpoint = model under test`, you were pointed at the same server that produced the answers — report that caveat.

## 2. Check the exit code

| Exit code | Action |
|---|---|
| **0** | Success — go to step 3. |
| **Non-zero** | Read the last ~30 lines of `/tmp/judge-run.log` and report them verbatim. Stop; do not "fix" anything unless asked. |

## 3. Read the results (only this file)

`<RUN_FOLDER>/judge.md` — your per-dimension scores per task, the overall mean, and which tasks failed to judge.

## 4. Report back

State: your model + endpoint, the judged run folder (and which model+quant produced the answers), then **Overall judged score**, each dimension's mean, and per-task scores. Finish with the `judge.md` path.

## What NOT to do

- No codebase searching, no reading `src/`, no judging by eyeballing `quality.md` yourself — the recorded answers are scored by the command, not by you ad hoc.
- No re-running the benchmark; do not touch `quality.{json,md}` or other run folders.
- Don't kill other processes on this machine.
