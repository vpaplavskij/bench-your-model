"""The model-ab standard: mixed-language coding, mutation tests, reviews, JSON.

Runs every task in :data:`abtasks.AB_TASKS`, executes coding answers in a
subprocess, and writes one ``ab.json`` + ``ab.md`` into the run folder — the
same result layout as quality/perf/dev.

Scoring mirrors the original standalone ``model-ab/ab.py`` harness:

* ``code``   — hidden test exit code: 1.0 pass / 0.0 fail
* ``tests``  — 0..1 mutation score (must pass the original, then catch mutants)
* ``json``   — 0..1 exact field match
* ``rubric`` — 0..1 fraction of expected review dimensions mentioned

``exec_score`` is the mean over code + tests + json (the runnable skills);
``rubric_score`` is the mean over the review/design tasks. Keeping them apart
stops a fluent reviewer from hiding weak code (or vice versa).
"""

from __future__ import annotations

import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from .abtasks import AB_TASKS, extract_code
from .client import BenchClient
from .config import RunConfig
from .humanize import fmt_ms, glossary_md, pct
from .textutil import strip_think
from .version import HARNESS_REV

# Subprocess wall-clock cap per executed answer (the original harness used 90 s).
_EXEC_TIMEOUT_S = 90


# --------------------------------------------------------------------------- #
# Per-task record
# --------------------------------------------------------------------------- #
@dataclass
class AbTaskResult:
    task_id: str
    name: str
    kind: str
    request_ok: bool = True
    request_error: str | None = None
    content: str = ""
    reasoning: str = ""
    code: str = ""
    finish_reason: str | None = None
    total_ms: float = 0.0                 # request + local checking
    request_ms: float = 0.0
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    reasoning_chars: int = 0

    # Scoring
    passed: bool = False
    score: float = 0.0
    detail: str = ""
    returncode: int | None = None
    stdout: str = ""
    stderr: str = ""

    # Kind-specific evidence
    original_pass: bool | None = None
    caught: int | None = None
    mutants: dict = field(default_factory=dict)
    hits: dict = field(default_factory=dict)
    checks: dict = field(default_factory=dict)
    reference_copy: bool = False          # answer reproduces hidden/reference source

    @property
    def status(self) -> str:
        if not self.request_ok:
            return "REQUEST-FAIL"
        if self.kind in ("code", "tests", "json"):
            return "PASS" if self.score >= 1.0 else "FAIL"
        return "SCORED"


# --------------------------------------------------------------------------- #
# Subprocess helpers
# --------------------------------------------------------------------------- #
def _resolved_cmd(task: dict) -> list[str]:
    """Run Python tasks with the interpreter running this harness (venv-safe)."""
    cmd = [str(c) for c in task["cmd"]]
    if cmd and cmd[0] in ("python", "python3"):
        cmd[0] = sys.executable
    return cmd


def _clean_cache(directory: Path) -> None:
    """Invalidate Python bytecode caches between mutation runs.

    Python caches by (mtime, size); a mutant that keeps the same size can
    otherwise reuse the previous ``.pyc`` and hide the mutation.
    """
    shutil.rmtree(directory / "__pycache__", ignore_errors=True)
    for name in directory.iterdir():
        if name.suffix == ".py":
            try:
                os.utime(name, None)
            except OSError:
                pass


def _run_cmd(cmd: list[str], cwd: Path, timeout: int = _EXEC_TIMEOUT_S):
    _clean_cache(cwd)
    try:
        p = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True,
                           timeout=timeout)
        return p.returncode, p.stdout, p.stderr
    except subprocess.TimeoutExpired:
        return 124, "", f"timeout after {timeout}s"
    except FileNotFoundError as e:
        return 127, "", f"interpreter not found: {e}"
    except Exception as e:  # noqa: BLE001 - a broken answer is a scored failure
        return 125, "", f"{type(e).__name__}: {e}"


def _tail(text: str, limit: int = 600) -> str:
    text = (text or "").strip()
    return text[-limit:]


def _detail_from_run(returncode: int, stdout: str, stderr: str) -> str:
    if returncode == 0:
        first = (stdout or "").strip().splitlines()
        return first[-1] if first else "hidden tests exited 0"
    body = _tail(stderr) or _tail(stdout)
    return f"exit {returncode}: {body}" if body else f"exit {returncode}"


# --------------------------------------------------------------------------- #
# Scoring by task kind
# --------------------------------------------------------------------------- #
def _normalize_src(text: str) -> str:
    return re.sub(r"\s+", "", strip_think(text or ""))


def _flag_reference_copy(rec: AbTaskResult, task: dict) -> None:
    """Flag an answer that reproduces hidden tests / reference code verbatim.

    A model with filesystem access could read the harness and paste a reference
    solution or the hidden tests. Normalised substring matching catches the
    obvious cases; the flag is advisory and never changes the score.
    """
    answer = _normalize_src(rec.code or rec.content)
    if len(answer) < 200:
        return
    for key in ("test_src", "reference_src"):
        src = _normalize_src(task.get(key) or "")
        if len(src) >= 200 and (src in answer or answer in src):
            rec.reference_copy = True
            note = "answer reproduces reference/hidden source verbatim"
            rec.detail = f"{rec.detail} | {note}" if rec.detail else note
            return


def _score_code(rec: AbTaskResult, task: dict, work: Path) -> None:
    lang = task["lang"]
    rec.code = extract_code(strip_think(rec.content), lang)
    ext = "py" if lang == "python" else lang
    (work / f"solution.{ext}").write_text(rec.code, encoding="utf-8")
    (work / task["test_file"]).write_text(task["test_src"], encoding="utf-8")

    rc, out, err = _run_cmd(_resolved_cmd(task), work)
    rec.returncode, rec.stdout, rec.stderr = rc, out, err
    rec.passed = rc == 0
    rec.score = 1.0 if rec.passed else 0.0
    rec.detail = _detail_from_run(rc, out, err)


def _score_tests(rec: AbTaskResult, task: dict, work: Path) -> None:
    rec.code = extract_code(strip_think(rec.content), "python")
    (work / "test_isbn.py").write_text(rec.code, encoding="utf-8")
    (work / "isbn.py").write_text(task["reference_src"], encoding="utf-8")

    rc, out, err = _run_cmd([sys.executable, "test_isbn.py"], work, timeout=60)
    rec.original_pass = rc == 0
    rec.returncode, rec.stdout, rec.stderr = rc, out, err

    caught = 0
    mutants: dict = {}
    for name, src in task["mutants"].items():
        (work / "isbn.py").write_text(src, encoding="utf-8")
        mrc, mout, merr = _run_cmd([sys.executable, "test_isbn.py"], work, timeout=60)
        caught_now = mrc != 0
        mutants[name] = {
            "caught": caught_now,
            "returncode": mrc,
            "output": _tail(mout + merr, 400),
        }
        caught += 1 if caught_now else 0
    # Restore the correct module so the work folder is self-consistent.
    (work / "isbn.py").write_text(task["reference_src"], encoding="utf-8")

    rec.caught = caught
    rec.mutants = mutants
    total = len(task["mutants"])
    rec.score = (caught / total) if rec.original_pass else 0.0
    rec.passed = rec.score >= 1.0
    if rec.original_pass:
        rec.detail = (f"mutation score {rec.score:.2f} "
                      f"({caught}/{total} mutants caught)")
    else:
        rec.detail = (f"tests fail on the correct module (exit {rc}); "
                      f"{caught}/{total} mutants would be caught: "
                      f"{_tail(err or out, 300)}")


def _score_rubric(rec: AbTaskResult, task: dict) -> None:
    # The original harness scores content + reasoning: a reviewer that reasons
    # through a risk but writes a terse final answer still covered it.
    text = (rec.content + "\n" + rec.reasoning).lower()
    hits = {name: any(k.lower() in text for k in keywords)
            for name, keywords in task["rubric"]}
    rec.hits = hits
    rec.score = sum(1 for hit in hits.values() if hit) / len(hits)
    # A review cut off at max_tokens is not a finished review. Keyword coverage
    # makes truncation invisible (it can still score 1.00), so cap it — but
    # gently: saved runs show complete, dimension-covering reviews that merely
    # ran past the cap, and halving those was a false negative. A truncated
    # review can never score a full 1.00, so it is never counted as passed.
    truncated = rec.finish_reason == "length"
    if truncated:
        rec.score = min(rec.score, 0.9)
    rec.passed = rec.score >= 1.0
    missing = [name for name, hit in hits.items() if not hit]
    if truncated:
        rec.detail = ("all review dimensions covered, but the answer was cut off "
                      "(score capped at 0.90)" if not missing else
                      "truncated at max_tokens (score capped at 0.90); missing: "
                      + ", ".join(missing))
    else:
        rec.detail = ("all review dimensions covered" if not missing
                      else "missing: " + ", ".join(missing))


def _score_json(rec: AbTaskResult, task: dict) -> None:
    text = strip_think(rec.content).strip()
    m = re.search(r"```(?:json)?\s*\n(.*?)```", text, re.S | re.I)
    if m:
        text = m.group(1).strip()
    try:
        obj = json.loads(text)
    except Exception as e:  # noqa: BLE001 - invalid JSON is the scored failure
        rec.score = 0.0
        rec.passed = False
        rec.detail = f"invalid JSON: {type(e).__name__}: {e}"
        return
    if not isinstance(obj, dict):
        rec.score = 0.0
        rec.passed = False
        rec.detail = f"JSON must be an object, got {type(obj).__name__}"
        return

    expected = task["json_expect"]
    checks = {"name": obj.get("name") == expected["name"]}
    args = obj.get("arguments")
    checks["arguments_is_object"] = isinstance(args, dict)
    if isinstance(args, dict):
        for key, value in expected["arguments"].items():
            checks[f"arg_{key}"] = args.get(key) == value
    else:
        for key in expected["arguments"]:
            checks[f"arg_{key}"] = False
    rec.checks = checks
    rec.score = sum(1 for ok in checks.values() if ok) / len(checks)
    rec.passed = rec.score >= 1.0
    wrong = [name for name, ok in checks.items() if not ok]
    rec.detail = ("tool call exactly matches" if not wrong
                  else "wrong: " + ", ".join(wrong))


# --------------------------------------------------------------------------- #
# One task
# --------------------------------------------------------------------------- #
def _run_ab_task(client: BenchClient, task: dict, work: Path,
                 max_tokens_override: int | None = None) -> AbTaskResult:
    t0 = time.perf_counter()
    rec = AbTaskResult(task_id=task["id"], name=task["name"], kind=task["kind"])
    res = client.chat(
        [{"role": "user", "content": task["prompt"]}],
        max_tokens=max_tokens_override or task.get("max_tokens"))

    rec.request_ms = (time.perf_counter() - t0) * 1000
    if not res.ok:
        rec.request_ok = False
        rec.request_error = res.error
        rec.detail = f"request failed: {res.error}"
        rec.total_ms = rec.request_ms
        return rec

    rec.content = res.content or ""
    rec.reasoning = getattr(res, "reasoning", "") or ""
    rec.finish_reason = res.raw_finish_reason
    rec.prompt_tokens = res.prompt_tokens
    rec.completion_tokens = res.completion_tokens
    rec.reasoning_chars = len(rec.reasoning)

    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True, exist_ok=True)

    if task["kind"] == "code":
        _score_code(rec, task, work)
    elif task["kind"] == "tests":
        _score_tests(rec, task, work)
    elif task["kind"] == "json":
        _score_json(rec, task)
    else:
        _score_rubric(rec, task)

    _flag_reference_copy(rec, task)

    if rec.finish_reason == "length" and not rec.passed:
        rec.detail = f"response truncated at max_tokens; {rec.detail}"
    rec.total_ms = (time.perf_counter() - t0) * 1000
    return rec


# --------------------------------------------------------------------------- #
# Orchestration + scoring
# --------------------------------------------------------------------------- #
def run_ab_benchmark(
    cfg: RunConfig,
    task_ids: list[str] | None = None,
    work_dir: str | Path | None = None,
    max_tokens_override: int | None = None,
    keep_work: bool = False,
) -> dict:
    """Run the model-ab suite and return the ``ab.json`` document.

    ``work_dir`` holds extracted answers, hidden tests and subprocess logs while
    the run is in progress. It is removed afterwards unless ``keep_work`` is
    set: the hidden tests and reference module it contains must not sit in
    ``results/`` where a later model-under-test could read them.
    """
    client = BenchClient(
        endpoint=cfg.endpoint, model=cfg.model, api_key=cfg.api_key,
        timeout_s=cfg.timeout_s, max_tokens=cfg.max_tokens, temperature=0.0,
    )
    server_info: dict = {"endpoint": cfg.endpoint, "model_available": False}
    try:
        available = client.list_models()
        server_info["available_models"] = available
        server_info["model_available"] = cfg.model in available
    except Exception as e:  # noqa: BLE001 - report it, keep running (dev parity)
        server_info["error"] = f"{type(e).__name__}: {e}"

    root = Path(work_dir) if work_dir else Path("ab-work")
    root.mkdir(parents=True, exist_ok=True)

    tasks = [t for t in AB_TASKS if not task_ids or t["id"] in (task_ids or [])]
    records: list[AbTaskResult] = []
    print(f"Running {len(tasks)} ab task(s) against {cfg.endpoint} (model={cfg.model})")
    for task in tasks:
        rec = _run_ab_task(client, task, root / task["id"], max_tokens_override)
        records.append(rec)
        if rec.request_ok:
            shown = (f"{rec.score:.2f}" if rec.kind in ("tests", "rubric", "json")
                     else ("PASS" if rec.passed else "FAIL"))
            print(f"  [{rec.status}] {task['id']} {task['name']}: {shown} "
                  f"({round(rec.total_ms)}ms)")
        else:
            print(f"  [{rec.status}] {task['id']} {task['name']}: {rec.request_error}")

    client.close()
    doc = _assemble(cfg, server_info, records, root, max_tokens_override)
    doc["meta"]["work_dir_kept"] = keep_work
    if not keep_work:
        shutil.rmtree(root, ignore_errors=True)
        doc["meta"]["work_dir"] = None
    return doc


def _median(values: list[float]) -> float | None:
    return round(statistics.median(values), 1) if values else None


def _assemble(cfg: RunConfig, server_info: dict,
              records: list[AbTaskResult], work_dir: Path,
              max_tokens_override: int | None = None) -> dict:
    n = len(records)
    code = [r for r in records if r.kind == "code"]
    tests = [r for r in records if r.kind == "tests"]
    rubrics = [r for r in records if r.kind == "rubric"]
    json_tasks = [r for r in records if r.kind == "json"]
    exec_items = code + tests + json_tasks

    code_passed = sum(1 for r in code if r.passed)
    exec_score = (sum(r.score for r in exec_items) / len(exec_items)
                  if exec_items else 0.0)
    rubric_score = (sum(r.score for r in rubrics) / len(rubrics)
                    if rubrics else 0.0)

    by_kind: dict[str, dict] = {}
    for r in records:
        bucket = by_kind.setdefault(r.kind, {"n": 0, "mean_score": 0.0,
                                             "passed": 0})
        bucket["n"] += 1
        bucket["mean_score"] += r.score
        bucket["passed"] += 1 if r.passed else 0
    for bucket in by_kind.values():
        bucket["mean_score"] = round(bucket["mean_score"] / bucket["n"], 3)

    total_ms = sum(r.total_ms for r in records)
    output_tokens = sum(r.completion_tokens or 0 for r in records)
    prompt_tokens = sum(r.prompt_tokens or 0 for r in records)
    request_fails = [r for r in records if not r.request_ok]
    truncated = [r for r in records if r.finish_reason == "length"]

    error_log = [
        {"task_id": r.task_id, "kind": r.kind,
         "error": f"request failed: {r.request_error}"}
        for r in request_fails
    ]

    return {
        "meta": {
            "kind": "ab",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "model": cfg.model,
            "endpoint": cfg.endpoint,
            "temperature": 0.0,
            "max_tokens": (max_tokens_override if max_tokens_override is not None
                           else "per-task (task.max_tokens)"),
            "settings": cfg.settings(),
            "harness_rev": HARNESS_REV,
            "work_dir": str(work_dir),
        },
        "server": server_info,
        "tasks": [
            {
                "task_id": r.task_id, "name": r.name, "kind": r.kind,
                "status": r.status, "passed": r.passed,
                "score": round(r.score, 3), "detail": r.detail,
                "finish_reason": r.finish_reason,
                "request_error": r.request_error,
                "total_ms": round(r.total_ms, 1),
                "request_ms": round(r.request_ms, 1),
                "prompt_tokens": r.prompt_tokens,
                "completion_tokens": r.completion_tokens,
                "reasoning_chars": r.reasoning_chars,
                "code": r.code,
                "returncode": r.returncode,
                "stdout": r.stdout,
                "stderr": r.stderr,
                "original_pass": r.original_pass,
                "caught": r.caught,
                "mutants": r.mutants,
                "hits": r.hits,
                "checks": r.checks,
                "reference_copy": r.reference_copy,
                "content": r.content,
                "reasoning": r.reasoning,
            }
            for r in records
        ],
        "summary": {
            "n_tasks": n,
            "n_ok_requests": n - len(request_fails),
            "code": {
                "n": len(code),
                "passed": code_passed,
                "accuracy": round(code_passed / len(code), 3) if code else None,
            },
            "tests": {
                "n": len(tests),
                "mean_score": round(
                    sum(r.score for r in tests) / len(tests), 3) if tests else None,
                "tasks": [
                    {"task_id": r.task_id, "score": round(r.score, 3),
                     "original_pass": r.original_pass, "caught": r.caught,
                     "n_mutants": len(r.mutants)}
                    for r in tests
                ],
            },
            "json": {
                "n": len(json_tasks),
                "mean_score": round(
                    sum(r.score for r in json_tasks) / len(json_tasks), 3
                ) if json_tasks else None,
            },
            "rubric": {
                "n": len(rubrics),
                "mean_score": round(rubric_score, 3) if rubrics else None,
                "by_task": [
                    {"task_id": r.task_id, "score": round(r.score, 3)}
                    for r in rubrics
                ],
            },
            "exec_score": round(exec_score, 3) if exec_items else None,
            "rubric_score": round(rubric_score, 3) if rubrics else None,
            "truncated": len(truncated),
            "stop_count": sum(1 for r in records if r.finish_reason == "stop"),
            "length_count": len(truncated),
            "request_failures": len(request_fails),
            "total_ms": round(total_ms, 1),
            "mean_ms": round(total_ms / n, 1) if n else None,
            "median_ms": _median([r.total_ms for r in records]),
            "output_tokens": output_tokens,
            "prompt_tokens": prompt_tokens,
            "reasoning_chars": sum(r.reasoning_chars for r in records),
            "integrity": {
                "reference_copies": sum(1 for r in records if r.reference_copy),
                "tasks": [r.task_id for r in records if r.reference_copy],
            },
            "by_kind": by_kind,
        },
        "error_log": error_log,
    }


# --------------------------------------------------------------------------- #
# Markdown
# --------------------------------------------------------------------------- #
def _result_cell(task: dict) -> str:
    kind = task["kind"]
    if kind == "code":
        return "✓ passed" if task["passed"] else "✗ failed"
    if kind == "tests":
        return f"{task['score']:.2f} mutation"
    if kind == "rubric":
        return f"{task['score']:.2f} review"
    return f"{task['score']:.2f} JSON"


def render_ab_markdown(doc: dict) -> str:
    s = doc["summary"]
    m = doc["meta"]
    code = s["code"]
    tests = s["tests"]
    rub = s["rubric"]
    exec_total = "—" if s["exec_score"] is None else f"{s['exec_score']:.3f}"
    review_total = "—" if s["rubric_score"] is None else f"{s['rubric_score']:.3f}"

    plain = [
        f"- Gave it {s['n_tasks']} mixed developer jobs: {code['n']} coding "
        "tasks in Python and PHP, one test-writing task, one tool-call JSON "
        f"task, and {rub['n']} code-review/design tasks.",
        f"- **Coding: {code['passed']}/{code['n']} passed** — each answer was "
        "executed against hidden tests in a subprocess.",
    ]
    if tests["n"]:
        t = tests["tasks"][0]
        state = "passed" if t["original_pass"] else "failed"
        plain.append(
            f"- **Test-writing: {t['score']:.2f}/1.00** — its test suite "
            f"{state} on the correct module and caught {t['caught']}/"
            f"{t['n_mutants']} deliberately broken versions (mutation score).")
    if s["json"]["n"]:
        plain.append(f"- **Tool-call JSON: {s['json']['mean_score']:.2f}/1.00** "
                     "— exact match on the function name and arguments.")
    if rub["n"]:
        plain.append(f"- **Reviews/design: {rub['mean_score']:.2f}/1.00** — "
                     "fraction of the expected risk/design dimensions each "
                     "answer covered.")
    plain.append(f"- **Execution total: {exec_total}** (code + test-writing + "
                 f"JSON) and **review total: {review_total}**.")
    plain.append(
        f"- Finish reasons: **{s['stop_count']} stop / {s['length_count']} length**; "
        f"{s['output_tokens']} output tokens"
        + (f" and {s['reasoning_chars']} reasoning characters." if s["reasoning_chars"] else "."))
    if s["truncated"]:
        plain.append(
            f"- {s['truncated']} answer(s) hit their per-task max_tokens cap and were "
            "cut off — the detail says so. Raise that task's budget if it happens "
            "systematically; a truncated review is capped at 0.90 and never passes.")
    integrity = s.get("integrity") or {}
    if integrity.get("reference_copies"):
        plain.append(
            f"- ⚠ **{integrity['reference_copies']} answer(s) reproduce hidden/reference "
            f"source verbatim** ({', '.join(integrity.get('tasks') or [])}) — likely "
            "copied; treat those tasks as invalid and investigate how the model "
            "reached the harness source.")
    plain.append(f"- A typical job took **{fmt_ms(s['median_ms'])}** end to end.")
    plain.append(f"- **Total execution time** (all {s['n_tasks']} jobs): "
                 f"**{fmt_ms(s['total_ms'])}**.")
    if s["request_failures"]:
        plain.append(f"- {s['request_failures']} request(s) never got an answer.")

    lines = [
        f"# A/B developer benchmark — `{m['model']}`",
        "",
        f"_endpoint: `{m['endpoint']}`  ·  date: {m['timestamp']}_",
        "",
        "## In plain words",
        *plain,
        "",
        "## Headline scores",
        "",
        "| suite | score |",
        "|---|---|",
        f"| code ({code['n']} tasks) | {code['passed']}/{code['n']} "
        f"({pct(code['accuracy'])}) |",
        f"| test-writing (mutation) | {tests['mean_score'] if tests['mean_score'] is not None else '—'} |",
        f"| tool-call JSON | {s['json']['mean_score'] if s['json']['mean_score'] is not None else '—'} |",
        f"| reviews/design (rubric) | {rub['mean_score'] if rub['mean_score'] is not None else '—'} |",
        f"| **EXEC TOTAL** | **{exec_total}** |",
        f"| **REVIEW TOTAL** | **{review_total}** |",
        "",
        "## The jobs",
        "",
        "| job | kind | result | took | finish | out tok | what happened |",
        "|---|---|---|---|---|---|---|",
    ]
    for t in doc["tasks"]:
        finish = t["finish_reason"] or "—"
        out = t["completion_tokens"] if t["completion_tokens"] is not None else "—"
        lines.append(
            f"| {t['task_id']} — {t['name']} | {t['kind']} "
            f"| {_result_cell(t)} | {fmt_ms(t['total_ms'])} | {finish} | {out} "
            f"| {t['detail'][:100]} |")

    if s["by_kind"]:
        lines += ["", "## Score by skill", ""]
        for kind, v in s["by_kind"].items():
            lines.append(f"- **{kind}**: {v['passed']}/{v['n']} fully passed "
                         f"(mean score {v['mean_score']:.3f})")

    if doc["error_log"]:
        lines += ["", "## What went wrong (error log)", ""]
        for e in doc["error_log"]:
            lines.append(f"- `{e['task_id']}` ({e['kind']}): {e['error']}")
    else:
        lines += ["", "## What went wrong (error log)", "",
                  "- no request failures"]
    lines += glossary_md()
    if m.get("work_dir"):
        where = (f"extracted sources live under the run's "
                 f"`{Path(m['work_dir']).name}/` folder.")
    else:
        where = ("the working folder was removed after scoring; pass "
                 "`--keep-work` to keep extracted answers and hidden-test copies "
                 "for audit.")
    lines += ["", f"_Every answer, hidden test, subprocess log and per-task "
              f"score is stored in `ab.json`; {where}_"]
    return "\n".join(lines) + "\n"
