"""Single-run report, assembled from the result documents the harness saved.

``bench all`` writes ``report.md`` next to the four standard files, and
``bench report <run-folder>`` can rebuild it for any historical run without a
server. It is a *view*: every number is read from ``quality.json``,
``perf.json``, ``dev.json``, ``ab.json`` and ``run-status.json``, so the
report can never disagree with the recorded data.
"""

from __future__ import annotations

import json
from pathlib import Path

from .abtasks import AB_TASKS
from .compare import build_compare
from .devtasks import DEV_TASKS
from .humanize import fmt_ms, fmt_tps, pct
from .tasks import ALL_TASKS, STRUCTURED_TASKS
from .version import HARNESS_REV

_SETTING_LABELS = (
    ("quant", "quant"),
    ("reasoning_level", "reasoning level"),
    ("reasoning_budget", "reasoning budget"),
    ("preserve_thinking", "preserve thinking"),
    ("context_length", "context length"),
)


def _load(run_dir: Path, std: str) -> dict | None:
    p = run_dir / f"{std}.json"
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text())
    except (json.JSONDecodeError, ValueError):
        return None


def _status(run_dir: Path) -> dict:
    p = run_dir / "run-status.json"
    if not p.exists():
        return {"status": None, "completed": []}
    try:
        return json.loads(p.read_text())
    except (json.JSONDecodeError, ValueError):
        return {"status": "invalid", "completed": []}


def _tokens(tasks: list[dict], key: str = "completion_tokens") -> int:
    return sum(int(t.get(key) or 0) for t in tasks)


def _per(part: float, whole: float) -> str:
    return f"{part / whole:.0f}" if whole else "—"


def _benchmark_flags(docs: dict[str, dict | None], status: dict,
                     settings: dict) -> tuple[list[str], list[str]]:
    """Return (data-quality caveats, recommended follow-ups)."""
    caveats: list[str] = []
    followups: list[str] = []
    q, p, d, a = docs.get("quality"), docs.get("perf"), docs.get("dev"), docs.get("ab")

    if status.get("status") == "aborted":
        caveats.append("run was **aborted** — only "
                       + (", ".join(status.get("completed") or []) or "no standards")
                       + " finished; not eligible for comparison")
        followups.append("re-run the aborted standards before comparing this folder")
    elif status.get("status") is None:
        caveats.append("no `run-status.json` (legacy run); completion inferred from files")

    unknown = [label for key, label in _SETTING_LABELS
               if settings.get(key) is None]
    if unknown:
        caveats.append("server settings not recorded: **" + ", ".join(unknown) + "**")
        followups.append("record the missing server settings (`--quant`, "
                         "`--reasoning-level`, `--reasoning-budget`, "
                         "`--preserve-thinking`, `--context-length`)")

    if q and q.get("summary", {}).get("n_ok_requests", 0) < q.get("summary", {}).get("n_tasks", 0):
        caveats.append("some quality requests failed (see `quality.json`)")
        followups.append("investigate the failed quality requests before trusting the score")
    if d and d.get("summary", {}).get("truncated"):
        n = d["summary"]["truncated"]
        caveats.append(f"**{n}** dev answer(s) hit their `max_tokens` cap")
        followups.append("raise the dev `--max-tokens` budget or the affected task's budget")
    if a and a.get("summary", {}).get("length_count"):
        n = a["summary"]["length_count"]
        caveats.append(f"**{n}** ab answer(s) hit their per-task `max_tokens` cap")
        followups.append("raise the budget of the truncated ab task(s); "
                         "truncated reviews are capped at 0.90 and never pass")
    if d and d.get("summary", {}).get("runtime_errors"):
        caveats.append(f"**{d['summary']['runtime_errors']}** dev answer(s) crashed at runtime")
    if d and d.get("summary", {}).get("checker_errors"):
        caveats.append(f"**{d['summary']['checker_errors']}** dev checker error(s)")
    if a and a.get("summary", {}).get("request_failures"):
        caveats.append(f"**{a['summary']['request_failures']}** ab request failure(s)")
    integrity = (a or {}).get("summary", {}).get("integrity") or {}
    if integrity.get("reference_copies"):
        caveats.append(f"⚠ **{integrity['reference_copies']}** ab answer(s) reproduce "
                       f"hidden/reference source verbatim "
                       f"({', '.join(integrity.get('tasks') or [])}) — likely copied")
        followups.append("isolate the model under test from the repo and results/; "
                         "re-run the flagged tasks")

    if p:
        reasoning_only = [pt for pt in p.get("points", [])
                          if (pt.get("content_chunks_total") or 0) == 0
                          and (pt.get("reasoning_chunks_total") or 0) > 0]
        if reasoning_only:
            caps = sorted({pt.get("output_tokens") or p.get("meta", {}).get("output_tokens")
                           for pt in reasoning_only})
            caveats.append(f"**{len(reasoning_only)}** perf point(s) produced only "
                           f"thinking (caps: {', '.join(str(c) for c in caps)} tokens) — "
                           "answer-speed is measured thinking-inclusively")
            followups.append("run one perf pass with `--reasoning-budget 0` "
                             "(or a larger `--output-tokens`) for a policy-free decode number")

    qs = (q or {}).get("summary", {}).get("structured") or {}
    if qs.get("n") and qs.get("accuracy") == 1.0:
        caveats.append(f"quality hit the ceiling (**{qs['correct']}/{qs['n']}**) — "
                       "this run cannot rank models")
        followups.append("add harder structured/agent tasks or partial credit; "
                         "an all-correct run carries no ranking signal")

    abb = (a or {}).get("summary", {}) or {}
    if (d and d.get("summary", {}).get("accuracy") == 1.0
            and abb.get("exec_score") == 1.0 and abb.get("rubric_score") == 1.0):
        followups.append("dev and ab also hit their ceilings; expand the task set "
                         "before drawing a model ranking")

    caveats.append("single run — no repeats, so small score differences may be noise")
    caveats.append("token counts include server-side thinking; "
                   "content-only speed and thinking-inclusive speed are shown separately")
    return caveats, followups


def _demote(md: str, levels: int = 2) -> str:
    """Shift markdown headings down so an embedded report keeps one outline."""
    out = []
    for line in md.splitlines():
        if line.startswith("#"):
            line = "#" * levels + line
        out.append(line)
    return "\n".join(out)


def build_run_report(run_dir: str | Path) -> str:
    run_dir = Path(run_dir)
    docs = {std: _load(run_dir, std) for std in ("quality", "perf", "dev", "ab")}
    q, p, d, a = docs["quality"], docs["perf"], docs["dev"], docs["ab"]
    if not any(docs.values()):
        raise FileNotFoundError(f"no result documents in {run_dir}")

    first = q or p or d or a
    meta = first.get("meta", {})
    settings = meta.get("settings") or {}
    status = _status(run_dir)
    model = meta.get("model", run_dir.parent.name)
    quant = settings.get("quant")
    rev = meta.get("harness_rev", 1)
    status_txt = status.get("status") or "unknown (legacy)"

    # --- run card ----------------------------------------------------------
    def setting(key: str) -> str:
        v = settings.get(key)
        if v is None:
            return "**not recorded**"
        if key == "preserve_thinking":
            return "yes" if v else "no"
        if key == "context_length":
            return f"{v} tok"
        return str(v)

    total_ms = 0.0
    for doc in (q, d, a):
        total_ms += sum(t.get("total_ms") or 0.0 for t in (doc or {}).get("tasks", []))
    if p:
        total_ms += sum(((pt.get("total_ms") or {}).get("mean") or 0.0)
                        * (pt.get("runs_ok") or 0)
                        for pt in p.get("points", []))

    lines = [
        f"# Benchmark report — `{model}`" + (f" ({quant})" if quant else ""),
        "",
        f"_run `{run_dir.name}` · harness rev {rev} · status **{status_txt}**_",
        "",
        "## Run card",
        "",
        "| field | value |",
        "|---|---|",
        f"| model | `{model}` |",
        f"| quantization | {setting('quant')} |",
        f"| reasoning level | {setting('reasoning_level')} |",
        f"| reasoning budget | {setting('reasoning_budget')} |",
        f"| preserve thinking | {setting('preserve_thinking')} |",
        f"| context length | {setting('context_length')} |",
        f"| endpoint | `{meta.get('endpoint', '—')}` |",
        f"| harness revision | {rev}" + (" (current)" if rev == HARNESS_REV else
                                         f" (current is {HARNESS_REV})") + " |",
        f"| standards written | {', '.join(k for k, v in docs.items() if v) or 'none'} |",
        f"| total execution time | {fmt_ms(total_ms) if total_ms else '—'} |",
        "",
    ]

    # --- scoreboard --------------------------------------------------------
    lines += ["## Headline scores", "", "| standard | headline |", "|---|---|"]
    if q:
        s = q.get("summary", {})
        st = s.get("structured") or {}
        lines.append(f"| quality | quiz **{st.get('correct', '—')}/{st.get('n', '—')}** "
                     f"({pct(st.get('accuracy'))}); "
                     f"requests {s.get('n_ok_requests', '—')}/{s.get('n_tasks', '—')} |")
    if d:
        s = d.get("summary", {})
        lines.append(f"| dev | **{s.get('passed', '—')}/{s.get('n_tasks', '—')}** passed "
                     f"({pct(s.get('accuracy'))}); composite **{s.get('composite_score', '—')}** |")
    if a:
        s = a.get("summary", {})
        code = s.get("code") or {}
        lines.append(f"| ab | code **{code.get('passed', '—')}/{code.get('n', '—')}**; "
                     f"exec **{s.get('exec_score', '—')}**; review **{s.get('rubric_score', '—')}** |")
    if p:
        h = p.get("headline") or {}
        decode = h.get("decode_tps_median")
        decode_txt = fmt_tps(decode) if decode is not None else \
            f"{fmt_tps(h.get('decode_tps_all_median'))} ‡"
        ttft = h.get("ttft_ms_median")
        ttft_txt = fmt_ms(ttft) if ttft is not None else \
            f"{fmt_ms(h.get('ttft_first_token_ms_median'))} ‡"
        diag = ((p.get("diagnosis") or [""])[0].split(":")[0]) or "—"
        lines.append(f"| perf | read **{fmt_tps(h.get('prefill_tps_median'))}**; "
                     f"write **{decode_txt}**; TTFT **{ttft_txt}**; {diag} |")
    lines.append("")

    # --- efficiency --------------------------------------------------------
    lines += ["## Efficiency (from the saved task records)", "",
              "Completion tokens include server-side thinking (the server's `usage`).", "",
              "| standard | solved | completion tokens | tokens / solved |",
              "|---|---|---|---|"]
    if q:
        tasks = q.get("tasks", [])
        correct = (q.get("summary", {}).get("structured") or {}).get("correct", 0)
        toks = _tokens(tasks)
        lines.append(f"| quality | {correct} correct | {toks or '—'} | "
                     f"{_per(toks, correct) if toks else '—'} |")
    if d:
        s = d.get("summary", {})
        toks = _tokens(d.get("tasks", []))
        lines.append(f"| dev | {s.get('passed', 0)} passed | {toks or '—'} | "
                     f"{_per(toks, s.get('passed') or 0) if toks else '—'} |")
    if a:
        s = a.get("summary", {})
        toks = s.get("output_tokens") or _tokens(a.get("tasks", []))
        tasks = a.get("tasks", [])
        passed = sum(1 for t in tasks if t.get("passed"))
        code_tasks = [t for t in tasks if t.get("kind") == "code"]
        code_passed = sum(1 for t in code_tasks if t.get("passed"))
        code_toks = _tokens(code_tasks)
        lines.append(f"| ab (code) | {code_passed} passed | {code_toks or '—'} | "
                     f"{_per(code_toks, code_passed) if code_toks else '—'} |")
        lines.append(f"| ab (all {len(tasks)}) | {passed} fully passed | {toks or '—'} | "
                     f"{_per(toks, passed) if toks else '—'} |")
    lines.append("")
    if a and a.get("summary", {}).get("reasoning_chars"):
        lines.append(f"ab streamed **{a['summary']['reasoning_chars']:,}** reasoning "
                     "characters (kept for audit; not scored as answer text).")
        lines.append("")
    if p:
        reasoning = sum(pt.get("reasoning_chunks_total") or 0 for pt in p.get("points", []))
        if reasoning:
            lines += [f"perf streamed **{reasoning:,}** thinking token(s) across the "
                      "measured requests; the content-only decode speed excludes them.", ""]

    # --- caveats / follow-ups ---------------------------------------------
    caveats, followups = _benchmark_flags(docs, status, settings)
    lines += ["## Data quality & caveats", ""]
    lines += [f"- {c}" for c in caveats]
    lines += ["", "## Recommended follow-ups", ""]
    lines += [f"- {f}" for f in followups] if followups else ["- none — data looks complete"]
    lines.append("")

    # --- failures ----------------------------------------------------------
    failed: list[str] = []
    for t in (d or {}).get("tasks", []):
        if not t.get("passed") and not t.get("request_error"):
            failed.append(f"dev `{t.get('task_id')}` — {t.get('checker_detail') or t.get('status')}")
    for t in (a or {}).get("tasks", []):
        if not t.get("passed"):
            failed.append(f"ab `{t.get('task_id')}` — {t.get('detail') or t.get('status')}")
    for t in (q or {}).get("tasks", []):
        if t.get("request_ok") and not (t.get("score") or {}).get("correct"):
            failed.append(f"quality `{t.get('task_id')}` — "
                          f"{(t.get('score') or {}).get('detail', 'wrong')}")
        elif not t.get("request_ok"):
            failed.append(f"quality `{t.get('task_id')}` — request failed: {t.get('error')}")
    if failed:
        lines += ["## Failed / partial tasks", ""]
        lines += [f"- {f}" for f in failed]
        lines.append("")

    # --- comparison --------------------------------------------------------
    if model != "mock-model":
        try:
            md = build_compare(run_dir.parent.parent, run_dir.parent,
                               len(STRUCTURED_TASKS), len(DEV_TASKS), len(AB_TASKS))
            lines += ["## Comparison (saved runs)", "", _demote(md).rstrip(), ""]
        except Exception as e:  # comparison is a view, never a reason to fail
            lines += ["## Comparison (saved runs)", "",
                      f"_could not build comparison: {type(e).__name__}: {e}_", ""]

    return "\n".join(lines).rstrip() + "\n"
