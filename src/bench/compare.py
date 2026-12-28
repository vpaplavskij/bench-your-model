"""Cross-run comparison, written into the run folder after `bench all`.

Scans every recorded run under <root> (the .json files already carry settings,
summaries, perf headline and diagnosis) and renders two tables: all runs of
this model+quant, and the best comparable run per model+quant folder.

Comparability rules:
* Suite sizes changed over history (quiz 9→11 items, dev 9→13 jobs, ab
  0→22→19 jobs) and scoring changed at harness rev 2. Rows whose suite or harness rev
  (missing → 1) differs from the current run are marked † and excluded from
  the ranking. ``n_ab=None`` keeps pre-ab runs comparable on the old standards.
* Budget-0 runs (no thinking) are marked ⚠ — their speeds are not comparable
  with thinking runs, and self-inflated decode (usage counts reasoning tokens)
  is noted in the header.
"""

from __future__ import annotations

import json
from pathlib import Path

from .humanize import fmt_ms, fmt_tps
from .version import HARNESS_REV

_HDR = ("| run | settings | quiz | dev | ab (exec · review) "
        "| prefill / decode | TTFT | bottleneck | total |")
_SEP = "|---|---|---|---|---|---|---|---|---|"
_SETTINGS_KEYS = ("quant", "reasoning_level", "reasoning_budget",
                  "preserve_thinking", "context_length")


def _load_run(run: Path) -> dict | None:
    docs: dict[str, dict] = {}
    for std in ("quality", "perf", "dev", "ab"):
        p = run / f"{std}.json"
        if p.exists():
            try:
                docs[std] = json.loads(p.read_text())
            except (json.JSONDecodeError, ValueError):
                pass
    status = None
    sp = run / "run-status.json"
    if sp.exists():
        try:
            status = json.loads(sp.read_text()).get("status")
        except (json.JSONDecodeError, ValueError):
            status = "invalid"
    if not docs:
        return None if status != "aborted" else {
            "folder": run.parent.name, "ts": run.name, "model": "",
            "rev": 1, "settings": "—", "settings_ok": False,
            "status": status, "aborted": True, "quiz": "—", "n_quiz": None,
            "dev": "—", "n_dev": None, "composite": None, "ab": "—",
            "ab_exec": None, "n_ab": None, "perf": "—", "decode": None,
            "ttft": "—", "bottleneck": "—", "total": "—", "budget": None,
        }
    first = docs.get("quality") or docs.get("perf") or docs.get("dev") or docs.get("ab")
    st = first.get("meta", {}).get("settings") or {}
    q, p, d, a = (docs.get("quality"), docs.get("perf"),
                  docs.get("dev"), docs.get("ab"))
    qs = (q or {}).get("summary") or {}
    ds = (d or {}).get("summary") or {}
    a_s = (a or {}).get("summary") or {}
    h = (p or {}).get("headline") or {}
    st_sum = qs.get("structured") or {}

    total_ms = sum(t.get("total_ms") or 0.0 for t in (q or {}).get("tasks", []))
    total_ms += sum(t.get("total_ms") or 0.0 for t in (d or {}).get("tasks", []))
    total_ms += sum(t.get("total_ms") or 0.0 for t in (a or {}).get("tasks", []))
    total_ms += sum(((pt.get("total_ms") or {}).get("mean") or 0.0)
                    * (pt.get("runs_ok") or 0) for pt in (p or {}).get("points", []))

    diag = ((p or {}).get("diagnosis") or [""])[0].split(":")[0]
    # A run whose server settings are incomplete is not comparable per
    # REPORT_SPEC.md; `?` in the settings cell makes the gap visible.
    settings_ok = all(st.get(k) is not None for k in _SETTINGS_KEYS)
    # Thinking models can spend the whole output cap on reasoning: fall back to
    # the first-token / thinking-inclusive metrics and mark them ‡.
    ttft_content = h.get("ttft_ms_median")
    decode_content = h.get("decode_tps_median")
    ttft = fmt_ms(ttft_content if ttft_content is not None
                  else h.get("ttft_first_token_ms_median"))
    if ttft_content is None and h.get("ttft_first_token_ms_median") is not None:
        ttft += " ‡"
    decode = decode_content if decode_content is not None else h.get("decode_tps_all_median")
    decode_mark = "" if decode_content is not None else (" ‡" if decode is not None else "")
    return {
        "folder": run.parent.name,
        "ts": run.name,
        "model": first.get("meta", {}).get("model", ""),
        # Runs predating harness revision stamping are rev 1 (pre-1d3b66d).
        "rev": first.get("meta", {}).get("harness_rev", 1),
        "status": status,
        "aborted": status == "aborted",
        "settings": f"{st.get('quant') or '?'} · {st.get('reasoning_level') or '?'}"
                    f"/{st.get('reasoning_budget') if st.get('reasoning_budget') is not None else '?'}"
                    f" · {st.get('context_length') or '?'} tok",
        "settings_ok": settings_ok,
        "quiz": f"{st_sum.get('correct', '—')}/{st_sum.get('n', '—')}",
        "n_quiz": st_sum.get("n"),
        "dev": f"{ds.get('passed', '—')}/{ds.get('n_tasks', '—')} · {ds.get('composite_score', '—')}",
        "n_dev": ds.get("n_tasks"),
        "composite": ds.get("composite_score"),
        "ab": (f"{a_s.get('exec_score', '—')} · {a_s.get('rubric_score', '—')}"
               if a_s else "—"),
        "ab_exec": a_s.get("exec_score"),
        "n_ab": a_s.get("n_tasks"),
        "perf": f"{fmt_tps(h.get('prefill_tps_median'))} / {fmt_tps(decode)}{decode_mark}",
        "decode": decode_content,
        "ttft": ttft,
        "bottleneck": diag or "—",
        "total": fmt_ms(total_ms) if total_ms else "—",
        "budget": st.get("reasoning_budget"),
    }


def _cells(r: dict) -> str:
    mark = ""
    if r.get("aborted"):
        mark += " ⛔"
    if r.get("comparable") is False:
        mark += " †"
    if r["budget"] == 0:
        mark += " ⚠"
    return (f"| {r['folder']}/{r['ts']}{mark} | {r['settings']} | {r['quiz']} "
            f"| {r['dev']} | {r['ab']} | {r['perf']} | {r['ttft']} "
            f"| {r['bottleneck']} | {r['total']} |")


def _rank(r: dict) -> tuple:
    return (r["composite"] if r["composite"] is not None else -1,
            r["ab_exec"] if r["ab_exec"] is not None else -1,
            r["decode"] if r["decode"] is not None else -1)


def build_compare(root: str | Path, current_model_dir: Path | None,
                  n_quiz: int | None, n_dev: int | None,
                  n_ab: int | None = None) -> str:
    """Render compare.md. ``n_quiz``/``n_dev``/``n_ab`` = suite sizes of the
    current run; rows with different sizes are marked † and excluded from the
    ranking. When ``current_model_dir`` is None, no per-model filter is applied
    and the per-model table is omitted (used by the standalone ``bench compare``).
    ``n_ab=None`` keeps pre-ab runs comparable on the old standards."""
    rows: list[dict] = []
    for run in sorted(Path(root).glob("*/*/"), key=lambda r: r.name):
        r = _load_run(run)
        if not r or r["model"] == "mock-model":  # mock runs are plumbing tests, not model data
            continue
        r["comparable"] = (n_quiz is None or r["n_quiz"] == n_quiz) and \
                          (n_dev is None or r["n_dev"] == n_dev) and \
                          (n_ab is None or r["n_ab"] == n_ab) and \
                          r["settings_ok"] and \
                          not r.get("aborted") and \
                          r["rev"] == HARNESS_REV
        rows.append(r)

    this_run = sorted((r for r in rows if run_matches(r, current_model_dir)),
                      key=lambda r: r["ts"], reverse=True) if current_model_dir is not None else []
    best: dict[str, dict] = {}
    for r in sorted(rows, key=lambda r: r["ts"], reverse=True):
        rank = (r["composite"] if r["composite"] is not None else -1,
                r["decode"] if r["decode"] is not None else -1)
        cur = best.get(r["folder"])
        # Best comparable run wins; a comparable run always beats a † row.
        if cur is None or (r["comparable"] and (not cur["comparable"] or rank > _rank(cur))):
            best[r["folder"]] = r
    ranked = sorted(best.values(), key=lambda r: (r["comparable"], _rank(r)), reverse=True)

    lines = [
        "# Run comparison — all recorded runs",
        "",
        "_decode tok/s excludes thinking tokens from chunk timing but counts them in "
        "usage totals (see AGENTS.md), so treat it as an upper bound for thinking runs; "
        "⚠ = budget 0 (no thinking), † = different suite size, harness revision, or "
        "incomplete server settings (unknown values show as `?`), not comparable; "
        "‡ = thinking-inclusive metric (no answer tokens were produced); "
        "⛔ = run aborted/interrupted, not comparable.",
        "",
        *(["## This model+quant — every recorded run (newest first)",
           "",
           _HDR, _SEP,
           *(_cells(r) for r in this_run),
           ""] if this_run else []),
        "## Best run per model+quant (comparable suite, ranked by dev score, then ab exec, then decode)",
        "",
        _HDR, _SEP,
        *(_cells(r) for r in ranked),
    ]
    return "\n".join(lines) + "\n"


def run_matches(r: dict, current_model_dir: Path) -> bool:
    return r["folder"] == current_model_dir.name


def build_compare_existing(root: str | Path) -> str:
    """Standalone comparison of every existing recorded run (no new benchmark).
    Suite sizes are taken from the current harness; runs with different sizes
    or harness revisions are marked † and excluded from the ranking."""
    from .abtasks import AB_TASKS
    from .tasks import ALL_TASKS
    from .devtasks import DEV_TASKS

    n_quiz = sum(1 for t in ALL_TASKS if t["suite"] == "structured")
    return build_compare(root, None, n_quiz, len(DEV_TASKS), len(AB_TASKS))
