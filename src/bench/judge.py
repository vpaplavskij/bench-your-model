"""Deferred LLM-judge for a recorded quality run.

The open tasks (o1–o3) keep their raw answers in quality.json, so a judge can
run later against whatever server is up — e.g. a different local model on a PC
that can only serve one model at a time. Writes ``judge.{json,md}`` into the
run folder; ``quality.{json,md}`` stay untouched.

shortcut: re-judging the same folder overwrites judge.{json,md}; upgrade when
judging history needs to keep multiple judge verdicts side by side.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from .client import BenchClient
from .scoring import build_judge_messages, parse_judge_scores
from .tasks import OPEN_TASKS
from .textutil import strip_think


def judge_run(run_dir: Path, endpoint: str, model: str | None = None,
              api_key: str = "none", timeout_s: float = 300.0,
              client: BenchClient | None = None) -> dict:
    """Re-score the recorded open tasks with the judge server and return the doc."""
    qdoc = json.loads((run_dir / "quality.json").read_text())
    open_recs = [r for r in qdoc["tasks"] if r["suite"] == "open"]
    if not open_recs:
        raise ValueError(f"{run_dir / 'quality.json'} has no open tasks to judge")

    owns_client = client is None
    if client is None:
        client = BenchClient(endpoint=endpoint, model=model or "", api_key=api_key,
                             timeout_s=timeout_s)
    try:
        if not model:
            model = client.list_models()[0]
        if model == qdoc["meta"]["model"] and endpoint.rstrip("/") == qdoc["meta"]["endpoint"].rstrip("/"):
            print("WARNING: judge model/endpoint = model under test — this is self-assessment again.",
                  file=sys.stderr)

        entries: list[dict] = []
        for rec in open_recs:
            entry = {"task_id": rec["task_id"], "name": rec["name"],
                     "scores": None, "error": None, "raw": None}
            if not rec["request_ok"]:
                entry["error"] = "no recorded answer (request failed)"
                entries.append(entry)
                continue
            task = next(t for t in OPEN_TASKS if t["id"] == rec["task_id"])
            jres = client.chat(build_judge_messages(task, strip_think(rec["content"])))
            if not jres.ok:
                entry["error"] = jres.error
            else:
                entry["raw"] = jres.content[:500]
                scores = parse_judge_scores(jres.content, rec["score"]["dimensions"])
                if scores:
                    entry["scores"] = scores
                else:
                    entry["error"] = "judge output could not be parsed"
            entries.append(entry)
    finally:
        if owns_client:
            client.close()

    judged = [e for e in entries if e["scores"]]
    dims: dict[str, float] = {}
    for e in judged:
        for d, v in e["scores"].items():
            dims.setdefault(d, []).append(v)
    return {
        "meta": {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "endpoint": endpoint,
            "judge_model": model,
            "judged_run": qdoc["meta"]["timestamp"],
            "run_model": qdoc["meta"]["model"],
            "run_endpoint": qdoc["meta"]["endpoint"],
        },
        "tasks": entries,
        "summary": {
            "judged": len(judged),
            "dimensions": {d: sum(v) / len(v) for d, v in dims.items()},
            "overall": (sum(sum(e["scores"].values()) / len(e["scores"]) for e in judged)
                        / len(judged)) if judged else None,
        },
    }


def render_judge_markdown(doc: dict) -> str:
    m = doc["meta"]
    lines = [
        f"# Deferred judge — recorded run {m['judged_run']}",
        "",
        f"_judge: `{m['judge_model']}` @ `{m['endpoint']}`  ·  judged {m['timestamp']}  "
        f"·  answers from `{m['run_model']}` @ `{m['run_endpoint']}`_",
        "",
    ]
    dims = sorted({d for e in doc["tasks"] if e["scores"] for d in e["scores"]})
    lines.append("| task | " + " | ".join(dims) + " | avg | what happened |")
    lines.append("|---" * (len(dims) + 3) + "|")
    for e in doc["tasks"]:
        if e["scores"]:
            cells = " | ".join(f"{e['scores'][d]:.2f}" if d in e["scores"] else "—" for d in dims)
            avg = f"{sum(e['scores'].values()) / len(e['scores']):.2f}"
            what = "judged"
        else:
            cells = " | ".join("—" for _ in dims)
            avg = "—"
            what = e["error"] or "not judged"
        lines.append(f"| {e['task_id']} — {e['name']} | {cells} | {avg} | {what} |")
    s = doc["summary"]
    if s["overall"] is not None:
        lines += ["", f"**Overall judged score: {s['overall']:.2f}** ({s['judged']} task(s) judged)"]
        for d, mean in s["dimensions"].items():
            lines.append(f"- {d}: **{mean:.2f}**")
    lines += ["", "_quality.md still shows the original (possibly self-assessed) scores; "
                "judge.{json,md} holds this run's verdicts._"]
    return "\n".join(lines) + "\n"
