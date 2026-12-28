"""Per-model result folders and per-run output files.

Layout (one folder per model+quant; repeat runs append, never overwrite).
When ``--quant`` is given the quant is part of the folder key — one quant,
one folder:

    results/
      <model>-<QUANT>/              # one folder per model+quant pair
        2026-11-09T15-30-12Z/       # one subfolder per run (UTC timestamp)
          quality.json / perf.json / dev.json / ab.json
          quality.md   / perf.md   / dev.md   / ab.md
          ab-work/                    # ab only: answers, tests, logs

``bench all`` runs quality, perf, dev and ab back-to-back into one run folder.
"""

from __future__ import annotations

import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
def _safe_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]", "_", name).strip("_.") or "model"


def model_dir(root: str | Path, model: str, quant: str | None = None) -> Path:
    """Per-model folder. With ``quant`` given, the quant is part of the folder
    key: ``<root>/<model>-<QUANT>/`` — one quant per folder."""
    key = f"{_safe_name(model)}-{_safe_name(quant)}" if quant else _safe_name(model)
    return Path(root) / key


def model_display_name(model: str, quant: str | None = None) -> str:
    """The name used in reports for a model+quant pair."""
    return f"{model}-{quant}" if quant else model


def run_folder(model_dir: Path, ts: str) -> Path:
    return model_dir / ts


# --------------------------------------------------------------------------- #
# Orchestration: write one standard's outputs into the run folder
# --------------------------------------------------------------------------- #
_RUN_TS_FMT = "%Y-%m-%dT%H-%M-%SZ"


def now_ts() -> str:
    return datetime.now(timezone.utc).strftime(_RUN_TS_FMT)


def run_ts(root: str | Path, model: str, quant: str | None = None) -> str:
    """Fresh run-folder timestamp; reserves the folder atomically (mkdir with
    exist_ok=False) so two concurrent runs of the same model+quant never share
    one folder — a collision retries with the -N suffix."""
    d = model_dir(root, model, quant)
    ts = now_ts()
    n = 1
    while True:
        try:
            (d / ts).mkdir(parents=True, exist_ok=False)
            return ts
        except FileExistsError:
            n += 1
            ts = f"{now_ts()}-{n}"


def _atomic_write(path: Path, text: str) -> None:
    """Write ``text`` to ``path`` atomically.

    A crash mid-write must never leave a 0-byte ``quality.json`` that looks
    like a recorded run. Write a sibling temp file and rename it into place.
    """
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def write_standard(
    root: str | Path,
    model: str,
    folder_ts: str,
    std: str,
    doc: dict,
    md: str,
    quant: str | None = None,
) -> tuple[Path, Path]:
    """Write one standard's json+md into the run folder."""
    mdir = model_dir(root, model, quant=quant)
    rdir = run_folder(mdir, folder_ts)
    rdir.mkdir(parents=True, exist_ok=True)
    jp = rdir / f"{std}.json"
    mp = rdir / f"{std}.md"
    _atomic_write(jp, json.dumps(doc, indent=2))
    _atomic_write(mp, md)
    return jp, mp


def write_status(
    root: str | Path,
    model: str,
    folder_ts: str,
    status: str,
    quant: str | None = None,
    completed: list[str] | None = None,
) -> Path:
    """Write ``run-status.json`` (``running`` / ``completed`` / ``aborted``).

    Atomic so an interrupted run is explicit instead of looking like a run
    whose standards are simply missing.
    """
    rdir = run_folder(model_dir(root, model, quant=quant), folder_ts)
    rdir.mkdir(parents=True, exist_ok=True)
    path = rdir / "run-status.json"
    doc = {
        "status": status,
        "updated": datetime.now(timezone.utc).isoformat(),
        "completed": completed or [],
    }
    _atomic_write(path, json.dumps(doc, indent=2))
    return path
