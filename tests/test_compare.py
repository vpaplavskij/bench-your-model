"""C3: harness revision/settings decide comparability (unstamped runs are rev 1)."""
import json

from bench.compare import build_compare
from bench.version import HARNESS_REV

SETTINGS = {"quant": "Q4", "reasoning_level": "high", "reasoning_budget": -1,
            "preserve_thinking": True, "context_length": 131072}


def make_run(tmp_path, folder, ts, meta_extra, settings=None):
    run = tmp_path / folder / ts
    run.mkdir(parents=True)
    meta = {"model": "X", "settings": settings or dict(SETTINGS)} | meta_extra
    (run / "quality.json").write_text(json.dumps(
        {"meta": meta, "summary": {"structured": {"correct": 11, "n": 11}}}))


def test_unstamped_run_is_marked_not_comparable(tmp_path):
    make_run(tmp_path, "X-Q4", "2026-01-01T00:00:00", {})
    make_run(tmp_path, "X-Q4", "2026-01-02T00:00:00", {"harness_rev": HARNESS_REV})
    md = build_compare(tmp_path, tmp_path / "X-Q4", 11, None)  # dev size irrelevant here
    rows = {line.split("|")[1].strip().split(" †")[0]: " †" in line
            for line in md.splitlines() if line.startswith("| X-Q4")}
    assert rows["X-Q4/2026-01-01T00:00:00"] is True   # rev 1 ≠ 3 → †
    assert rows["X-Q4/2026-01-02T00:00:00"] is False  # current rev → no †


def test_incomplete_server_settings_are_not_comparable(tmp_path):
    make_run(tmp_path, "X-Q4", "2026-01-02T00:00:00",
             {"harness_rev": HARNESS_REV},
             settings={**SETTINGS, "reasoning_budget": None})
    md = build_compare(tmp_path, tmp_path / "X-Q4", 11, None)
    row = next(line for line in md.splitlines() if line.startswith("| X-Q4"))
    assert " †" in row
    assert "high/?" in row


def test_aborted_run_is_visible_but_not_comparable(tmp_path):
    run = tmp_path / "X-Q4" / "2026-01-03T00:00:00"
    run.mkdir(parents=True)
    (run / "quality.json").write_text("")  # 0-byte phantom from a killed run
    (run / "run-status.json").write_text(json.dumps({"status": "aborted"}))

    md = build_compare(tmp_path, tmp_path / "X-Q4", 11, None)
    row = next(line for line in md.splitlines() if "2026-01-03T00:00:00" in line)
    assert "⛔" in row and " †" in row
    assert "aborted/interrupted" in md


def test_ab_scores_render_and_size_mismatch_is_marked(tmp_path):
    run = tmp_path / "X-Q4" / "2026-01-01T00:00:00"
    run.mkdir(parents=True)
    (run / "quality.json").write_text(json.dumps({
        "meta": {"model": "X", "harness_rev": HARNESS_REV,
                 "settings": SETTINGS},
        "summary": {"structured": {"correct": 11, "n": 11}}}))
    (run / "ab.json").write_text(json.dumps({
        "meta": {"model": "X", "harness_rev": HARNESS_REV,
                 "settings": SETTINGS},
        "summary": {"n_tasks": 19, "exec_score": 0.933, "rubric_score": 1.0},
        "tasks": []}))

    md = build_compare(tmp_path, tmp_path / "X-Q4", 11, None, 19)
    row = next(line for line in md.splitlines() if line.startswith("| X-Q4"))
    assert "0.933 · 1.0" in row
    assert " †" not in row            # 19 ab tasks = current size
    assert "ab (exec · review)" in md
    assert "| judge |" not in md      # judge column removed with the judge feature

    older = build_compare(tmp_path, None, 11, None, 18)
    row = next(line for line in older.splitlines() if line.startswith("| X-Q4"))
    assert " †" in row                # different ab suite size → not comparable
