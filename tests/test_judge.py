"""Deferred judging of recorded open tasks, through the judge_run interface."""
import json

from bench.client import ChatResult
from bench.judge import judge_run, render_judge_markdown
from conftest import FakeClient


def make_run(tmp_path, records):
    run = tmp_path / "run"
    run.mkdir()
    (run / "quality.json").write_text(json.dumps({
        "meta": {"model": "subject", "endpoint": "http://localhost:8080/v1",
                 "timestamp": "2026-11-22T00:00:00+00:00"},
        "tasks": records,
    }))
    return run


def open_rec(tid, name, dims, content="an answer", ok=True):
    return {"task_id": tid, "name": name, "suite": "open", "request_ok": ok,
            "content": content, "score": {"dimensions": dims}}


def judge_result(scores):
    return ChatResult(ok=True, content=json.dumps({"scores": scores, "justification": "x"}),
                      raw_finish_reason="stop", ttft_ms=1.0, total_ms=1.0)


def test_judge_scores_recorded_answers(tmp_path):
    run = make_run(tmp_path, [open_rec("o1", "summarization", ["faithfulness", "brevity"]),
                              open_rec("o2", "formatting", ["instruction_following"])])
    client = FakeClient([judge_result({"faithfulness": 0.75, "brevity": 1.0}),
                         judge_result({"instruction_following": 1.0})])
    doc = judge_run(run, "http://judge:9/v1", model="judge-m", client=client)
    assert doc["summary"]["judged"] == 2
    assert doc["summary"]["dimensions"] == {"faithfulness": 0.75, "brevity": 1.0,
                                            "instruction_following": 1.0}
    assert doc["meta"]["judge_model"] == "judge-m"
    md = render_judge_markdown(doc)
    assert "Overall judged score" in md


def test_unparseable_and_failed_answers_are_data(tmp_path):
    run = make_run(tmp_path, [open_rec("o1", "summarization", ["quality"]),
                              {"task_id": "o2", "name": "tone",
                               "suite": "open", "request_ok": False,
                               "content": "", "score": {"dimensions": ["quality"]}}])
    client = FakeClient([ChatResult(ok=True, content="not json", raw_finish_reason="stop",
                                    ttft_ms=1.0, total_ms=1.0)])
    doc = judge_run(run, "http://judge:9/v1", model="judge-m", client=client)
    assert doc["summary"]["judged"] == 0
    assert doc["summary"]["overall"] is None
    errors = {e["task_id"]: e["error"] for e in doc["tasks"]}
    assert errors["o1"] == "judge output could not be parsed"
    assert errors["o2"] == "no recorded answer (request failed)"
