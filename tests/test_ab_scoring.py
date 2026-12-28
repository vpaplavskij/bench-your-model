"""model-ab standard tests: reference answers pass, wrong answers fail, and
the mutation/rubric/JSON scorers behave exactly like the original harness."""
import json
import shutil

import pytest

from bench import ab
from bench.abtasks import AB_TASKS, extract_code
from bench.client import ChatResult
from bench.mockserver import AB_ANSWERS
from conftest import answer_client

HAS_PHP = shutil.which("php") is not None
CODE_IDS = [t["id"] for t in AB_TASKS if t["kind"] == "code"]


def task(task_id):
    return next(t for t in AB_TASKS if t["id"] == task_id)


def run(task_id, content, tmp_path):
    return ab._run_ab_task(answer_client(content), task(task_id), tmp_path / task_id)


@pytest.mark.parametrize("task_id", CODE_IDS)
def test_reference_code_answer_passes(task_id, tmp_path):
    if task(task_id)["lang"] == "php" and not HAS_PHP:
        pytest.skip("php not installed")
    rec = run(task_id, AB_ANSWERS[task_id], tmp_path)
    assert rec.passed, rec.detail
    assert rec.score == 1.0


@pytest.mark.parametrize("task_id", CODE_IDS)
def test_wrong_code_answer_fails(task_id, tmp_path):
    if task(task_id)["lang"] == "php" and not HAS_PHP:
        pytest.skip("php not installed")
    rec = run(task_id, "x = 1\n", tmp_path)
    assert not rec.passed
    assert rec.score == 0.0
    assert rec.status == "FAIL"


def test_mutation_test_task_scores_reference_suite(tmp_path):
    rec = run("py_tests", AB_ANSWERS["py_tests"], tmp_path)
    assert rec.original_pass is True
    assert rec.caught == 3
    assert rec.score == 1.0
    assert rec.passed


def test_mutation_test_task_scores_a_useless_suite_zero(tmp_path):
    # Exits 0 but asserts nothing: the correct module "passes", no mutant is
    # caught, so the mutation score is 0 — not a free pass.
    rec = run("py_tests", "print('ok')\n", tmp_path)
    assert rec.original_pass is True
    assert rec.caught == 0
    assert rec.score == 0.0
    assert not rec.passed


def test_rubric_truncated_answer_is_capped(tmp_path):
    # Keyword coverage alone cannot see truncation: a cut-off review that still
    # mentions every keyword must not score 1.00.
    rec = ab._run_ab_task(
        answer_client(AB_ANSWERS["rubric"], finish_reason="length"),
        task("arch_design"), tmp_path / "trunc")
    assert rec.finish_reason == "length"
    assert rec.score == 0.9
    assert not rec.passed
    assert "truncated" in rec.detail


def test_rubric_task_scores_keyword_coverage(tmp_path):
    rec = run("arch_design", AB_ANSWERS["rubric"], tmp_path)
    assert rec.score == 1.0
    assert all(rec.hits.values())

    empty = run("arch_design", "looks fine", tmp_path)
    assert empty.score == 0.0
    assert not empty.passed


def test_json_task_exact_match(tmp_path):
    rec = run("agentic_json", AB_ANSWERS["agentic_json"], tmp_path)
    assert rec.score == 1.0
    assert rec.passed

    partial = run(
        "agentic_json",
        '{"name": "read_file", "arguments": {"path": "wrong.py"}}',
        tmp_path,
    )
    assert 0.0 < partial.score < 1.0
    assert not partial.passed


def test_extract_code_handles_fences_and_truncation():
    py = "Here:\n```python\nprint(1)\n```\nDone."
    assert extract_code(py, "python") == "print(1)\n"

    php = "```php\nfunction f() {}\n```"
    assert extract_code(php, "php").startswith("<?php\n")

    truncated = "```python\nprint(1)"
    assert extract_code(truncated, "python") == "print(1)\n"

    bare = "def f():\n    return 1"
    assert extract_code(bare, "python") == "def f():\n    return 1\n"


class _FakeBenchClient:
    """Stands in for BenchClient: canned answers, in task order."""

    def __init__(self, answers, **_kwargs):
        self.answers = list(answers)
        self.i = 0
        self.requested_max_tokens = []

    def list_models(self):
        return ["mock-model"]

    def chat(self, messages, **kwargs):
        self.requested_max_tokens.append(kwargs.get("max_tokens"))
        content = self.answers[self.i]
        self.i += 1
        return ChatResult(ok=True, content=content, raw_finish_reason="stop",
                          stream_chunks=1, ttft_ms=1.0, total_ms=1.0,
                          prompt_tokens=10, completion_tokens=10)

    def close(self):
        pass


def test_run_assembles_scores_and_markdown(tmp_path, monkeypatch):
    ids = ["py_new", "py_tests", "arch_design", "agentic_json"]
    answers = [AB_ANSWERS["rubric"] if i == "arch_design" else AB_ANSWERS[i]
               for i in ids]
    monkeypatch.setattr(ab, "BenchClient",
                        lambda **_kw: _FakeBenchClient(answers))

    from bench.config import RunConfig

    cfg = RunConfig(model="mock-model", endpoint="http://x/v1")
    doc = ab.run_ab_benchmark(cfg, task_ids=ids, work_dir=tmp_path / "work")

    s = doc["summary"]
    assert s["n_tasks"] == 4
    assert s["code"] == {"n": 1, "passed": 1, "accuracy": 1.0}
    assert s["tests"]["mean_score"] == 1.0
    assert s["json"]["mean_score"] == 1.0
    assert s["rubric"]["mean_score"] == 1.0
    assert s["exec_score"] == 1.0
    assert s["rubric_score"] == 1.0
    assert s["request_failures"] == 0
    assert doc["meta"]["kind"] == "ab"
    assert set(doc["meta"]["settings"]) == {
        "quant", "reasoning_level", "reasoning_budget",
        "preserve_thinking", "context_length"}

    md = ab.render_ab_markdown(doc)
    assert "# A/B developer benchmark" in md
    assert "**EXEC TOTAL**" in md
    assert "py_tests" in md
    assert json.dumps(doc)  # serializable (full task records included)


def test_per_task_token_budgets_and_explicit_override(tmp_path, monkeypatch):
    from bench.config import RunConfig

    cfg = RunConfig(model="mock-model", endpoint="http://x/v1")

    fake = _FakeBenchClient([AB_ANSWERS["py_new"]])
    monkeypatch.setattr(ab, "BenchClient", lambda **_kw: fake)
    doc = ab.run_ab_benchmark(cfg, task_ids=["py_new"], work_dir=tmp_path / "a")
    assert fake.requested_max_tokens == [task("py_new")["max_tokens"]]
    assert doc["meta"]["max_tokens"] == "per-task (task.max_tokens)"

    fake2 = _FakeBenchClient([AB_ANSWERS["py_new"]])
    monkeypatch.setattr(ab, "BenchClient", lambda **_kw: fake2)
    doc2 = ab.run_ab_benchmark(cfg, task_ids=["py_new"], work_dir=tmp_path / "b",
                               max_tokens_override=512)
    assert fake2.requested_max_tokens == [512]
    assert doc2["meta"]["max_tokens"] == 512
