"""Full `bench all` against the mock: the end-to-end plumbing check the
README's smoke test describes, asserted instead of eyeballed."""
import json

from bench.cli import main
from bench.version import HARNESS_REV
from conftest import MockServer

SETTINGS_KEYS = {"quant", "reasoning_level", "reasoning_budget",
                 "preserve_thinking", "context_length"}


def test_bench_all_against_mock(tmp_path):
    srv = MockServer()
    # Trimmed perf sweep: the point of this test is plumbing, not speed numbers.
    rc = main(["all", "--model", "mock-model", "--endpoint", srv.endpoint,
               "--quant", "MOCK", "--root", str(tmp_path),
               "--prompt-sizes", "128", "--output-tokens", "64",
               "--measure-runs", "1", "--settle-s", "0"])
    srv.stop()
    assert rc == 0

    folder = next((tmp_path / "mock-model-MOCK").iterdir())
    files = sorted(p.name for p in folder.iterdir())
    assert files == ["ab.json", "ab.md", "compare.md", "dev.json",
                     "dev.md", "perf.json", "perf.md", "quality.json",
                     "quality.md", "report.md", "run-status.json"]

    q = json.loads((folder / "quality.json").read_text())
    a = json.loads((folder / "ab.json").read_text())
    assert q["summary"]["structured"]["correct"] == 13
    assert q["summary"]["structured"]["n"] == 13
    assert q["summary"]["n_ok_requests"] == q["summary"]["n_tasks"]
    assert "judge_dimension_means" not in q["summary"]
    assert "open_unjudged" not in q["summary"]
    d = json.loads((folder / "dev.json").read_text())
    assert d["summary"]["passed"] == 13 and d["summary"]["n_tasks"] == 13
    assert d["summary"]["composite_score"] == 100
    status = json.loads((folder / "run-status.json").read_text())
    assert status["status"] == "completed"
    assert status["completed"] == ["quality", "perf", "dev", "ab"]

    assert a["summary"]["n_tasks"] == 19
    assert a["summary"]["code"]["passed"] == 13
    assert a["summary"]["tests"]["tasks"][0]["caught"] == 3
    assert a["summary"]["exec_score"] == 1.0
    assert a["summary"]["rubric_score"] == 1.0
    assert a["summary"]["request_failures"] == 0

    for doc in (q, d, a, json.loads((folder / "perf.json").read_text())):
        assert set(doc["meta"]["settings"]) == SETTINGS_KEYS
        assert doc["meta"]["harness_rev"] == HARNESS_REV
