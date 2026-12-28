"""CLI entry point.

Eight subcommands share one executable:

* ``bench quality ...``  — accuracy harness (structured + multi-turn agent)
* ``bench perf ...``     — speed benchmark (prefill/decode, TTFT, bottlenecks)
* ``bench dev ...``      — developer/coding tasks (accuracy, errors, total time)
* ``bench ab ...``       — the model-ab suite: mixed-language code, mutation tests, rubric, JSON
* ``bench all ...``      — run quality, perf, dev and ab into ONE run folder
* ``bench compare ...``  — compare every existing recorded run (no benchmark needed)
* ``bench report ...``   — rebuild one run's consolidated `report.md` from its saved JSON
* ``bench mock ...``     — start a stdlib-only mock OpenAI server (smoke tests)

Running ``bench ...`` with no subcommand defaults to ``quality``.

Every run lands in a per-model folder:  ``<root>/<model>-<QUANT>/<run-ts>/``
(quant from ``--quant``, see REPORT_SPEC.md).
"""

from __future__ import annotations

import os
import sys

from .config import RunConfig, add_settings_args, build_parser, parse_args
from .humanize import pct
from .runner import run_benchmark, render_markdown


def _warn_no_quant(quant: str | None) -> None:
    if not quant:
        print("WARNING: --quant not given — the report will record 'not recorded' for "
              "the quantization. REPORT_SPEC.md requires the GGUF quant of the model "
              "under test (read it from the Unsloth Studio / llama.cpp startup).",
              file=sys.stderr)


def _warn_kept_work() -> None:
    print("WARNING: --keep-work kept ab-work/ — it holds hidden tests, reference "
          "code and extracted answers. Keep it local; never expose this results "
          "folder to a model under test.", file=sys.stderr)


def _perf_parser() -> "argparse.ArgumentParser":  # noqa: F821
    import argparse

    p = argparse.ArgumentParser(
        prog="bench perf",
        description="Speed benchmark: prefill/decode throughput, TTFT, stability, bottlenecks.",
    )
    p.add_argument("--endpoint", default=os.environ.get("BENCH_ENDPOINT", "http://localhost:8080/v1"))
    p.add_argument("--model", required=True)
    p.add_argument("--api-key", default=os.environ.get("BENCH_API_KEY", "none"))
    p.add_argument("--timeout", type=float, default=300.0,
                   help="seconds to wait between received bytes — a read-inactivity "
                        "timeout, not a total per-request limit (default: 300)")
    p.add_argument("--prompt-sizes", default="128,512,1024,2048",
                   help="comma-separated prompt sizes in tokens (default: 128,512,1024,2048)")
    p.add_argument("--output-tokens", type=int, default=256,
                   help="fixed output length per run (default: 256)")
    p.add_argument("--warmup-runs", type=int, default=1)
    p.add_argument("--measure-runs", type=int, default=3)
    p.add_argument("--settle-s", type=float, default=2.0,
                   help="pause between prompt sizes to let the server settle")
    p.add_argument("--root", default="results",
                   help="results root; results live under <root>/<model>/ (default: ./results)")
    add_settings_args(p)
    return p


def _run_perf(argv: list[str]) -> int:
    from . import perf as perf_mod
    from . import report

    args = _perf_parser().parse_args(argv)
    _warn_no_quant(args.quant)
    cfg = RunConfig(
        endpoint=args.endpoint,
        model=args.model,
        api_key=args.api_key,
        timeout_s=args.timeout,
        quant=args.quant,
        reasoning_level=args.reasoning_level,
        reasoning_budget=args.reasoning_budget,
        preserve_thinking=args.preserve_thinking,
        context_length=args.context_length,
    )
    sizes = [int(x) for x in args.prompt_sizes.split(",") if x.strip()]
    doc = perf_mod.run_perf_sweep(
        cfg,
        prompt_sizes=sizes,
        output_tokens=args.output_tokens,
        warmup_runs=args.warmup_runs,
        measure_runs=args.measure_runs,
        settle_s=args.settle_s,
    )

    # Per-model folder: <root>/<model>-<QUANT>/<run-ts>/perf.{json,md}
    ts = report.run_ts(args.root, args.model, args.quant)
    jp, mp = report.write_standard(
        args.root, args.model, ts, "perf", doc, perf_mod.render_perf_markdown(doc),
        quant=args.quant)

    n_err = sum(len(pt["errors"]) for pt in doc["points"])
    if n_err:
        print(f"WARNING: {n_err} perf run(s) errored — read perf.json, exit code is 0 "
              "by design (task failures are data, not aborts).", file=sys.stderr)

    print("\nDiagnosis:")
    for d in doc["diagnosis"]:
        print(f"  {d}")
    print(f"\nResults written to:\n  {jp}\n  {mp}")
    return 0


def _dev_parser():
    import argparse

    p = argparse.ArgumentParser(
        prog="bench dev",
        description="Developer/coding benchmark: accuracy, runtime errors, total time, ranking.",
    )
    p.add_argument("--endpoint", default=os.environ.get("BENCH_ENDPOINT", "http://localhost:8080/v1"))
    p.add_argument("--model", required=True)
    p.add_argument("--api-key", default=os.environ.get("BENCH_API_KEY", "none"))
    p.add_argument("--timeout", type=float, default=300.0,
                   help="seconds to wait between received bytes — a read-inactivity "
                        "timeout, not a total per-request limit (default: 300)")
    p.add_argument("--max-tokens", type=int, default=4096)
    p.add_argument("--task", action="append", default=[], metavar="ID",
                   help="run only specific dev task IDs (repeatable), e.g. --task d1")
    p.add_argument("--root", default="results",
                   help="results root; results live under <root>/<model>/ (default: ./results)")
    add_settings_args(p)
    return p


def _run_dev(argv: list[str]) -> int:
    from . import dev as dev_mod
    from . import report

    args = _dev_parser().parse_args(argv)
    _warn_no_quant(args.quant)
    cfg = RunConfig(
        endpoint=args.endpoint, model=args.model, api_key=args.api_key,
        timeout_s=args.timeout, max_tokens=args.max_tokens,
        quant=args.quant, reasoning_level=args.reasoning_level,
        reasoning_budget=args.reasoning_budget, preserve_thinking=args.preserve_thinking,
        context_length=args.context_length,
    )
    doc = dev_mod.run_dev_benchmark(cfg, task_ids=list(args.task))

    ts = report.run_ts(args.root, args.model, args.quant)
    jp, mp = report.write_standard(
        args.root, args.model, ts, "dev", doc, dev_mod.render_dev_markdown(doc),
        quant=args.quant)

    s = doc["summary"]
    scored = s["n_tasks"] - s["checker_errors"]  # checker-load failures are harness faults, not scored
    print(f"\nAccuracy: {s['passed']}/{scored} ({pct(s['accuracy'])})  |  "
          f"runtime errors: {s['runtime_errors']}  |  composite score: {s['composite_score']}/100")
    if doc["error_log"]:
        print(f"WARNING: {len(doc['error_log'])} dev task(s) failed/errored — read dev.json, "
              "exit code is 0 by design (task failures are data, not aborts).", file=sys.stderr)
        for e in doc["error_log"]:
            print(f"  - {e['task_id']}: {e['error']}")
    print(f"\nResults written to:\n  {jp}\n  {mp}")
    return 0


def _ab_parser():
    import argparse

    p = argparse.ArgumentParser(
        prog="bench ab",
        description="model-ab suite: Python/PHP coding, mutation tests, review rubric, JSON.",
    )
    p.add_argument("--endpoint", default=os.environ.get("BENCH_ENDPOINT", "http://localhost:8080/v1"))
    p.add_argument("--model", required=True)
    p.add_argument("--api-key", default=os.environ.get("BENCH_API_KEY", "none"))
    p.add_argument("--timeout", type=float, default=300.0,
                   help="seconds to wait between received bytes — a read-inactivity "
                        "timeout, not a total per-request limit (default: 300)")
    p.add_argument("--max-tokens", type=int, default=0,
                   help="override every task's max_tokens (default: 0 = use the "
                        "per-task budget, as the original model-ab harness does)")
    p.add_argument("--task", action="append", default=[], metavar="ID",
                   help="run only specific ab task IDs (repeatable), e.g. --task py_new")
    p.add_argument("--keep-work", action="store_true",
                   help="keep ab-work/ (extracted answers, hidden tests, logs) for "
                        "audit; off by default so results/ never stores hidden tests")
    p.add_argument("--root", default="results",
                   help="results root; results live under <root>/<model>/ (default: ./results)")
    add_settings_args(p)
    return p


def _run_ab(argv: list[str]) -> int:
    from . import ab as ab_mod
    from . import report

    args = _ab_parser().parse_args(argv)
    _warn_no_quant(args.quant)
    cfg = RunConfig(
        endpoint=args.endpoint, model=args.model, api_key=args.api_key,
        timeout_s=args.timeout, max_tokens=args.max_tokens,
        quant=args.quant, reasoning_level=args.reasoning_level,
        reasoning_budget=args.reasoning_budget, preserve_thinking=args.preserve_thinking,
        context_length=args.context_length,
    )

    # Reserve the run folder first: extracted answers and subprocess logs are
    # audit artifacts and belong inside it.
    ts = report.run_ts(args.root, args.model, args.quant)
    work_dir = report.run_folder(
        report.model_dir(args.root, args.model, quant=args.quant), ts) / "ab-work"
    doc = ab_mod.run_ab_benchmark(cfg, task_ids=list(args.task), work_dir=work_dir,
                                  max_tokens_override=args.max_tokens or None,
                                  keep_work=args.keep_work)

    jp, mp = report.write_standard(
        args.root, args.model, ts, "ab", doc, ab_mod.render_ab_markdown(doc),
        quant=args.quant)

    s = doc["summary"]
    exec_total = "—" if s["exec_score"] is None else f"{s['exec_score']:.3f}"
    review_total = "—" if s["rubric_score"] is None else f"{s['rubric_score']:.3f}"
    print(f"\nCode: {s['code']['passed']}/{s['code']['n']}  |  "
          f"exec total: {exec_total}  |  review total: {review_total}")
    if args.keep_work:
        _warn_kept_work()
    if doc["error_log"]:
        print(f"WARNING: {len(doc['error_log'])} ab task(s) had request failures — read "
              "ab.json, exit code is 0 by design (task failures are data, not aborts).",
              file=sys.stderr)
        for e in doc["error_log"]:
            print(f"  - {e['task_id']}: {e['error']}")
    print(f"\nResults written to:\n  {jp}\n  {mp}")
    return 0


def _run_quality(argv: list[str]) -> int:
    from . import report

    cfg = parse_args(argv)
    _warn_no_quant(cfg.quant)
    doc = run_benchmark(cfg)

    ts = report.run_ts(cfg.root, cfg.model, cfg.quant)
    jp, mp = report.write_standard(
        cfg.root, cfg.model, ts, "quality", doc, render_markdown(doc), quant=cfg.quant)

    s = doc["summary"]
    print(f"\nTasks: {s['n_tasks']} (ok {s['n_ok_requests']})  |  "
          f"structured accuracy: {s['structured']['correct']}/{s['structured']['n']}")
    if s["n_ok_requests"] < s["n_tasks"] or s["structured"]["correct"] < s["structured"]["n"] or s["checker_errors"]:
        print("WARNING: some tasks failed/errored — read the .json; exit code is 0 "
              "by design (task failures are data, not aborts).", file=sys.stderr)
    print(f"\nResults written to:\n  {jp}\n  {mp}")
    return 0


def _all_parser():
    import argparse

    p = argparse.ArgumentParser(
        prog="bench all",
        description="Run quality + perf + dev + ab back-to-back into ONE run folder.",
    )
    p.add_argument("--endpoint", default=os.environ.get("BENCH_ENDPOINT", "http://localhost:8080/v1"))
    p.add_argument("--model", required=True)
    p.add_argument("--api-key", default=os.environ.get("BENCH_API_KEY", "none"))
    p.add_argument("--timeout", type=float, default=300.0,
                   help="seconds to wait between received bytes — a read-inactivity "
                        "timeout, not a total per-request limit (default: 300)")
    p.add_argument("--max-tokens", type=int, default=4096)
    p.add_argument("--temperature", type=float, default=0.0,
                   help="sampling temperature for quality tasks (perf/dev run at 0.0)")
    p.add_argument("--suite", choices=["structured", "agent", "all"], default="all")
    p.add_argument("--prompt-sizes", default="128,512,1024,2048")
    p.add_argument("--output-tokens", type=int, default=256)
    p.add_argument("--measure-runs", type=int, default=3)
    p.add_argument("--settle-s", type=float, default=2.0)
    p.add_argument("--skip-ab", action="store_true",
                   help="skip the model-ab suite (mixed-language code, mutation "
                        "tests, review rubric, JSON); quality/perf/dev still run")
    p.add_argument("--keep-work", action="store_true",
                   help="keep ab-work/ (extracted answers, hidden tests, logs) for "
                        "audit; off by default so results/ never stores hidden tests")
    p.add_argument("--root", default="results")
    add_settings_args(p)
    return p


def _run_all(argv: list[str]) -> int:
    from . import ab as ab_mod
    from . import dev as dev_mod
    from . import perf as perf_mod
    from . import report

    args = _all_parser().parse_args(argv)
    _warn_no_quant(args.quant)
    cfg = RunConfig(
        endpoint=args.endpoint, model=args.model, api_key=args.api_key,
        timeout_s=args.timeout, max_tokens=args.max_tokens, temperature=args.temperature,
        suite=args.suite, root=args.root,
        quant=args.quant, reasoning_level=args.reasoning_level,
        reasoning_budget=args.reasoning_budget, preserve_thinking=args.preserve_thinking,
        context_length=args.context_length,
    )
    ts = report.run_ts(args.root, args.model, args.quant)
    mdir = report.model_dir(args.root, args.model, quant=args.quant)
    completed: list[str] = []

    def mark(status: str = "running") -> None:
        report.write_status(args.root, args.model, ts, status,
                            quant=args.quant, completed=completed)

    mark()
    try:
        print(f"=== quality ===")
        qdoc = run_benchmark(cfg)
        jp, mp = report.write_standard(args.root, args.model, ts, "quality",
                                       qdoc, render_markdown(qdoc), quant=args.quant)
        completed.append("quality")
        mark()
        print(f"  -> {mp}")

        print(f"\n=== perf ===")
        sizes = [int(x) for x in args.prompt_sizes.split(",") if x.strip()]
        pdoc = perf_mod.run_perf_sweep(
            cfg, prompt_sizes=sizes, output_tokens=args.output_tokens,
            warmup_runs=1, measure_runs=args.measure_runs, settle_s=args.settle_s)
        jp, mp = report.write_standard(args.root, args.model, ts, "perf",
                                       pdoc, perf_mod.render_perf_markdown(pdoc), quant=args.quant)
        completed.append("perf")
        mark()
        print(f"  -> {mp}")

        print(f"\n=== dev ===")
        ddoc = dev_mod.run_dev_benchmark(cfg)
        jp, mp = report.write_standard(args.root, args.model, ts, "dev",
                                       ddoc, dev_mod.render_dev_markdown(ddoc), quant=args.quant)
        completed.append("dev")
        mark()
        print(f"  -> {mp}")

        adoc = None
        if not args.skip_ab:
            print(f"\n=== ab ===")
            adoc = ab_mod.run_ab_benchmark(
                cfg, work_dir=report.run_folder(mdir, ts) / "ab-work",
                keep_work=args.keep_work)
            jp, mp = report.write_standard(args.root, args.model, ts, "ab",
                                           adoc, ab_mod.render_ab_markdown(adoc),
                                           quant=args.quant)
            completed.append("ab")
            mark()
            print(f"  -> {mp}")
            if args.keep_work:
                _warn_kept_work()

        if (qdoc["summary"]["n_ok_requests"] < qdoc["summary"]["n_tasks"]
                or qdoc["summary"]["checker_errors"] or ddoc["error_log"]
                or (adoc and adoc["error_log"])):
            print("WARNING: some tasks failed/errored — read the .json files; exit code is 0 "
                  "by design (task failures are data, not aborts).", file=sys.stderr)
    except BaseException:
        mark("aborted")
        raise
    mark("completed")

    from .abtasks import AB_TASKS
    from .compare import build_compare
    cp = report.run_folder(mdir, ts) / "compare.md"
    try:
        report._atomic_write(cp, build_compare(
            args.root, mdir,
            qdoc["summary"]["structured"]["n"],
            ddoc["summary"]["n_tasks"],
            n_ab=None if args.skip_ab else len(AB_TASKS)))
        print(f"  -> {cp}")
    except Exception as e:  # compare is a convenience view, not a standard
        print(f"WARNING: could not build compare.md — {type(e).__name__}: {e}",
              file=sys.stderr)

    from .runreport import build_run_report
    rp = report.run_folder(mdir, ts) / "report.md"
    try:
        report._atomic_write(rp, build_run_report(report.run_folder(mdir, ts)))
        print(f"  -> {rp}")
    except Exception as e:  # the consolidated report is a view, not a standard
        print(f"WARNING: could not build report.md — {type(e).__name__}: {e}",
              file=sys.stderr)

    if args.skip_ab:
        print(f"\nquality/perf/dev complete for `{args.model}` (ab skipped).")
    else:
        print(f"\nAll four standards complete for `{args.model}`.")
    print(f"  run folder : {mdir / ts}")
    return 0


def _run_compare(argv: list[str]) -> int:
    import argparse
    from pathlib import Path

    p = argparse.ArgumentParser(
        prog="bench compare",
        description="Compare every existing recorded run under <root>.",
    )
    p.add_argument("--root", default="results",
                   help="results root (default: ./results)")
    p.add_argument("--out", default=None,
                   help="output file (default: <root>/COMPARISON.md)")
    args = p.parse_args(argv)

    from .compare import build_compare_existing
    from .report import _atomic_write

    root = Path(args.root)
    text = build_compare_existing(root)
    out = Path(args.out) if args.out else root / "COMPARISON.md"
    _atomic_write(out, text)
    print(text, end="")
    print(f"Results written to: {out}")
    return 0


def _run_report(argv: list[str]) -> int:
    import argparse
    from pathlib import Path

    p = argparse.ArgumentParser(
        prog="bench report",
        description="Rebuild one run's consolidated report.md from its saved JSON.",
    )
    p.add_argument("run", help="path to a run folder, e.g. results/<model>-<QUANT>/<run-ts>")
    p.add_argument("--out", default=None,
                   help="output file (default: <run-folder>/report.md)")
    args = p.parse_args(argv)

    from .report import _atomic_write
    from .runreport import build_run_report

    run = Path(args.run)
    try:
        text = build_run_report(run)
    except FileNotFoundError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        print("This run folder holds no readable *.json — it was probably "
              "created but never completed. Nothing to report.", file=sys.stderr)
        return 2
    out = Path(args.out) if args.out else run / "report.md"
    _atomic_write(out, text)
    print(text, end="")
    print(f"Results written to: {out}")
    return 0


def _run_mock(argv: list[str]) -> int:
    from .mockserver import main as mock_main

    return mock_main(argv)


def main(argv: list[str] | None = None) -> int:
    argv = list(argv) if argv is not None else sys.argv[1:]
    # Dispatch on the first token BEFORE parsing, so `bench <mode> --help` works.
    mode = argv[0] if argv and argv[0] in ("quality", "perf", "dev", "ab", "all",
                                           "compare", "report", "mock") else "quality"
    # Drop the subcommand token only when it was typed explicitly ("bench quality ...").
    rest = argv[1:] if argv and argv[0] == mode else argv

    if mode == "perf":
        return _run_perf(rest)
    if mode == "dev":
        return _run_dev(rest)
    if mode == "ab":
        return _run_ab(rest)
    if mode == "all":
        return _run_all(rest)
    if mode == "compare":
        return _run_compare(rest)
    if mode == "report":
        return _run_report(rest)
    if mode == "mock":
        return _run_mock(rest)

    return _run_quality(rest)


if __name__ == "__main__":
    sys.exit(main())
