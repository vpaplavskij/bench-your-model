"""Harness revision: bump whenever scoring or metric definitions change.

1 = everything before commit 1d3b66d (audit fixes + docs).
2 = audit fixes + docs (pre-ab standard, pre-judge removal).
3 = ab suite integrated, LLM-judge/open tasks removed, thinking-aware perf
    output budget, atomic result writes, config-complete comparability.
4 = rubric truncation is a 0.90 cap (not 0.50): complete reviews that merely
    ran past max_tokens were being false-negatived; plus the consolidated
    report.md, ab-work removal/ integrity flags.
5 = task-design pass: dropped s1 (one-step arithmetic), d2 (one-line fix),
    d6 (duplicate of s6) and d13 (trivial seating); added s7/s8/a6 and
    d14/d15/d16 to break the 11/11 quality ceiling. Suite size changed.
6 = dropped the three always-perfect, slow AB review tasks (rust_review,
    arch_queue, py_review) to shorten the ab standard; AB suite size 22 -> 19.
compare.py treats runs with a different rev as not comparable (†).
"""

HARNESS_REV = 6
