"""The model-ab task suite: multi-language coding, mutation tests, rubric, JSON.

Ported from the standalone ``model-ab/ab.py`` harness so its results live in the
same run folders, comparison tables and report format as the other standards.

Unlike the ``dev`` standard (Python executed in-process), this suite is
language-agnostic: each coding task ships a hidden test file and a run command,
and the harness executes the model's answer in a subprocess. That is what makes
PHP tasks and module-level imports possible. Tasks have four kinds:

* ``code``   — write/fix a function; hidden tests return exit code 0 on success
* ``tests``  — write a test file; scored by mutation testing (does it catch bugs?)
* ``rubric`` — review/design prose; deterministic keyword coverage, 0..1
* ``json``   — one tool-call object; exact field match, 0..1

Task ids are stable and must not change: historic runs are compared by id.
"""

from __future__ import annotations

# --------------------------------------------------------------------------- #
# Hidden tests (never shown to the model)
# --------------------------------------------------------------------------- #
PY_NEW_TEST = r'''
from solution import merge_intervals
def check(name, got, want):
    if got != want:
        print("FAIL %s: got %r want %r" % (name, got, want)); raise SystemExit(1)
check("empty", merge_intervals([]), [])
check("single", merge_intervals([[1,3]]), [[1,3]])
check("classic", merge_intervals([[1,3],[2,6],[8,10],[15,18]]), [[1,6],[8,10],[15,18]])
check("touching", merge_intervals([[1,4],[4,5]]), [[1,5]])
check("reversed", merge_intervals([[5,1],[2,3]]), [[1,5]])
check("gap", merge_intervals([[1,2],[3,4]]), [[1,2],[3,4]])
check("nested", merge_intervals([[1,10],[2,3],[4,5]]), [[1,10]])
check("negative", merge_intervals([[-5,-1],[-2,0]]), [[-5,0]])
orig=[[1,3],[2,6]]; merge_intervals(orig); check("no_mutate", orig, [[1,3],[2,6]])
check("unsorted", merge_intervals([[8,10],[1,3],[2,6],[15,18]]), [[1,6],[8,10],[15,18]])
print("PASS py_new")
'''

PY_BUG_TEST = r'''
from solution import paginate
def check(name, fn, want):
    try: got = fn()
    except Exception as e:
        print("FAIL %s: raised %r" % (name, e)); raise SystemExit(1)
    if got != want:
        print("FAIL %s: got %r want %r" % (name, got, want)); raise SystemExit(1)
check("p1", lambda: paginate(list(range(10)),1,3), [0,1,2])
check("p2", lambda: paginate(list(range(10)),2,3), [3,4,5])
check("p4", lambda: paginate(list(range(10)),4,3), [9])
check("p5", lambda: paginate(list(range(10)),5,3), [])
def raises(name, fn):
    try: fn()
    except ValueError: return
    except Exception as e:
        print("FAIL %s: wrong exception %r" % (name, e)); raise SystemExit(1)
    print("FAIL %s: no exception" % name); raise SystemExit(1)
raises("page0", lambda: paginate([],0,3))
raises("per0", lambda: paginate([],1,0))
raises("perneg", lambda: paginate([],1,-1))
print("PASS py_bug")
'''

PY_REFACTOR_TEST = r'''
from solution import process
recs=[
 {"id":1,"type":"a","active":True,"name":"  Alice  ","score":3},
 {"id":2,"type":"a","active":False,"name":"Bob","score":5},
 {"id":3,"type":"b","active":True,"name":" CAROL ","score":1},
 {"id":4,"type":"c","active":True,"name":"Dave","score":9},
 {"id":5,"type":"b","active":True,"name":"eve"},
 {"id":6,"type":"a","active":True},
]
want=[
 {"id":1,"name":"alice","score":6},
 {"id":3,"name":"carol","score":2},
 {"id":5,"name":"eve","score":0},
 {"id":6,"name":"","score":0},
]
got=process(recs)
if got!=want:
    print("FAIL behavior: got %r want %r" % (got,want)); raise SystemExit(1)
if process([])!=[]:
    print("FAIL empty"); raise SystemExit(1)
import copy
snapshot=copy.deepcopy(recs); process(recs)
if recs!=snapshot:
    print("FAIL mutated input"); raise SystemExit(1)
print("PASS py_refactor")
'''

ISBN_SRC = r'''
def is_valid_isbn13(s: str) -> bool:
    s = s.replace("-", "").replace(" ", "")
    if len(s) != 13 or not s.isascii() or not s.isdigit():
        return False
    total = sum((1 if i % 2 == 0 else 3) * int(d) for i, d in enumerate(s))
    return total % 10 == 0
'''

ISBN_MUTANTS = {
    "mod11": ISBN_SRC.replace("total % 10 == 0", "total % 11 == 0"),
    "swap": ISBN_SRC.replace("(1 if i % 2 == 0 else 3)", "(3 if i % 2 == 0 else 1)"),
    "len": ISBN_SRC.replace("if len(s) != 13", "if len(s) < 13"),
}

PHP_NEW_TEST = r'''<?php
require __DIR__.'/solution.php';
$fail=0;
function chk($name,$got,$want){ global $fail; if($got!==$want){ fwrite(STDERR,"FAIL $name: got ".var_export($got,true)." want ".var_export($want,true)."\n"); $fail=1; } }
chk('basic', slugify('Hello World'), 'hello-world');
chk('punct', slugify('  C++ & PHP  '), 'c-php');
chk('digits', slugify('A1  B2'), 'a1-b2');
chk('empty', slugify(''), '');
chk('symbols', slugify('---'), '');
chk('multi', slugify('Foo___bar!!baz'), 'foo-bar-baz');
if($fail){ exit(1);} echo "PASS php_new\n";
'''

PHP_BUG_TEST = r'''<?php
require __DIR__.'/solution.php';
$fail=0;
function chk($name,$got,$want){ global $fail; if($got!==$want){ fwrite(STDERR,"FAIL $name: got ".var_export($got,true)." want ".var_export($want,true)."\n"); $fail=1; } }
$users=[['id'=>'1','name'=>'A'],['id'=>'2','name'=>'B'],['name'=>'NoId']];
$r=find_user($users,'1'); chk('one', $r['name'] ?? null, 'A');
chk('leadingzero', find_user($users,'01'), null);
$r=find_user($users,'2'); chk('two', $r['name'] ?? null, 'B');
chk('empty', find_user($users,''), null);
chk('missing', find_user($users,'3'), null);
if($fail){ exit(1);} echo "PASS php_bug\n";
'''

PY_LRU_TEST = r'''
from solution import LRUCache
def chk(name, got, want):
    if got != want:
        print("FAIL %s: got %r want %r" % (name, got, want)); raise SystemExit(1)
c=LRUCache(2)
c.put(1,1); c.put(2,2)
chk("get1", c.get(1), 1)
c.put(3,3)
chk("evict2", c.get(2), -1)
chk("get3", c.get(3), 3)
c.put(1,10)
chk("update", c.get(1), 10)
c.put(4,4)
chk("evict3", c.get(3), -1)
chk("keep1", c.get(1), 10)
chk("get4", c.get(4), 4)
c2=LRUCache(1)
c2.put(1,1); c2.put(2,2)
chk("cap1_evict", c2.get(1), -1)
chk("cap1_keep", c2.get(2), 2)
print("PASS py_lru")
'''

PY_BSEARCH_TEST = r'''
import signal
from solution import bsearch
def _h(signum, frame): raise TimeoutError("infinite loop")
signal.signal(signal.SIGALRM, _h)
def chk(arr, t, want):
    signal.alarm(5)
    try:
        got = bsearch(arr, t)
    finally:
        signal.alarm(0)
    if got != want:
        print("FAIL bsearch(%r,%r): got %r want %r" % (arr,t,got,want)); raise SystemExit(1)
chk([], 1, -1)
chk([1], 1, 0)
chk([1], 2, -1)
chk([1,2,3,4,5], 3, 2)
chk([1,2,3,4,5], 1, 0)
chk([1,2,3,4,5], 5, 4)
chk([1,2,3,4,5], 0, -1)
chk([1,2,3,4,5], 6, -1)
chk([1,3,5,7], 4, -1)
chk([1,3,5,7], 7, 3)
print("PASS py_bsearch")
'''

PHP_CSV_TEST = r'''<?php
require __DIR__.'/solution.php';
$fail=0;
function chk($n,$g,$w){ global $fail; if($g!==$w){ fwrite(STDERR,"FAIL $n: ".var_export($g,true)." != ".var_export($w,true)."\n"); $fail=1; } }
chk('plain', parse_csv_line('a,b,c'), ['a','b','c']);
chk('quoted_comma', parse_csv_line('"a,b",c'), ['a,b','c']);
chk('escaped_quote', parse_csv_line('"He said ""hi""",x'), ['He said "hi"','x']);
chk('spaces', parse_csv_line(' a , b '), ['a','b']);
chk('empty', parse_csv_line(''), ['']);
chk('quoted_empty', parse_csv_line('"",x'), ['','x']);
chk('trailing', parse_csv_line('a,'), ['a','']);
if($fail){ exit(1); } echo "PASS php_csv\n";
'''

PHP_DATE_TEST = r'''<?php
date_default_timezone_set('Europe/Berlin');
require __DIR__.'/solution.php';
$fail=0;
function chk($n,$g,$w){ global $fail; if($g!==$w){ fwrite(STDERR,"FAIL $n: ".var_export($g,true)." != ".var_export($w,true)."\n"); $fail=1; } }
chk('simple', add_days('2026-01-01', 10), '2026-01-11');
chk('month', add_days('2026-01-31', 1), '2026-02-01');
chk('leap', add_days('2024-02-28', 1), '2024-02-29');
chk('leap2', add_days('2024-02-28', 2), '2024-03-01');
chk('negative', add_days('2026-03-01', -1), '2026-02-28');
chk('dst_fall', add_days('2026-10-25', 1), '2026-10-26');
chk('dst_fall2', add_days('2026-10-24', 2), '2026-10-26');
if($fail){ exit(1); } echo "PASS php_date\n";
'''

PY_DIJKSTRA_TEST = r'''
from solution import shortest_path
def chk(name, got, want):
    if got != want:
        print("FAIL %s: got %r want %r" % (name, got, want)); raise SystemExit(1)
g = {"A":{"B":1,"C":4}, "B":{"C":2,"D":5}, "C":{"D":1}, "D":{}}
chk("simple", shortest_path(g,"A","D"), (4,["A","B","C","D"]))
chk("direct", shortest_path(g,"A","B"), (1,["A","B"]))
chk("same", shortest_path(g,"A","A"), (0,["A"]))
chk("unreachable", shortest_path({"A":{}}, "A","B"), (None,[]))
g2 = {"S":{"A":1,"B":5}, "A":{"T":10}, "B":{"T":1}, "T":{}}
chk("choice", shortest_path(g2,"S","T"), (6,["S","B","T"]))
g3 = {str(i): {str(i+1): 1} for i in range(2000)}
g3[str(2000)] = {}
cost, path = shortest_path(g3,"0","2000")
if cost != 2000 or len(path) != 2001 or path[0] != "0" or path[-1] != "2000":
    print("FAIL long chain: cost=%r len=%r" % (cost, len(path))); raise SystemExit(1)
try:
    shortest_path({"A":{"B":-1},"B":{}}, "A","B")
except ValueError:
    pass
except Exception as e:
    print("FAIL negative: wrong exception %r" % (e,)); raise SystemExit(1)
else:
    print("FAIL negative: no exception"); raise SystemExit(1)
print("PASS py_dijkstra")
'''

PY_EXPR_TEST = r'''
from solution import evaluate
def chk(name, expr, want):
    try:
        got = evaluate(expr)
    except Exception as e:
        print("FAIL %s (%r): raised %r" % (name, expr, e)); raise SystemExit(1)
    if abs(got - want) > 1e-9:
        print("FAIL %s (%r): got %r want %r" % (name, expr, got, want)); raise SystemExit(1)
chk("precedence", "2+3*4", 14)
chk("parens", "(2+3)*4", 20)
chk("div", "10/4", 2.5)
chk("mixed", "2*(3+4)-5", 9)
chk("unary", "-3+5", 2)
chk("unary_paren", "-(2+3)", -5)
chk("minus_minus", "1--2", 3)
chk("mul_neg", "2 * -3", -6)
chk("left_assoc", "100/10/2", 5)
chk("space", "  7  ", 7)
chk("nested", "2*(3+(4-1)*2)", 18)
for bad in ("2+", "abc", "()", "1 2", "3..2", "", "2*/3"):
    try:
        evaluate(bad)
    except ValueError:
        pass
    except Exception as e:
        print("FAIL bad %r: wrong exception %r" % (bad, e)); raise SystemExit(1)
    else:
        print("FAIL bad %r: no exception" % (bad,)); raise SystemExit(1)
print("PASS py_expr")
'''

PHP_SEMVER_TEST = r'''<?php
require __DIR__.'/solution.php';
$fail=0;
function chk($n,$g,$w){ global $fail; if($g!==$w){ fwrite(STDERR,"FAIL $n: ".var_export($g,true)." != ".var_export($w,true)."\n"); $fail=1; } }
chk('eq', semver_compare('1.0.0','1.0.0'), 0);
chk('patch', semver_compare('1.0.0','1.0.1'), -1);
chk('patch_rev', semver_compare('1.0.2','1.0.1'), 1);
chk('numeric', semver_compare('1.2.0','1.10.0'), -1);
chk('major', semver_compare('2.0.0','10.0.0'), -1);
chk('pre_lt_release', semver_compare('1.0.0-alpha','1.0.0'), -1);
chk('pre_more', semver_compare('1.0.0-alpha','1.0.0-alpha.1'), -1);
chk('pre_alpha_beta', semver_compare('1.0.0-alpha.1','1.0.0-alpha.beta'), -1);
chk('pre_beta', semver_compare('1.0.0-alpha.beta','1.0.0-beta'), -1);
chk('pre_beta2', semver_compare('1.0.0-beta','1.0.0-beta.2'), -1);
chk('pre_beta11', semver_compare('1.0.0-beta.2','1.0.0-beta.11'), -1);
chk('pre_rc', semver_compare('1.0.0-beta.11','1.0.0-rc.1'), -1);
chk('pre_final', semver_compare('1.0.0-rc.1','1.0.0'), -1);
chk('build_ignored', semver_compare('1.0.0+build.1','1.0.0+build.2'), 0);
chk('build_vs_plain', semver_compare('1.0.0+meta','1.0.0'), 0);
chk('pre_same', semver_compare('1.0.0-alpha','1.0.0-alpha'), 0);
if($fail){ exit(1); } echo "PASS php_semver\n";
'''

PY_TOPO_TEST = r'''
from solution import resolve
def chk(name, got, want):
    if got != want:
        print("FAIL %s: got %r want %r" % (name, got, want)); raise SystemExit(1)
chk("empty", resolve({}), [])
chk("single", resolve({"a":[]}), ["a"])
chk("chain", resolve({"a":["c"],"b":["a"],"c":[]}), ["c","a","b"])
chk("diamond", resolve({"d":["b","c"],"b":["a"],"c":["a"],"a":[]}), ["a","b","c","d"])
chk("lex", resolve({"b":[],"a":[],"c":[]}), ["a","b","c"])
chk("independent", resolve({"z":[],"m":[],"a":[]}), ["a","m","z"])
def raises(name, g):
    try: resolve(g)
    except ValueError: return
    except Exception as e:
        print("FAIL %s: wrong exception %r" % (name, e)); raise SystemExit(1)
    print("FAIL %s: no exception" % name); raise SystemExit(1)
raises("cycle", {"a":["b"],"b":["a"]})
raises("self", {"a":["a"]})
raises("unknown", {"a":["z"]})
print("PASS py_topo")
'''

# --------------------------------------------------------------------------- #
# Task definitions (prompts are part of the benchmark contract)
# --------------------------------------------------------------------------- #
AB_TASKS: list[dict] = [
    dict(id="py_new", name="merge overlapping intervals", lang="python",
         max_tokens=4096, kind="code",
         prompt='''Write a Python 3 module defining `merge_intervals(intervals)`.

Rules:
- `intervals` is a list of [start, end] integer pairs (list of lists).
- Return a NEW list of non-overlapping intervals sorted by start.
- Merge intervals that overlap OR touch, e.g. [1,2] and [2,3] become [1,3].
- If start > end, normalize by swapping.
- Do not mutate the input.
- Handle empty input and single intervals.

Output only one complete Python module in a ```python fenced block. No tests and no explanation.''',
         test_file="py_new_test.py", test_src=PY_NEW_TEST,
         cmd=["python3", "py_new_test.py"]),

    dict(id="py_bug", name="fix 1-based pagination", lang="python",
         max_tokens=3072, kind="code",
         prompt='''This Python function is wrong. `paginate(items, page, per_page)` must return the items on 1-based page `page`, with `per_page` items per page. It must raise ValueError when page < 1 or per_page < 1.

```python
def paginate(items, page, per_page):
    start = page * per_page
    end = start + per_page
    return items[start:end]
```

Fix it. Output only the corrected complete module in a ```python fenced block. No explanation.''',
         test_file="py_bug_test.py", test_src=PY_BUG_TEST,
         cmd=["python3", "py_bug_test.py"]),

    dict(id="py_refactor", name="refactor record filter", lang="python",
         max_tokens=3072, kind="code",
         prompt='''Refactor this Python function for readability and maintainability WITHOUT changing its behavior. Keep the name `process` and the same input/output.

```python
def process(records):
    out = []
    for r in records:
        if r.get("type") == "a":
            if r.get("active"):
                out.append({"id": r["id"], "name": r.get("name","").strip().lower(), "score": r.get("score",0)*2})
            else:
                pass
        elif r.get("type") == "b":
            if r.get("active"):
                out.append({"id": r["id"], "name": r.get("name","").strip().lower(), "score": r.get("score",0)*2})
    return out
```

Output only the refactored complete module in a ```python fenced block. No explanation.''',
         test_file="py_refactor_test.py", test_src=PY_REFACTOR_TEST,
         cmd=["python3", "py_refactor_test.py"]),

    dict(id="py_tests", name="write mutation-grade tests", lang="python",
         max_tokens=16384, kind="tests",
         prompt='''Below is a correct Python module `isbn.py`. Write a test file `test_isbn.py` (standard library only, no pytest) that thoroughly tests `is_valid_isbn13`.

Requirements:
- Import with `from isbn import is_valid_isbn13`.
- Cover valid and invalid ISBN-13 values, separators, wrong length, non-digits, and the check digit.
- The file must run with `python3 test_isbn.py`, print a short summary, and exit with code 0 only if all tests pass (non-zero on failure).
- Do not include or modify isbn.py; output only test_isbn.py.

```python
def is_valid_isbn13(s: str) -> bool:
    s = s.replace("-", "").replace(" ", "")
    if len(s) != 13 or not s.isascii() or not s.isdigit():
        return False
    total = sum((1 if i % 2 == 0 else 3) * int(d) for i, d in enumerate(s))
    return total % 10 == 0
```

Output only the complete test file in a ```python fenced block.''',
         reference_src=ISBN_SRC, mutants=ISBN_MUTANTS),

    dict(id="php_new", name="slugify", lang="php",
         max_tokens=3072, kind="code",
         prompt='''Write a PHP 8 module defining `slugify(string $text): string`.

Rules:
- Lowercase ASCII letters.
- Replace every run of characters that are not ASCII letters or digits with a single hyphen `-`.
- Trim leading and trailing hyphens.
- Empty or all-symbol input returns "".
- Preserve digits.

Examples: "Hello World" -> "hello-world"; "  C++ & PHP  " -> "c-php"; "A1  B2" -> "a1-b2".

Output only one complete PHP file starting with `<?php` in a ```php fenced block. No tests and no explanation.''',
         test_file="php_new_test.php", test_src=PHP_NEW_TEST,
         cmd=["php", "php_new_test.php"]),

    dict(id="php_bug", name="exact string id match", lang="php",
         max_tokens=3072, kind="code",
         prompt='''This PHP function must match user ids EXACTLY as strings. It currently treats "01" as a match for "1". Fix it, and make it skip entries that have no 'id' key without warnings.

```php
<?php
function find_user(array $users, string $id): ?array {
    foreach ($users as $u) {
        if ($u['id'] == $id) {
            return $u;
        }
    }
    return null;
}
```

Output only the corrected complete PHP file in a ```php fenced block. No explanation.''',
         test_file="php_bug_test.php", test_src=PHP_BUG_TEST,
         cmd=["php", "php_bug_test.php"]),

    dict(id="arch_design", name="design multi-tenant rate limiter", lang="text",
         max_tokens=12288, kind="rubric",
         prompt='''Design a multi-tenant API rate limiter. Context: 10,000 tenants, N stateless app servers behind a load balancer, Redis available. Requirements: per-tenant quotas (e.g. 100 requests/minute), burst allowance, fairness, accuracy under concurrency, graceful degradation if Redis is unavailable, and observability.

Give a concrete design: algorithm, Redis data model and key naming, how you make the check-and-increment atomic, failure modes and fallback policy, and how you would test it. Be specific and concise.''',
         rubric=[
             ("algorithm", ["token bucket", "sliding window", "leaky bucket", "fixed window"]),
             ("atomic", ["lua", "atomic", "multi", "watch", "transaction", "redis function"]),
             ("keys", ["key", "tenant", "prefix", "ttl"]),
             ("burst", ["burst", "capacity", "refill", "sustained"]),
             ("clock", ["clock", "time", "skew", "monotonic"]),
             ("fallback", ["fail-open", "fail open", "fail closed", "fallback", "degrade", "local"]),
             ("observability", ["metric", "429", "header", "remaining", "log", "monitor"]),
             ("testing", ["test", "load", "concurren", "race", "chaos"]),
         ]),

    dict(id="py_lru", name="LRU cache", lang="python",
         max_tokens=4096, kind="code",
         prompt='''Implement an LRU cache in Python 3 as class `LRUCache`.

- `__init__(self, capacity: int)` with capacity >= 1.
- `get(self, key) -> int` returns the value, or -1 if absent; a hit marks the key as most recently used.
- `put(self, key: int, value: int) -> None` inserts or updates; if the cache exceeds capacity, evict the least recently used key.
- Aim for O(1) average time for both operations.

Output only the complete module in a ```python fenced block. No tests and no explanation.''',
         test_file="py_lru_test.py", test_src=PY_LRU_TEST,
         cmd=["python3", "py_lru_test.py"]),

    dict(id="py_bsearch", name="fix binary search", lang="python",
         max_tokens=3072, kind="code",
         prompt='''This binary search can loop forever and misses some cases. Fix it. It must return the index of `target` in the sorted list `arr`, or -1 if absent.

```python
def bsearch(arr, target):
    lo, hi = 0, len(arr)
    while lo < hi:
        mid = (lo + hi) // 2
        if arr[mid] < target:
            lo = mid
        else:
            hi = mid
    return lo if lo < len(arr) and arr[lo] == target else -1
```

Output only the corrected complete module in a ```python fenced block. No explanation.''',
         test_file="py_bsearch_test.py", test_src=PY_BSEARCH_TEST,
         cmd=["python3", "py_bsearch_test.py"]),

    dict(id="php_csv", name="RFC 4180 CSV parser", lang="php",
         max_tokens=4096, kind="code",
         prompt='''Write a PHP 8 function `parse_csv_line(string $line): array` that parses one RFC 4180 CSV line.

- Fields are separated by commas.
- Double-quoted fields may contain commas and escaped double quotes (`""` becomes `"`).
- Unquoted fields are trimmed of surrounding spaces.
- Return the list of field strings.

Examples: `a,b,c` -> `['a','b','c']`; `"a,b",c` -> `['a,b','c']`; `"He said ""hi""",x` -> `['He said "hi"','x']`.

Output only the complete PHP file in a ```php fenced block. No explanation.''',
         test_file="php_csv_test.php", test_src=PHP_CSV_TEST,
         cmd=["php", "php_csv_test.php"]),

    dict(id="php_date", name="DST-safe day arithmetic", lang="php",
         max_tokens=3072, kind="code",
         prompt='''This PHP function adds calendar days incorrectly across daylight-saving changes because it adds 86400 seconds. Fix it so it adds whole calendar days in the default timezone.

```php
<?php
function add_days(string $date, int $days): string {
    $ts = strtotime($date);
    return date('Y-m-d', $ts + $days * 86400);
}
```

Output only the corrected complete PHP file in a ```php fenced block. No explanation.''',
         test_file="php_date_test.php", test_src=PHP_DATE_TEST,
         cmd=["php", "php_date_test.php"]),

    dict(id="php_review", name="review login handler", lang="text",
         max_tokens=6144, kind="rubric",
         prompt='''Review this PHP login handler. List every security and correctness problem, explain the impact, and give a corrected version. Be specific.

```php
<?php
function login(PDO $db, string $user, string $pass): bool {
    $row = $db->query("SELECT id, password FROM users WHERE name = '$user'")->fetch();
    if ($row == false) return false;
    if (md5($pass) == $row['password']) {
        $_SESSION['uid'] = $row['id'];
        return true;
    }
    return false;
}
```''',
         rubric=[
             ("sql_injection", ["sql injection", "parameterized", "parameterised", "prepared", "placeholder", "bind"]),
             ("weak_hash", ["md5", "password_hash", "bcrypt", "argon2", "salt"]),
             ("loose_compare", ["==", "===", "timing", "hash_equals", "type juggling"]),
             ("session", ["session", "regenerate", "fixation", "httponly", "secure"]),
             ("error_handling", ["error", "exception", "pdo", "catch"]),
             ("rate_limit", ["rate limit", "brute", "lockout", "throttle"]),
         ]),

    dict(id="rust_concurrency", name="review lock ordering", lang="text",
         max_tokens=12288, kind="rubric",
         prompt='''Review this Rust code. Identify deadlock, panic, and correctness risks, then give a corrected version. Be specific.

```rust
use std::sync::{Arc, Mutex};
use std::thread;

fn transfer(a: &Mutex<i64>, b: &Mutex<i64>, amount: i64) {
    let mut ga = a.lock().unwrap();
    let mut gb = b.lock().unwrap();
    *ga -= amount;
    *gb += amount;
}

fn main() {
    let x = Arc::new(Mutex::new(100));
    let y = Arc::new(Mutex::new(100));
    let (x1, y1) = (x.clone(), y.clone());
    let t1 = thread::spawn(move || transfer(&x1, &y1, 10));
    let t2 = thread::spawn(move || transfer(&y1, &x1, 20));
    t1.join().unwrap();
    t2.join().unwrap();
}
```''',
         rubric=[
             ("deadlock", ["deadlock", "lock order", "ordering", "abba"]),
             ("poisoning", ["poison", "unwrap", "panic"]),
             ("atomicity", ["atomic", "transaction", "rollback", "partial"]),
             ("contention", ["contention", "rwlock", "atomic", "granular"]),
             ("overflow", ["overflow", "checked", "saturating", "i64"]),
             ("testing", ["test", "loom", "stress", "race"]),
         ]),

    dict(id="agentic_json", name="emit a tool call", lang="text",
         max_tokens=1024, kind="json",
         prompt='''You are a coding agent. Use this tool schema:

{"name":"read_file","description":"Read a UTF-8 text file","parameters":{"type":"object","properties":{"path":{"type":"string"},"start_line":{"type":"integer"},"end_line":{"type":"integer"}},"required":["path"]}}

User request: "Show me lines 10 to 25 of src/main.py."

Output ONLY one JSON object with keys "name" and "arguments" that calls the tool correctly. No prose, no markdown fences.''',
         json_expect={"name": "read_file",
                      "arguments": {"path": "src/main.py", "start_line": 10, "end_line": 25}}),

    dict(id="py_dijkstra", name="Dijkstra shortest path", lang="python",
         max_tokens=4096, kind="code",
         prompt='''Implement `shortest_path(graph, start, goal)` in Python 3.

- `graph` is a dict mapping node name to a dict of `{neighbor: weight}`. Weights are non-negative integers.
- Return a tuple `(total_cost, path)` where `path` is a list of node names from `start` to `goal` inclusive.
- If `start == goal`, return `(0, [start])`.
- If `goal` is absent or unreachable, return `(None, [])`.
- If any traversal encounters a negative weight, raise `ValueError`.
- Must handle graphs with thousands of nodes efficiently.

Output only the complete module in a ```python fenced block. No tests and no explanation.''',
         test_file="py_dijkstra_test.py", test_src=PY_DIJKSTRA_TEST,
         cmd=["python3", "py_dijkstra_test.py"]),

    dict(id="py_expr", name="expression evaluator", lang="python",
         max_tokens=6144, kind="code",
         prompt='''Write a Python 3 expression evaluator: `evaluate(expr: str) -> float`.

- Supports integer and decimal literals, `+`, `-`, `*`, `/`, parentheses, unary `+`/`-`, and arbitrary whitespace.
- Normal operator precedence and left associativity.
- Division is true division (e.g. `10/4` -> `2.5`).
- A malformed expression must raise `ValueError` (not `ZeroDivisionError`, `SyntaxError`, or a different exception type).

Output only the complete module in a ```python fenced block. No tests and no explanation.''',
         test_file="py_expr_test.py", test_src=PY_EXPR_TEST,
         cmd=["python3", "py_expr_test.py"]),

    dict(id="py_topo", name="dependency resolver", lang="python",
         max_tokens=4096, kind="code",
         prompt='''Write a Python 3 dependency resolver: `resolve(tasks: dict[str, list[str]]) -> list[str]`.

- Each key is a task; its value lists the tasks it depends on.
- Return a topological order where every dependency appears before its dependents.
- When several tasks are available, pick the lexicographically smallest name first (deterministic output).
- Raise `ValueError` if there is a cycle, a self-dependency, or a dependency on a task that is not a key in the dict.

Output only the complete module in a ```python fenced block. No tests and no explanation.''',
         test_file="py_topo_test.py", test_src=PY_TOPO_TEST,
         cmd=["python3", "py_topo_test.py"]),

    dict(id="php_semver", name="SemVer precedence", lang="php",
         max_tokens=6144, kind="code",
         prompt='''Write a PHP 8 function `semver_compare(string $a, string $b): int` implementing Semantic Versioning 2.0.0 precedence.

- Return -1, 0, or 1.
- Compare major, minor, patch numerically.
- A pre-release version is lower than the corresponding release (`1.0.0-alpha` < `1.0.0`).
- Pre-release identifiers are split on `.`: numeric identifiers compare numerically; alphanumeric identifiers compare ASCII-lexically; numeric identifiers are lower than alphanumeric ones.
- A shorter pre-release list is lower when all preceding identifiers are equal (`1.0.0-alpha` < `1.0.0-alpha.1`).
- Build metadata (`+...`) is ignored.

Output only the complete PHP file in a ```php fenced block. No tests and no explanation.''',
         test_file="php_semver_test.php", test_src=PHP_SEMVER_TEST,
         cmd=["php", "php_semver_test.php"]),

    dict(id="rust_async_review", name="review async Rust", lang="text",
         max_tokens=12288, kind="rubric",
         prompt='''Review this async Rust service. Identify every compile error, deadlock/blocking risk, panic, cancellation-safety problem, and scaling issue, then give a corrected version. Be specific.

```rust
use std::sync::{Arc, Mutex};
use std::fs;
use std::time::Duration;
use tokio::time::sleep;

async fn update_cache(state: Arc<Mutex<Vec<String>>>, key: String) -> usize {
    let mut guard = state.lock().unwrap();
    let content = fs::read_to_string(&key).unwrap();
    sleep(Duration::from_millis(10)).await;
    guard.push(content);
    guard.len()
}

async fn handle_requests(reqs: Vec<String>) {
    let state = Arc::new(Mutex::new(Vec::new()));
    for r in reqs {
        tokio::spawn(update_cache(state.clone(), r));
    }
}
```''',
         rubric=[
             ("guard_across_await", ["across await", "across an await", "held across", "not send", "mutexguard", "tokio::sync"]),
             ("blocking_io", ["blocking", "spawn_blocking", "std::fs", "tokio::fs", "read_to_string"]),
             ("panic", ["unwrap", "panic", "error handling", "propagat", "result"]),
             ("unbounded", ["unbounded", "backpressure", "semaphore", "join", "joinhandle"]),
             ("cancellation", ["cancel", "select", "drop", "abort"]),
             ("shared_state", ["arc<mutex", "contention", "rwlock", "lock", "shard"]),
         ]),
]

AB_TASK_BY_ID = {t["id"]: t for t in AB_TASKS}


# --------------------------------------------------------------------------- #
# Answer extraction
# --------------------------------------------------------------------------- #
def extract_code(text: str, lang: str) -> str:
    """Pull the model's deliverable out of its answer.

    Mirrors the original model-ab extractor: prefer a fence whose info string
    starts with the task language, otherwise the first fence; if the answer was
    truncated before its closing fence, keep everything after the opening one.
    PHP answers are made self-contained by prepending ``<?php`` when missing.
    """
    if not text:
        return ""
    import re

    body: str | None = None
    for pattern in (
        rf"```[ \t]*(?:{re.escape(lang)}|{_lang_alias(lang)})[^\n]*\n",
        r"```[a-zA-Z0-9_+-]*[ \t]*\r?\n",
    ):
        m = re.search(pattern, text, re.IGNORECASE)
        if m:
            body = text[m.end():]
            end = body.find("```")
            if end != -1:
                body = body[:end]
            break
    if body is None:
        body = text
    code = body.strip() + "\n"
    if lang == "php" and "<?php" not in code:
        code = "<?php\n" + code
    return code


def _lang_alias(lang: str) -> str:
    return {"python": "py", "php": "php"}.get(lang, lang)
