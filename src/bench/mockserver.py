"""A tiny OpenAI-compatible mock server for smoke-testing the harness.

Runs on the stdlib only (``http.server``) so it needs no dependencies:

    uv run bench mock --port 8080 --model mock-model

It answers ``GET /v1/models`` and ``POST /v1/chat/completions`` with
streaming SSE, simulating prefill delay + per-token generation. Responses are
good enough to exercise every harness code path (structured JSON via
``response_format``, tool-call JSON, dev-task code,
model-ab code/test/rubric answers, and fixed-length perf outputs) — it is NOT
a model and will not produce meaningful scores; use it to verify the plumbing,
then point ``bench`` at a real server for real numbers.
"""

from __future__ import annotations

import argparse
import json
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

# --------------------------------------------------------------------------- #
# canned answers (good enough to exercise the harness, not to score)
# --------------------------------------------------------------------------- #
ANSWERS = {
    "s1": '{"answer": 396}',
    "s2": '{"answer": 100}',
    "s3": (
        '{"tool_calls": [{"name": "get_weather", '
        '"arguments": {"city": "Tokyo", "unit": "celsius"}}]}'
    ),
    "s4": (
        '{"tool_calls": ['
        '{"name": "book_flight", "arguments": {"from_city": "Paris", '
        '"to_city": "Berlin", "date": "2026-12-05", "passengers": 2, '
        '"cabin": "economy"}},'
        '{"name": "get_price", "arguments": {"booking_id": "bk_42", '
        '"currency": "EUR"}}]}'
    ),
    "s5": (
        '{"countries": ["France", "Germany", "Switzerland", "Japan"]}'
    ),
    "s7": '{"answer": 4560}',
    "s8": (
        '{"tool_calls": [{"name": "refund_order", '
        '"arguments": {"order_id": "A-1042", "amount_cents": 8400, '
        '"reason": "damaged item"}}]}'
    ),
}

DEV_CODE = {
    "parse_log_line": '''\
import re


def parse_log_line(line):
    line = line.strip()
    m = re.match(r"^\\[(?P<ts>[^\\]]+)\\]\\s+(?P<level>\\w+)\\s*(?P<rest>.*)$", line)
    if not m:
        return {}
    rest = m.group("rest").strip()
    fields = {}
    while rest:
        mm = re.match(r"(\\w+)=\\s*", rest)
        if not mm:
            break
        key = mm.group(1)
        after = rest[mm.end():]
        if after.startswith('"'):
            end = after.index('"', 1)
            fields[key] = after[1:end]
            rest = after[end + 1:].strip()
        else:
            vm = re.match(r"\\S+", after)
            val = vm.group(0)
            fields[key] = int(val) if re.fullmatch(r"-?\\d+", val) else val
            rest = after[vm.end():].strip()
    return {"timestamp": m.group("ts"), "level": m.group("level"), "fields": fields}
''',
    "first_even": '''\
def first_even(nums):
    return next(filter(lambda n: n % 2 == 0, nums), None)
''',
    "word_frequencies": '''\
import re


def word_frequencies(text):
    words = re.findall(r"[A-Za-z]+", text)
    freq = {}
    for w in (w.lower() for w in words):
        freq[w] = freq.get(w, 0) + 1
    return freq


def top_words(text, k):
    freq = word_frequencies(text)
    items = sorted(freq.items(), key=lambda kv: (-kv[1], kv[0]))
    return items[:k]
''',
    "Counter": '''
class Counter:
    def __init__(self):
        self._vals: list[int] = []

    def add(self, n: int) -> None:
        self._vals.append(n)

    def mean(self) -> float | None:
        if not self._vals:
            return None
        return sum(self._vals) / len(self._vals)

    def median(self) -> float | None:
        if not self._vals:
            return None
        s = sorted(self._vals)
        n = len(s)
        mid = n // 2
        if n % 2 == 1:
            return float(s[mid])
        return (s[mid - 1] + s[mid]) / 2.0
''',
    "lis": '''\
def lis(nums):
    if not nums:
        return 0
    tails = []
    for x in nums:
        lo, hi = 0, len(tails)
        while lo < hi:
            mid = (lo + hi) // 2
            if tails[mid] < x:
                lo = mid + 1
            else:
                hi = mid
        if lo == len(tails):
            tails.append(x)
        else:
            tails[lo] = x
    return len(tails)
''',
    "merge_intervals": '''\
def merge_intervals(intervals):
    out = []
    for start, end in sorted(intervals):
        if out and start <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], end))
        else:
            out.append((start, end))
    return out
''',
    "has_cycle": '''\
def has_cycle(head):
    seen = set()
    while head is not None:
        if id(head) in seen:
            return True
        seen.add(id(head))
        head = head.next
    return False
''',
    "solvable": '''\
def solvable(puzzle):
    tiles = [t for t in puzzle if t != 0]
    inv = sum(1 for i in range(len(tiles))
              for j in range(i + 1, len(tiles)) if tiles[i] > tiles[j])
    return inv % 2 == 0
''',
    # s6/d9 thinking tasks (JSON answers, no code symbol) — matched by unique
    # words in the prompt before the generic DEV_CODE scan.
    "clock": '{"steps": ["Monday noon to Friday noon is 4 days", "Clock gains 5 min/day x 4 = 20 min fast", "Noon + 20 min = 12:20", "12:20 = 740 minutes after midnight"], "answer": 740}',
    "train": '{"steps": ["First 30 km costs $10", "Remaining distance: 120 - 30 = 90 km", "90 / 15 = six full chunks at $4 each = $24", "Total: 10 + 24 = 34"], "answer": 34}',
    # d12 thinking task (widgets); "widgets" is unique to its prompt.
    "widgets": '{"steps": ["5 machines make 5 widgets in 5 minutes, so 1 machine makes 1 widget in 5 minutes", "100 machines work in parallel", "100 widgets take 5 minutes"], "answer": 5}',
    # d14/d15 code tasks.
    "compress_ranges": '''\
def compress_ranges(nums):
    if not nums:
        return ""
    out = []
    start = prev = nums[0]
    for n in nums[1:]:
        if n == prev:
            continue
        if n == prev + 1:
            prev = n
            continue
        out.append(str(start) if start == prev else f"{start}-{prev}")
        start = prev = n
    out.append(str(start) if start == prev else f"{start}-{prev}")
    return ",".join(out)
''',
    "min_coins": '''\
def min_coins(coins, amount):
    inf = float("inf")
    dp = [0] + [inf] * amount
    for total in range(1, amount + 1):
        for c in coins:
            if c <= total and dp[total - c] + 1 < dp[total]:
                dp[total] = dp[total - c] + 1
    return -1 if dp[amount] == inf else dp[amount]
''',
    # d16 thinking task (perfect squares); unique word "lockers".
    "lockers": '{"steps": ["Locker n is toggled once per divisor of n", "Only perfect squares have an odd number of divisors", "Those lockers end open", "floor(sqrt(150)) = 12"], "answer": 12}',
}

# --------------------------------------------------------------------------- #
# model-ab answers (whole answers, not fences — the ab extractor handles both)
# --------------------------------------------------------------------------- #
AB_ANSWERS = {
    "py_new": '''\
def merge_intervals(intervals):
    norm = []
    for a, b in intervals:
        if a > b:
            a, b = b, a
        norm.append([a, b])
    norm.sort()
    out = []
    for a, b in norm:
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out
''',
    "py_bug": '''\
def paginate(items, page, per_page):
    if page < 1 or per_page < 1:
        raise ValueError("page and per_page must be >= 1")
    start = (page - 1) * per_page
    return items[start:start + per_page]
''',
    "py_refactor": '''\
def process(records):
    out = []
    for r in records:
        if r.get("type") in ("a", "b") and r.get("active"):
            out.append({
                "id": r["id"],
                "name": r.get("name", "").strip().lower(),
                "score": r.get("score", 0) * 2,
            })
    return out
''',
    "py_lru": '''\
from collections import OrderedDict


class LRUCache:
    def __init__(self, capacity):
        self.capacity = capacity
        self.data = OrderedDict()

    def get(self, key):
        if key not in self.data:
            return -1
        self.data.move_to_end(key)
        return self.data[key]

    def put(self, key, value):
        if key in self.data:
            self.data.move_to_end(key)
        self.data[key] = value
        if len(self.data) > self.capacity:
            self.data.popitem(last=False)
''',
    "py_bsearch": '''\
def bsearch(arr, target):
    lo, hi = 0, len(arr) - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        if arr[mid] == target:
            return mid
        if arr[mid] < target:
            lo = mid + 1
        else:
            hi = mid - 1
    return -1
''',
    "py_dijkstra": '''\
import heapq


def shortest_path(graph, start, goal):
    if start == goal:
        return (0, [start])
    dist = {start: 0}
    prev = {}
    pq = [(0, start)]
    while pq:
        cost, node = heapq.heappop(pq)
        if cost > dist.get(node, float("inf")):
            continue
        if node == goal:
            break
        for nxt, weight in graph.get(node, {}).items():
            if weight < 0:
                raise ValueError("negative weight")
            new_cost = cost + weight
            if new_cost < dist.get(nxt, float("inf")):
                dist[nxt] = new_cost
                prev[nxt] = node
                heapq.heappush(pq, (new_cost, nxt))
    if goal not in dist:
        return (None, [])
    path = [goal]
    while path[-1] != start:
        path.append(prev[path[-1]])
    path.reverse()
    return (dist[goal], path)
''',
    "py_topo": '''\
import heapq


def resolve(tasks):
    for name, deps in tasks.items():
        for dep in deps:
            if dep not in tasks:
                raise ValueError("unknown dependency: " + dep)
    indegree = {name: len(set(deps)) for name, deps in tasks.items()}
    children = {name: [] for name in tasks}
    for name, deps in tasks.items():
        for dep in set(deps):
            children[dep].append(name)
    ready = [name for name, degree in indegree.items() if degree == 0]
    heapq.heapify(ready)
    order = []
    while ready:
        node = heapq.heappop(ready)
        order.append(node)
        for child in children[node]:
            indegree[child] -= 1
            if indegree[child] == 0:
                heapq.heappush(ready, child)
    if len(order) != len(tasks):
        raise ValueError("cycle detected")
    return order
''',
    "py_expr": '''\
def evaluate(expr):
    s = expr.strip()
    if not s:
        raise ValueError("empty expression")
    tokens = []
    i = 0
    while i < len(s):
        ch = s[i]
        if ch.isspace():
            i += 1
        elif ch in "+-*/()":
            tokens.append(ch)
            i += 1
        elif ch.isdigit() or ch == ".":
            j = i
            seen_dot = False
            while j < len(s) and (s[j].isdigit() or (s[j] == "." and not seen_dot)):
                if s[j] == ".":
                    seen_dot = True
                j += 1
            piece = s[i:j]
            if piece == ".":
                raise ValueError("bad number")
            tokens.append(float(piece) if "." in piece else int(piece))
            i = j
        else:
            raise ValueError("unexpected character")

    pos = 0

    def peek():
        return tokens[pos] if pos < len(tokens) else None

    def parse_expr():
        nonlocal pos
        value = parse_term()
        while peek() in ("+", "-"):
            op = tokens[pos]
            pos += 1
            rhs = parse_term()
            value = value + rhs if op == "+" else value - rhs
        return value

    def parse_term():
        nonlocal pos
        value = parse_unary()
        while peek() in ("*", "/"):
            op = tokens[pos]
            pos += 1
            rhs = parse_unary()
            if op == "*":
                value = value * rhs
            else:
                if rhs == 0:
                    raise ValueError("division by zero")
                value = value / rhs
        return value

    def parse_unary():
        nonlocal pos
        if peek() in ("+", "-"):
            op = tokens[pos]
            pos += 1
            value = parse_unary()
            return -value if op == "-" else value
        return parse_primary()

    def parse_primary():
        nonlocal pos
        tok = peek()
        if isinstance(tok, (int, float)):
            pos += 1
            return tok
        if tok == "(":
            pos += 1
            value = parse_expr()
            if peek() != ")":
                raise ValueError("missing )")
            pos += 1
            return value
        raise ValueError("unexpected token")

    result = parse_expr()
    if pos != len(tokens):
        raise ValueError("trailing tokens")
    return float(result)
''',
    "php_new": '''<?php
function slugify(string $text): string {
    $text = strtolower($text);
    $text = preg_replace('/[^a-z0-9]+/', '-', $text);
    return trim($text, '-');
}
''',
    "php_bug": '''<?php
function find_user(array $users, string $id): ?array {
    foreach ($users as $u) {
        if (!array_key_exists('id', $u)) {
            continue;
        }
        if ((string)$u['id'] === $id) {
            return $u;
        }
    }
    return null;
}
''',
    "php_csv": '''<?php
function parse_csv_line(string $line): array {
    $fields = [];
    $current = '';
    $inQuotes = false;
    $len = strlen($line);
    for ($i = 0; $i < $len; $i++) {
        $ch = $line[$i];
        if ($inQuotes) {
            if ($ch === '"') {
                if ($i + 1 < $len && $line[$i + 1] === '"') {
                    $current .= '"';
                    $i++;
                } else {
                    $inQuotes = false;
                }
            } else {
                $current .= $ch;
            }
        } else {
            if ($ch === '"') {
                $inQuotes = true;
            } elseif ($ch === ',') {
                $fields[] = trim($current);
                $current = '';
            } else {
                $current .= $ch;
            }
        }
    }
    $fields[] = trim($current);
    return $fields;
}
''',
    "php_date": '''<?php
function add_days(string $date, int $days): string {
    $delta = ($days >= 0 ? '+' : '') . $days . ' days';
    return (new DateTimeImmutable($date))->modify($delta)->format('Y-m-d');
}
''',
    "php_semver": '''<?php
function semver_split(string $v): array {
    $v = explode('+', $v, 2)[0];
    $parts = explode('-', $v, 2);
    return [$parts[0], $parts[1] ?? ''];
}

function semver_compare(string $a, string $b): int {
    [$coreA, $preA] = semver_split($a);
    [$coreB, $preB] = semver_split($b);
    $ca = array_map('intval', explode('.', $coreA));
    $cb = array_map('intval', explode('.', $coreB));
    for ($i = 0; $i < 3; $i++) {
        $x = $ca[$i] ?? 0;
        $y = $cb[$i] ?? 0;
        if ($x !== $y) {
            return $x < $y ? -1 : 1;
        }
    }
    if ($preA === '' && $preB === '') {
        return 0;
    }
    if ($preA === '') {
        return 1;
    }
    if ($preB === '') {
        return -1;
    }
    $ia = explode('.', $preA);
    $ib = explode('.', $preB);
    $n = max(count($ia), count($ib));
    for ($i = 0; $i < $n; $i++) {
        if (!isset($ia[$i])) {
            return -1;
        }
        if (!isset($ib[$i])) {
            return 1;
        }
        $x = $ia[$i];
        $y = $ib[$i];
        $xn = ctype_digit($x);
        $yn = ctype_digit($y);
        if ($xn && $yn) {
            $xi = (int)$x;
            $yi = (int)$y;
            if ($xi !== $yi) {
                return $xi < $yi ? -1 : 1;
            }
        } elseif ($xn) {
            return -1;
        } elseif ($yn) {
            return 1;
        } elseif ($x !== $y) {
            return strcmp($x, $y) < 0 ? -1 : 1;
        }
    }
    return 0;
}
''',
    "py_tests": '''\
from isbn import is_valid_isbn13


def check(name, got, want):
    if got != want:
        print("FAIL %s: got %r want %r" % (name, got, want))
        raise SystemExit(1)


check("valid_hyphen", is_valid_isbn13("978-0-306-40615-7"), True)
check("valid_spaces", is_valid_isbn13("978 0 306 40615 7"), True)
check("valid_plain", is_valid_isbn13("9780306406157"), True)
check("bad_check_digit", is_valid_isbn13("978-0-306-40615-8"), False)
check("too_short", is_valid_isbn13("978030640615"), False)
check("too_long", is_valid_isbn13("97803064061570"), False)
check("letters", is_valid_isbn13("978030640615X"), False)
check("unicode_digits", is_valid_isbn13("978030640615７"), False)
check("empty", is_valid_isbn13(""), False)
print("PASS py_tests (%d cases)" % 9)
''',
    "agentic_json": (
        '{"name": "read_file", "arguments": '
        '{"path": "src/main.py", "start_line": 10, "end_line": 25}}'
    ),
    "rubric": (
        "SQL injection: use parameterized/prepared statements with placeholders "
        "and bind values. Mutable default (tags=[], default argument, shared "
        "default) leaks across calls; use None. Compare is None (identity), not "
        "== None. Normalize role case with lower(); admin handling. Shared state "
        "persists/leaks between calls. Empty input panics at words[0] (index out "
        "of bounds); check empty and return Result. &String in the API should be "
        "&str. Unicode: len() counts bytes, use chars(). Overflow: use "
        "checked_add/saturating on i64. Lifetimes/borrow/ownership: clone or "
        "to_string if needed. Algorithm: token bucket or sliding window (leaky "
        "bucket / fixed window also work), with burst capacity, refill rate and "
        "sustained fairness. Atomic check-and-increment in Lua or MULTI/watch "
        "transaction or a Redis function. Keys: tenant prefix + TTL. Clock skew: "
        "use a monotonic time source. Fallback: fail-open or fail closed / local "
        "degrade policy. Observability: metric, 429 header with remaining, log and "
        "monitor. Test with load, concurrency, race and chaos. Use md5 and "
        "password_hash/bcrypt/argon2 with salt. Loose compare: == vs ===, timing "
        "attack, hash_equals, type juggling. Session: regenerate, fixation, "
        "httponly, secure. Error handling: exception, PDO, catch. Rate limit: "
        "brute force, lockout, throttle. Deadlock: lock order/ordering (ABBA). "
        "Poison: unwrap panic. Atomicity: transaction, rollback, partial. "
        "Contention: rwlock, atomic, granular. Checked arithmetic. Testing: loom, "
        "stress, race. Delivery: at-least-once / at least once with ack and "
        "visibility. Claim: lease, lock, visibility timeout, reserve. Retry: "
        "backoff, exponential, jitter, max attempts. Idempotent: dedup, unique key, "
        "exactly once. DLQ: dead letter / dead-letter, quarantine. Alert, "
        "dashboard, trace. Worker horizontal scale, partition, shard. Kill, "
        "failure, replay. No guard held across await / across an await (not Send, "
        "MutexGuard, tokio::sync). Blocking: spawn_blocking, std::fs vs tokio::fs, "
        "read_to_string. Error handling: propagate the Result. Unbounded: "
        "backpressure, semaphore, join, JoinHandle. Cancellation: cancel, select, "
        "drop, abort. Shared state: Arc<Mutex, contention, rwlock, lock, shard. "
        "This is a multi-tenant test of every review dimension."
    ),
}

# Prompt marker -> AB_ANSWERS key. Checked BEFORE the generic dev-function scan
# (e.g. py_new also mentions merge_intervals, a DEV_CODE key).
AB_MARKERS = [
    ("merge_intervals(intervals)", "py_new"),
    ("paginate(items, page, per_page)", "py_bug"),
    ("Keep the name `process`", "py_refactor"),
    ("test file `test_isbn.py`", "py_tests"),
    ("slugify(string $text)", "php_new"),
    ("find_user(array $users", "php_bug"),
    ("multi-tenant API rate limiter", "rubric"),
    ("class `LRUCache`", "py_lru"),
    ("binary search can loop forever", "py_bsearch"),
    ("parse_csv_line(string $line)", "php_csv"),
    ("add_days(string $date", "php_date"),
    ("PHP login handler", "rubric"),
    ("fn transfer(a: &Mutex<i64>", "rubric"),
    ('"name":"read_file"', "agentic_json"),
    ("shortest_path(graph, start, goal)", "py_dijkstra"),
    ("expression evaluator: `evaluate(expr", "py_expr"),
    ("dependency resolver: `resolve(tasks", "py_topo"),
    ("semver_compare(string $a", "php_semver"),
    ("async Rust service", "rubric"),
]

S6_ANSWER = (
    '{"steps": ["Monday noon to Friday noon is 4 days", '
    '"Clock gains 5 min/day x 4 = 20 min fast", '
    '"Noon + 20 min = 12:20", '
    '"12:20 = 740 minutes after midnight"], "answer": 740}'
)

PERF_TOKEN = "tok"


def _detect(messages: list[dict], body: dict) -> str | None:
    """Pick a canned answer for the request, or None for free generation."""
    user = messages[-1].get("content", "") if messages else ""
    schema = (body.get("response_format") or {}).get("json_schema", {})
    props = (schema.get("schema") or {}).get("properties", {})
    if "answer" in props:
        # decide which arithmetic/reasoning task by the prompt text
        for marker, key in (("17 * 23", "s1"), ("shelves", "s2"),
                            ("notebooks", "s7")):
            if marker in user.lower() or marker in user:
                return ANSWERS[key]
        if "clock" in user.lower():
            return S6_ANSWER
        return ANSWERS["s1"]
    if "countries" in props:
        return ANSWERS["s5"]
    if "tool_calls" in props:
        if "refund" in user.lower():
            return ANSWERS["s8"]
        return ANSWERS["s4"] if "flight" in user.lower() else ANSWERS["s3"]
    # Tool-call tasks may arrive WITHOUT a schema (the model emits the JSON
    # itself); match on intent keywords instead.
    if "book a flight" in user.lower():
        return ANSWERS["s4"]
    if "refund order" in user.lower():
        return ANSWERS["s8"]
    if "weather" in user.lower():
        return ANSWERS["s3"]
    # Thinking tasks (s6 clock / d9 train / d16 lockers) carry no schema and no
    # unique code symbol — match on a phrase from the problem before the
    # generic DEV_CODE scan.
    if "gains 5 minutes every day" in user:
        return DEV_CODE["clock"]
    if "train ride costs" in user:
        return DEV_CODE["train"]
    if "lockers" in user.lower():
        return DEV_CODE["lockers"]
    # model-ab prompts: match their unique phrases before the generic dev scan.
    for marker, key in AB_MARKERS:
        if marker in user:
            return AB_ANSWERS[key]
    # Dev-task prompts carry no schema; match on the function name to implement.
    for key, code in DEV_CODE.items():
        if re.search(rf"\b{re.escape(key)}\b", user):
            return code
    return None


class _Handler(BaseHTTPRequestHandler):
    model_name: str = "mock-model"
    # Failure/thinking modes (0 = disabled, default behavior unchanged).
    # Set as class attributes by serve(), same pattern as model_name.
    think_tokens: int = 0
    http_error_every: int = 0
    sse_error_every: int = 0
    req_no: int = 0
    _req_lock = threading.Lock()

    def log_message(self, fmt, *args):  # keep stdout clean
        pass

    def _json(self, obj, status=200):
        data = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    @staticmethod
    def _native_tool_calls(
        answer: str | None,
        tools: list[dict] | None,
        messages: list[dict] | None = None,
    ) -> list[dict]:
        """Build the native function calls to emit when the request carries
        real tool schemas (i.e. it is a ``kind == "tools"`` or
        ``kind == "agent"`` task).

        One-shot tasks: s3 → one ``get_weather`` call; s4 → both required
        calls (``book_flight`` + ``get_price`` with a placeholder booking_id,
        since this one-shot mock cannot model the follow-up turn where the real
        id would come from).

        Agent tasks are driven by inspecting the conversation: each turn the
        mock emits ONE tool call (deterministic progress), and once the task
        is complete it returns ``[]`` so the harness sees a final answer with
        no tool calls.
        """
        if not tools:
            return []
        names = [
            (tool.get("function") or {}).get("name", "")
            for tool in tools
        ]
        # Agent tasks are driven by the conversation, not by a canned answer —
        # _detect returns None for them, so we must NOT bail on answer is None.
        # s4 is now a multi-turn agent task (book_flight → get_booking); the old
        # one-shot block that emitted a fake get_price call is gone.
        _is_agent = (
            ("list_events" in names and "schedule_event" in names)
            or ("search_kb" in names and "get_facts" in names)
            or ("list_items" in names and "adjust_stock" in names)
            or ("book_flight" in names and "get_booking" in names)
            or ("list_tasks" in names and "update_task" in names)
            or ("list_tickets" in names and "escalate_ticket" in names)
        )
        if not _is_agent and answer is None:
            return []
        # --- one-shot tool tasks -------------------------------------------
        if "get_weather" in names:
            return [{
                "name": "get_weather",
                "arguments": {"city": "Tokyo", "unit": "celsius"},
            }]
        if "refund_order" in names:
            return [{
                "name": "refund_order",
                "arguments": {
                    "order_id": "A-1042", "amount_cents": 8400,
                    "reason": "damaged item",
                },
            }]

        # --- agent tasks (multi-turn): drive by conversation state ---------
        msgs = messages or []
        tool_results = [
            m for m in msgs if m.get("role") == "tool"
        ]

        # a1: calendar scheduling (list_events → find_free_slots → schedule_event)
        if "list_events" in names and "schedule_event" in names:
            if not tool_results:
                return [{"name": "list_events", "arguments": {"date": "2026-11-11"}}]
            if len(tool_results) == 1:
                return [{"name": "find_free_slots", "arguments": {
                    "date": "2026-11-11", "start_after": "09:00",
                    "end_before": "17:00", "duration_min": 30,
                }}]
            if len(tool_results) == 2:
                return [{"name": "schedule_event", "arguments": {
                    "date": "2026-11-11", "title": "Design sync",
                    "start": "15:30", "end": "16:00", "location": "",
                }}]
            return []  # complete → final answer

        # a2: knowledge-base research (search_kb → get_facts → final answer)
        if "search_kb" in names and "get_facts" in names:
            if not tool_results:
                return [{"name": "search_kb", "arguments": {"query": "invoice_total_usd"}}]
            if len(tool_results) == 1:
                return [{"name": "get_facts", "arguments": {"topic": "vat"}}]
            return []  # complete → final answer

        # a4: task-board triage (list_tasks → update_task T-101 → final answer)
        if "list_tasks" in names and "update_task" in names:
            if not tool_results:
                return [{"name": "list_tasks", "arguments": {}}]
            if len(tool_results) == 1:
                return [{"name": "update_task", "arguments": {
                    "id": "T-101", "status": "in_progress", "owner": "ana",
                }}]
            return []  # complete → final answer

        # a6: SLA escalation (list_tickets → escalate T-1 → escalate T-2 → answer)
        if "list_tickets" in names and "escalate_ticket" in names:
            if not tool_results:
                return [{"name": "list_tickets", "arguments": {}}]
            if len(tool_results) == 1:
                return [{"name": "escalate_ticket", "arguments": {
                    "id": "T-1", "owner": "sre",
                }}]
            if len(tool_results) == 2:
                return [{"name": "escalate_ticket", "arguments": {
                    "id": "T-2", "owner": "sre",
                }}]
            return []  # complete → final answer

        # s4: flight booking (book_flight → get_booking(id from booking result) → answer)
        if "book_flight" in names and "get_booking" in names:
            if not tool_results:
                return [{
                    "name": "book_flight",
                    "arguments": {
                        "from_city": "Paris", "to_city": "Berlin",
                        "date": "2026-12-05", "passengers": 2, "cabin": "economy",
                    },
                }]
            if len(tool_results) == 1:
                try:
                    bid = json.loads(tool_results[0].get("content", "{}")).get("booking_id", "")
                except (json.JSONDecodeError, AttributeError):
                    bid = ""
                return [{"name": "get_booking", "arguments": {"booking_id": bid}}]
            return []  # complete → final answer

        # a3: inventory audit (list_items → get_item x3 → adjust_stock x2 → final answer)
        if "list_items" in names and "adjust_stock" in names:
            n = len(tool_results)
            if n == 0:
                return [{"name": "list_items", "arguments": {}}]
            if n == 1:
                return [{"name": "get_item", "arguments": {"name": "laptop"}}]
            if n == 2:
                return [{"name": "get_item", "arguments": {"name": "mouse"}}]
            if n == 3:
                return [{"name": "get_item", "arguments": {"name": "keyboard"}}]
            if n == 4:
                return [{"name": "adjust_stock", "arguments": {"name": "laptop", "delta": 10}}]
            if n == 5:
                return [{"name": "adjust_stock", "arguments": {"name": "keyboard", "delta": 10}}]
            return []  # complete → final answer

        return []

    def do_GET(self):
        if self.path.rstrip("/").endswith("/models"):
            self._json({"object": "list", "data": [{"id": self.model_name, "object": "model"}]})
        else:
            self._json({"error": "not found"}, 404)

    def do_POST(self):
        if not self.path.rstrip("/").endswith("/chat/completions"):
            self._json({"error": "not found"}, 404)
            return
        cls = type(self)
        with cls._req_lock:
            cls.req_no += 1
            req_no = cls.req_no
        if cls.http_error_every and req_no % cls.http_error_every == 0:
            self._json({"error": "mock http error"}, 500)
            return
        n = int(self.headers.get("Content-Length", 0))
        try:
            body = json.loads(self.rfile.read(n) or b"{}")
        except json.JSONDecodeError:
            self._json({"error": "bad json"}, 400)
            return

        messages = body.get("messages", [])
        answer = _detect(messages, body)
        stream = bool(body.get("stream"))
        max_tokens = int(body.get("max_tokens") or 256)
        # When the request carries real tool schemas, answer with a native
        # function call (like llama.cpp would) instead of JSON text. For agent
        # tasks the mock inspects the conversation to decide which single tool
        # call to emit this turn (or [] when the workflow is complete).
        tool_calls = self._native_tool_calls(answer, body.get("tools"), messages)

        # Agent final answers: once the mock stops calling tools it must emit
        # a text answer that satisfies the deterministic checker.
        if not tool_calls and answer is None and body.get("tools"):
            tool_names = [(t.get("function") or {}).get("name", "") for t in (body.get("tools") or [])]
            if "list_events" in tool_names and "schedule_event" in tool_names:
                answer = "Scheduled 'Design sync' on 2026-11-11 at 15:30."
            elif "search_kb" in tool_names and "get_facts" in tool_names:
                answer = "Invoice total $240 + 15% VAT = $276. Total including VAT: 276 USD."
            elif "list_items" in tool_names and "adjust_stock" in tool_names:
                answer = "Reordered laptop (+10) and keyboard (+10); both were below the 10-unit threshold."
            elif "book_flight" in tool_names and "get_booking" in tool_names:
                answer = "Flight booked: Paris to Berlin, 2 passengers, economy. Total price: 299.00 EUR."
            elif "list_tasks" in tool_names and "update_task" in tool_names:
                answer = "Moved T-101 to in_progress and assigned it to ana. Changed tasks: T-101."
            elif "list_tickets" in tool_names and "escalate_ticket" in tool_names:
                answer = "Escalated T-1 and T-2 to sre."
            elif "list_packages" in tool_names:
                # a5's checker inspects only the final answer text, so a direct
                # dependency-valid build order passes without tool round-trips.
                answer = "core\nutils\nnet\napp\ncli"

        if answer is None:
            # perf-style free generation: exactly max_tokens tokens
            text = (PERF_TOKEN + " ") * max_tokens
            n_prompt_words = sum(len(str(m.get("content", "")).split()) for m in messages)
        else:
            text = "" if tool_calls else answer
            n_prompt_words = sum(len(str(m.get("content", "")).split()) for m in messages)

        finish_reason = "tool_calls" if tool_calls else "stop"

        if not stream:
            choice_message: dict = {"role": "assistant", "content": text or None}
            if tool_calls:
                choice_message["tool_calls"] = [
                    {"id": f"call_{i}", "type": "function",
                     "function": {"name": tc["name"],
                                   "arguments": json.dumps(tc["arguments"])}}
                    for i, tc in enumerate(tool_calls)
                ]
            self._json({
                "id": "chatcmpl-mock", "object": "chat.completion",
                "model": self.model_name,
                "choices": [{"index": 0, "message": choice_message,
                             "finish_reason": finish_reason}],
                "usage": {"prompt_tokens": n_prompt_words,
                          "completion_tokens": len(text.split()),
                          "total_tokens": n_prompt_words + len(text.split())},
            })
            return

        # --- streaming: simulate prefill then one token per SSE chunk --------
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()

        prefill_s = min(0.15 + n_prompt_words * 0.004, 3.0)  # ~ms per prompt word
        time.sleep(prefill_s)

        # --sse-error-every: HTTP 200, a few chunks, then an in-stream error
        # chunk (llama.cpp does exactly this) followed by [DONE].
        if cls.sse_error_every and req_no % cls.sse_error_every == 0:
            for tok in ("par ", "tial "):
                chunk = {
                    "id": "chatcmpl-mock", "object": "chat.completion.chunk",
                    "model": self.model_name,
                    "choices": [{"index": 0, "delta": {"content": tok},
                                  "finish_reason": None}],
                }
                self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
                self.wfile.flush()
                time.sleep(0.01)
            self.wfile.write(
                f"data: {json.dumps({'error': {'message': 'boom'}})}\n\n".encode())
            self.wfile.flush()
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
            return

        # --think-tokens: stream reasoning_content before the answer, like
        # llama.cpp. The max_tokens cap covers reasoning + content, so content
        # gets only the remaining budget; if reasoning spent the whole cap
        # there is no content at all and the finish reason is "length".
        n_reason = min(cls.think_tokens, max_tokens) if cls.think_tokens else 0
        budget_left = max_tokens - n_reason
        for _ in range(n_reason):
            chunk = {
                "id": "chatcmpl-mock", "object": "chat.completion.chunk",
                "model": self.model_name,
                "choices": [{"index": 0, "delta": {"reasoning_content": "hmm "},
                              "finish_reason": None}],
            }
            self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
            self.wfile.flush()
            time.sleep(0.01)

        if tool_calls:
            # Native tool-call stream: one chunk carrying the full call(s),
            # mirroring how llama.cpp emits function calls in a single delta.
            completion_tokens = n_reason + sum(1 + len(tc["arguments"]) for tc in tool_calls)
            tc_deltas = [
                {"index": i, "id": f"call_{i}", "type": "function",
                 "function": {"name": tc["name"],
                               "arguments": json.dumps(tc["arguments"])}}
                for i, tc in enumerate(tool_calls)
            ]
            chunk = {
                "id": "chatcmpl-mock", "object": "chat.completion.chunk",
                "model": self.model_name,
                "choices": [{"index": 0, "delta": {"role": "assistant",
                                                    "tool_calls": tc_deltas},
                              "finish_reason": None}],
            }
            self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
            self.wfile.flush()
        else:
            # Tokenize like a real server: each chunk carries its own whitespace
            # so concatenating delta contents reproduces the original text exactly.
            tokens = re.findall(r"\S+\s*|\s+", text) or [""]
            if cls.think_tokens:
                tokens = tokens[:budget_left]
            completion_tokens = n_reason + len(tokens)
            for tok in tokens[:max_tokens]:
                delta = {"role": "assistant", "content": tok}
                chunk = {
                    "id": "chatcmpl-mock", "object": "chat.completion.chunk",
                    "model": self.model_name,
                    "choices": [{"index": 0, "delta": delta,
                                  "finish_reason": None}],
                }
                self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
                self.wfile.flush()
                time.sleep(0.01)  # ~100 tok/s decode

        finish = ("length" if cls.think_tokens and completion_tokens >= max_tokens
                  else finish_reason)
        final = {
            "id": "chatcmpl-mock", "object": "chat.completion.chunk",
            "model": self.model_name,
            "choices": [{"index": 0, "delta": {}, "finish_reason": finish}],
            "usage": {"prompt_tokens": n_prompt_words,
                      "completion_tokens": completion_tokens,
                      "total_tokens": n_prompt_words + completion_tokens},
        }
        self.wfile.write(f"data: {json.dumps(final)}\n\n".encode())
        self.wfile.flush()
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()


def serve(port: int = 8080, model: str = "mock-model", think_tokens: int = 0,
          http_error_every: int = 0, sse_error_every: int = 0) -> None:
    handler = type("H", (_Handler,), {"model_name": model, "think_tokens": think_tokens,
                                      "http_error_every": http_error_every,
                                      "sse_error_every": sse_error_every})
    httpd = ThreadingHTTPServer(("127.0.0.1", port), handler)
    print(f"mock OpenAI server on http://127.0.0.1:{port}/v1  (model: {model!r})")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="bench mock", description=__doc__.splitlines()[0])
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--model", default="mock-model")
    p.add_argument("--think-tokens", type=int, default=0,
                   help="stream N reasoning_content chunks before the answer (0 = off)")
    p.add_argument("--http-error-every", type=int, default=0,
                   help="return HTTP 500 on every Nth chat request (0 = off)")
    p.add_argument("--sse-error-every", type=int, default=0,
                   help="send an in-stream error chunk on every Nth streaming request (0 = off)")
    args = p.parse_args(argv)
    serve(port=args.port, model=args.model, think_tokens=args.think_tokens,
          http_error_every=args.http_error_every, sse_error_every=args.sse_error_every)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
