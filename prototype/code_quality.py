"""Quality check for one method the prototype just generated.

Same tools and rulesets as the thesis pipeline in ``shared.quality_metrics``:
PMD cyclomatic and cognitive complexity, the four Checkstyle structural
rules, SpotBugs bug patterns on the target method, and an in-JVM median
runtime. The interactive runtime sample is shorter than the batch protocol
(5 processes, 200 loops, 20 warmup) so Pipeline Monitor stays usable.
"""

from __future__ import annotations

import re
import tempfile
from pathlib import Path

from shared.cleaner import clean_java_completion
from shared.compiler import compile_problem_source, run_problem_class
from shared.quality_metrics import (
    CHECKSTYLE_VERSION,
    PMD_VERSION,
    SPOTBUGS_VERSION,
    _empty_row,
    _fill_runtime,
    _fill_spotbugs,
    _run_checkstyle,
    _run_pmd,
    cleanup_problem_artifacts,
    locate_tools,
    method_line_span,
    parse_checkstyle_report,
    parse_pmd_report,
    target_method_name,
)

# Shorter than the thesis batch so one click on Pipeline Monitor finishes
# while the page is still showing the live trace.
INTERACTIVE_REPEATS = 1
INTERACTIVE_LOOPS = 40
INTERACTIVE_WARMUP = 8
INTERACTIVE_TIMEOUT = 30

_PRIMING_RE = re.compile(r"public\s+static\s*$")
_SMOKE_FAILURE = "Lỗi thực thi"

# Mỗi mục hiện trên Pipeline Monitor ngay khi công cụ của mục đó trả về.
QUALITY_ITEMS = (
    "functional",
    "cyclomatic",
    "cognitive",
    "checkstyle",
    "spotbugs",
    "runtime",
)


def explain_method_complexity(source: str, method_name: str | None) -> dict:
    """Các dòng trong method làm tăng cyclomatic và cognitive.

    PMD chỉ trả một số cho cả method. Hàm này chỉ ra từng ``if`` / vòng lặp /
    ``catch`` / toán tử logic để người dùng thấy dòng nào trong mã vừa sinh
    cộng vào điểm đó. Điểm cognitive của một method thẳng là 0; cyclomatic
    luôn bắt đầu từ 1 cho chính method.
    """
    span = method_line_span(source, method_name) if method_name else None
    if span is None:
        return {"cyclomatic": [], "cognitive": []}
    start, end = span
    lines = source.splitlines()
    chunk = "\n".join(lines[start - 1:end])
    walker = _FlowWalker(list(_lex(chunk, start)), lines)
    walker.parse_method()
    return {"cyclomatic": walker.cyclo, "cognitive": walker.cog}


def stitch_generated_source(prefix: str, completion: str) -> str:
    """Join the enhanced prompt and the completion into one class, no test main.

    Natural-language prompts end on the priming seed ``public static`` and the
    model continues the signature on the next chunk. Those two pieces belong
    on one line so the target-method regex can see the declaration.
    """
    cleaned = clean_java_completion(completion or "")
    prefix_stripped = (prefix or "").rstrip()
    if _PRIMING_RE.search(prefix_stripped):
        body = prefix_stripped + " " + cleaned.lstrip()
    else:
        body = prefix_stripped + "\n" + cleaned
    deficit = body.count("{") - body.count("}")
    if deficit > 0:
        body += "\n" + ("}\n" * deficit)
    return body


def _lex(text: str, base_line: int):
    """Token thô: bỏ comment và chuỗi, giữ từ khóa, ``{ } ( )``, ``&& || ?``."""
    i = 0
    line = base_line
    n = len(text)
    while i < n:
        ch = text[i]
        if ch == "\n":
            line += 1
            i += 1
            continue
        if ch.isspace():
            i += 1
            continue
        if ch == "/" and i + 1 < n and text[i + 1] == "/":
            while i < n and text[i] != "\n":
                i += 1
            continue
        if ch == "/" and i + 1 < n and text[i + 1] == "*":
            i += 2
            while i + 1 < n and not (text[i] == "*" and text[i + 1] == "/"):
                if text[i] == "\n":
                    line += 1
                i += 1
            i = min(n, i + 2)
            continue
        if ch in "\"'":
            quote = ch
            i += 1
            while i < n and text[i] != quote:
                if text[i] == "\\":
                    i += 2
                    continue
                if text[i] == "\n":
                    line += 1
                i += 1
            i = min(n, i + 1)
            continue
        if ch.isalpha() or ch in "_$":
            j = i + 1
            while j < n and (text[j].isalnum() or text[j] in "_$"):
                j += 1
            yield ("word", line, text[i:j])
            i = j
            continue
        if text.startswith("&&", i) or text.startswith("||", i):
            yield ("op", line, text[i:i + 2])
            i += 2
            continue
        if ch in "{}()?;":
            yield ("sym", line, ch)
            i += 1
            continue
        i += 1


class _FlowWalker:
    def __init__(self, tokens: list, lines: list[str]):
        self.tokens = tokens
        self.lines = lines
        self.i = 0
        self.cyclo: list[dict] = []
        self.cog: list[dict] = []

    def peek(self):
        if self.i >= len(self.tokens):
            return None
        return self.tokens[self.i]

    def _line(self, line: int) -> str:
        if line < 1 or line > len(self.lines):
            return ""
        return self.lines[line - 1].strip()[:180]

    def _add(self, bucket: list, line: int, points: int, reason: str) -> None:
        bucket.append({
            "line": line,
            "points": points,
            "reason": reason,
            "code": self._line(line),
        })

    def parse_method(self) -> None:
        while self.peek() and self.peek()[2] != "{":
            self.i += 1
        if not self.peek():
            return
        self.i += 1
        while self.peek() and self.peek()[2] != "}":
            self._statement(0)

    def _statement(self, nesting: int) -> None:
        tok = self.peek()
        if tok is None or tok[2] == "}":
            return
        _kind, line, text = tok
        if text == "{":
            self.i += 1
            while self.peek() and self.peek()[2] != "}":
                self._statement(nesting)
            if self.peek() and self.peek()[2] == "}":
                self.i += 1
            return
        if text == "if":
            self.i += 1
            self._add(self.cyclo, line, 1, "if")
            self._add(self.cog, line, 1 + nesting, "if")
            self._parens(nesting)
            self._statement(nesting + 1)
            if self.peek() and self.peek()[2] == "else":
                else_line = self.peek()[1]
                self.i += 1
                if self.peek() and self.peek()[2] == "if":
                    self._statement(nesting)
                else:
                    self._add(self.cog, else_line, 1 + nesting, "else")
                    self._statement(nesting + 1)
            return
        if text in ("for", "while"):
            self.i += 1
            self._add(self.cyclo, line, 1, text)
            self._add(self.cog, line, 1 + nesting, text)
            self._parens(nesting)
            self._statement(nesting + 1)
            return
        if text == "do":
            self.i += 1
            self._add(self.cyclo, line, 1, "do")
            self._add(self.cog, line, 1 + nesting, "do")
            self._statement(nesting + 1)
            if self.peek() and self.peek()[2] == "while":
                self.i += 1
                self._parens(nesting)
            if self.peek() and self.peek()[2] == ";":
                self.i += 1
            return
        if text == "switch":
            self.i += 1
            self._add(self.cog, line, 1 + nesting, "switch")
            self._parens(nesting)
            if self.peek() and self.peek()[2] == "{":
                self.i += 1
                while self.peek() and self.peek()[2] != "}":
                    word = self.peek()[2]
                    if word in ("case", "default"):
                        self._add(self.cyclo, self.peek()[1], 1, word)
                        self.i += 1
                        continue
                    self._statement(nesting + 1)
                if self.peek() and self.peek()[2] == "}":
                    self.i += 1
            return
        if text == "try":
            self.i += 1
            self._statement(nesting)
            while self.peek() and self.peek()[2] in ("catch", "finally"):
                word = self.peek()[2]
                catch_line = self.peek()[1]
                self.i += 1
                if word == "catch":
                    self._add(self.cyclo, catch_line, 1, "catch")
                    self._add(self.cog, catch_line, 1 + nesting, "catch")
                    self._parens(nesting)
                    self._statement(nesting + 1)
                else:
                    self._statement(nesting)
            return
        self._simple(nesting)

    def _parens(self, nesting: int) -> None:
        tok = self.peek()
        if not tok or tok[2] != "(":
            return
        self.i += 1
        depth = 1
        saw_boolean = False
        while self.peek() and depth > 0:
            _kind, line, text = self.peek()
            self.i += 1
            if text == "(":
                depth += 1
            elif text == ")":
                depth -= 1
            elif text in ("&&", "||") and depth >= 1:
                self._add(self.cyclo, line, 1, text)
                if not saw_boolean:
                    self._add(self.cog, line, 1, "&& / ||")
                    saw_boolean = True
            elif text == "?" and depth >= 1:
                self._add(self.cyclo, line, 1, "ternary")
                self._add(self.cog, line, 1 + nesting, "ternary")

    def _simple(self, nesting: int) -> None:
        """Câu lệnh thường, dừng ở dấu ``;``. Vẫn đếm ``?`` và ``&&`` / ``||``."""
        depth = 0
        saw_boolean = False
        while self.peek():
            _kind, line, text = self.peek()
            if text == ";" and depth == 0:
                self.i += 1
                return
            if text == "{":
                self._statement(nesting)
                continue
            self.i += 1
            if text == "(":
                depth += 1
            elif text == ")" and depth > 0:
                depth -= 1
            elif text in ("&&", "||") and depth == 0:
                self._add(self.cyclo, line, 1, text)
                if not saw_boolean:
                    self._add(self.cog, line, 1, "&& / ||")
                    saw_boolean = True
            elif text == "?" and depth == 0:
                self._add(self.cyclo, line, 1, "ternary")
                self._add(self.cog, line, 1 + nesting, "ternary")
            elif text in ("if", "for", "while", "do", "switch", "try"):
                self.i -= 1
                self._statement(nesting)
                return


def pending_quality_report() -> dict:
    """Shell the UI shows while each tool is still running."""
    return _public_report(
        _empty_row("prototype", "CHECKING"),
        pending=list(QUALITY_ITEMS),
    )


def assess_generated_code(prefix: str, completion: str, runnable_source: str, jar_path: str) -> dict:
    """Score one generated method. Never raises; failures land in ``status`` / ``error``."""
    last = pending_quality_report()
    for report in iter_quality_reports(prefix, completion, runnable_source, jar_path):
        last = report
    return last


def iter_quality_reports(prefix: str, completion: str, runnable_source: str, jar_path: str):
    """Yield a report after each tool finishes. ``pending`` lists rows still running."""
    static_source = stitch_generated_source(prefix, completion)
    try:
        tools = locate_tools()
    except FileNotFoundError as exc:
        yield _public_report(_empty_row("prototype", "TOOLS_MISSING"), error=str(exc), pending=[])
        return

    method = target_method_name(static_source)
    span = method_line_span(static_source, method) if method else None
    row = _empty_row("prototype", "CHECKING")
    row["target_method"] = method
    pending = list(QUALITY_ITEMS)

    try:
        with tempfile.TemporaryDirectory(prefix="quality_ui_") as tmp:
            working = Path(tmp)
            java_path = working / "Problem.java"
            java_path.write_text(static_source, encoding="utf-8")
            flow = explain_method_complexity(static_source, method)
            row["cyclomatic_details"] = flow["cyclomatic"]
            row["cognitive_details"] = flow["cognitive"]

            _apply_pmd(row, java_path, tools, method)
            pending = _drop(pending, "cyclomatic", "cognitive")
            yield _public_report(row, pending=pending)

            _apply_checkstyle(row, java_path, tools, span)
            pending = _drop(pending, "checkstyle")
            yield _public_report(row, pending=pending)

            compile_status, compile_err = compile_problem_source(runnable_source, jar_path, working)
            if compile_status != "OK":
                row["status"] = compile_status
                row["error"] = (compile_err or "")[:500]
                pending = _drop(pending, "functional", "spotbugs", "runtime")
                yield _public_report(row, pending=pending)
                return

            _fill_spotbugs(row, tools, jar_path, working, method)
            pending = _drop(pending, "spotbugs")
            yield _public_report(row, pending=pending)

            run_status, stdout, run_err = run_problem_class(
                jar_path, working, timeout=10, enable_assertions=False
            )
            if run_status == "PASSED" and _SMOKE_FAILURE in (stdout or ""):
                run_status = "FAILED"
                run_err = stdout
            row["status"] = run_status
            pending = _drop(pending, "functional")
            if run_status != "PASSED":
                row["error"] = (run_err or stdout or "")[:500]
                pending = _drop(pending, "runtime")
                yield _public_report(row, pending=pending)
                return

            yield _public_report(row, pending=pending)
            _fill_runtime(
                row,
                runnable_source,
                jar_path,
                working,
                tools_repeats=INTERACTIVE_REPEATS,
                loops=INTERACTIVE_LOOPS,
                warmup=INTERACTIVE_WARMUP,
                timing_timeout=INTERACTIVE_TIMEOUT,
            )
            cleanup_problem_artifacts(working)
            pending = _drop(pending, "runtime")
            yield _public_report(row, pending=pending)
    except Exception as exc:
        row["status"] = "ERROR"
        row["error"] = f"{type(exc).__name__}: {exc}"
        yield _public_report(row, pending=[])


def _apply_pmd(row: dict, java_path: Path, tools: dict, method: str | None) -> None:
    pmd_text, pmd_err = _run_pmd(java_path, tools)
    if pmd_err:
        row["pmd_error"] = pmd_err
    by_name = {item["method"]: item for item in parse_pmd_report(pmd_text)}
    if method and method in by_name:
        item = by_name[method]
        row["cyclomatic"] = item["cyclomatic"]
        row["cognitive"] = item["cognitive"]
        row["cyclomatic_line"] = item.get("line")
        row["cognitive_line"] = item.get("cognitive_line")
    row["helpers"] = [item for name, item in by_name.items() if name != method]


def _apply_checkstyle(row: dict, java_path: Path, tools: dict, span) -> None:
    check_text, check_err = _run_checkstyle(java_path, tools)
    if check_err:
        row["checkstyle_error"] = check_err
        row["checkstyle_warnings"] = None
        row["checkstyle_details"] = []
        return
    warnings = parse_checkstyle_report(check_text, span)
    row["checkstyle_warnings"] = len(warnings)
    row["checkstyle_details"] = warnings[:30]


def _drop(pending: list[str], *keys: str) -> list[str]:
    skip = set(keys)
    return [item for item in pending if item not in skip]


def _public_report(row: dict, error: str | None = None, pending: list[str] | None = None) -> dict:
    cyclo = row.get("cyclomatic")
    checks = row.get("checkstyle_details") or []
    bugs = row.get("spotbugs_details") or []
    helpers = row.get("helper_spotbugs") or []
    return {
        "status": row.get("status"),
        "target_method": row.get("target_method"),
        "cyclomatic": cyclo,
        "cyclomatic_line": row.get("cyclomatic_line"),
        "cyclomatic_above_10": None if cyclo is None else bool(cyclo > 10),
        "cyclomatic_details": (row.get("cyclomatic_details") or [])[:40],
        "cognitive": row.get("cognitive"),
        "cognitive_line": row.get("cognitive_line"),
        "cognitive_details": (row.get("cognitive_details") or [])[:40],
        "checkstyle_warnings": row.get("checkstyle_warnings"),
        "checkstyle_details": checks[:30],
        "spotbugs_warnings": row.get("spotbugs_warnings"),
        "spotbugs_details": bugs[:30],
        "helper_spotbugs": len(helpers),
        "helper_spotbugs_details": helpers[:8],
        "runtime_ns": row.get("runtime_ns"),
        "runtime_protocol": {
            "repeats": INTERACTIVE_REPEATS,
            "loops": INTERACTIVE_LOOPS,
            "warmup": INTERACTIVE_WARMUP,
        },
        "tools": {
            "pmd": PMD_VERSION,
            "checkstyle": CHECKSTYLE_VERSION,
            "spotbugs": SPOTBUGS_VERSION,
        },
        "error": error if error is not None else row.get("error"),
        "pmd_error": row.get("pmd_error"),
        "checkstyle_error": row.get("checkstyle_error"),
        "spotbugs_error": row.get("spotbugs_error"),
        "runtime_error": row.get("runtime_error"),
        "pending": list(pending or []),
    }
