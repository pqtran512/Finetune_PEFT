import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from prototype.code_quality import (
    assess_generated_code,
    explain_method_complexity,
    iter_quality_reports,
    stitch_generated_source,
)
from shared.quality_metrics import target_method_name


NL_PREFIX = """import java.util.*;
public class Problem {
    /**
     * Check whether n is prime.
     */
    public static """

NL_COMPLETION = """boolean isPrime(int n) {
        if (n <= 1) return false;
        for (int i = 2; i * i <= n; i++) {
            if (n % i == 0) return false;
        }
        return true;
    }
}
"""


def test_stitch_joins_natural_language_priming_onto_one_line():
    source = stitch_generated_source(NL_PREFIX, NL_COMPLETION)
    assert "public static boolean isPrime(int n)" in source
    assert source.count("{") == source.count("}")
    assert "void main" not in source
    assert target_method_name(source) == "isPrime"


def test_stitch_keeps_a_finished_signature_on_its_own_line():
    prefix = """public class Problem {
    public static int add(int a, int b) {
"""
    completion = """
        return a + b;
    }
}
"""
    source = stitch_generated_source(prefix, completion)
    assert "public static int add(int a, int b)" in source
    assert source.count("{") == source.count("}")
    assert target_method_name(source) == "add"


def test_cognitive_score_points_at_the_generated_lines():
    source = stitch_generated_source(NL_PREFIX, NL_COMPLETION)
    flow = explain_method_complexity(source, "isPrime")
    reasons = [item["reason"] for item in flow["cognitive"]]
    assert reasons == ["if", "for", "if"]
    assert sum(item["points"] for item in flow["cognitive"]) == 4
    assert flow["cognitive"][0]["code"].startswith("if (n <= 1)")
    assert "for (int i = 2;" in flow["cognitive"][1]["code"]
    assert flow["cognitive"][2]["points"] == 2
    assert "if (n % i == 0)" in flow["cognitive"][2]["code"]
    assert 1 + sum(item["points"] for item in flow["cyclomatic"]) == 4


def test_boolean_chain_is_one_cognitive_hit_and_one_path_each():
    source = """public class Problem {
    public static boolean right(int a, int b, int c) {
        return a == b || b == c || a == c;
    }
}
"""
    flow = explain_method_complexity(source, "right")
    assert [item["reason"] for item in flow["cognitive"]] == ["&& / ||"]
    assert sum(item["points"] for item in flow["cognitive"]) == 1
    assert [item["reason"] for item in flow["cyclomatic"]] == ["||", "||"]


def test_assess_reports_missing_tools(monkeypatch):
    monkeypatch.setattr(
        "prototype.code_quality.locate_tools",
        lambda: (_ for _ in ()).throw(FileNotFoundError("missing pmd")),
    )
    report = assess_generated_code(NL_PREFIX, NL_COMPLETION, "public class Problem {}", jar_path="missing.jar")
    assert report["status"] == "TOOLS_MISSING"
    assert "missing pmd" in report["error"]
    assert report["cyclomatic"] is None
    assert report["runtime_ns"] is None
    assert report["tools"]["pmd"] == "7.28.0"
    assert report["pending"] == []


def test_iter_emits_each_finished_item(monkeypatch):
    monkeypatch.setattr("prototype.code_quality.locate_tools", lambda: {})
    monkeypatch.setattr(
        "prototype.code_quality._apply_pmd",
        lambda row, *_args, **_kwargs: row.update(cyclomatic=3, cognitive=2),
    )
    monkeypatch.setattr(
        "prototype.code_quality._apply_checkstyle",
        lambda row, *_args, **_kwargs: row.update(checkstyle_warnings=1, checkstyle_details=[]),
    )
    monkeypatch.setattr("prototype.code_quality.compile_problem_source", lambda *_args, **_kwargs: ("OK", ""))
    monkeypatch.setattr(
        "prototype.code_quality._fill_spotbugs",
        lambda row, *_args, **_kwargs: row.update(spotbugs_warnings=0, spotbugs_details=[], helper_spotbugs=[]),
    )
    monkeypatch.setattr("prototype.code_quality.run_problem_class", lambda *_args, **_kwargs: ("PASSED", "ok", ""))
    monkeypatch.setattr(
        "prototype.code_quality._fill_runtime",
        lambda row, *_args, **_kwargs: row.__setitem__("runtime_ns", 1000),
    )
    monkeypatch.setattr("prototype.code_quality.cleanup_problem_artifacts", lambda *_args, **_kwargs: None)

    reports = list(iter_quality_reports(NL_PREFIX, NL_COMPLETION, "public class Problem {}", "missing.jar"))
    assert len(reports) >= 4
    assert "cyclomatic" not in reports[0]["pending"]
    assert reports[0]["cyclomatic"] == 3
    assert "checkstyle" in reports[0]["pending"]
    assert "checkstyle" not in reports[1]["pending"]
    assert reports[1]["checkstyle_warnings"] == 1
    assert reports[-1]["pending"] == []
    assert reports[-1]["status"] == "PASSED"
    assert reports[-1]["runtime_ns"] == 1000
    assert "spotbugs" not in reports[-1]["pending"]
