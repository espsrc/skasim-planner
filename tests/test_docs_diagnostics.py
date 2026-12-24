"""docs/user/diagnostics.md explains every check the planner can show."""

import ast
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CODE = re.compile(r"[a-z][a-z0-9]*(?:_[a-z0-9]+)+")


def _codes(call: ast.Call) -> list[str]:
    """The check codes in a call that makes a check: ``code=...``, or the first text argument
    that looks like one (either of two for ``"a" if ... else "b"``)."""
    arguments = [kw.value for kw in call.keywords if kw.arg == "code"] or call.args
    for argument in arguments:
        branches = (
            [argument.body, argument.orelse] if isinstance(argument, ast.IfExp) else [argument]
        )
        texts = [b.value for b in branches if isinstance(b, ast.Constant)]
        if texts and all(isinstance(t, str) and CODE.fullmatch(t) for t in texts):
            return texts
    return []


def test_every_check_is_documented():
    makers = {"add", "_check", "_diagnostic", "DiagnosticCheck"}
    codes = set()
    for path in (REPO / "src" / "skasim_planner").rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Call):
                name = getattr(node.func, "id", getattr(node.func, "attr", None))
                if name in makers:
                    codes.update(_codes(node))
    assert len(codes) > 75
    page = (REPO / "docs" / "user" / "diagnostics.md").read_text()
    assert sorted(code for code in codes if f"`{code}`" not in page) == []
