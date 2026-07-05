"""Safety tests that enforce hard constraints via AST / code scanning.

These tests verify that provider code never sends arbitrary text to tmux,
never makes HTTP requests to provider domains, and never touches credential files.
"""

from __future__ import annotations

import ast
import os
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
PROVIDERS_DIR = REPO_ROOT / "ai_quota" / "providers"
PACKAGE_DIR = REPO_ROOT / "ai_quota"

# Allowlists mirrored from base.py (kept as a deliberate duplicate so any widening of
# the allowlist must be acknowledged here too).
ALLOWED_SLASH_COMMANDS = frozenset({"/status", "/stats", "/stats model", "/usage"})
ALLOWED_NAV_KEYS = frozenset({"Enter", "Right", "Left", "Up", "Down", "Tab", "Escape", "BSpace"})
ALL_ALLOWED = ALLOWED_SLASH_COMMANDS | ALLOWED_NAV_KEYS


def _python_files(directory: Path) -> list[Path]:
    """Collect all .py files under *directory*."""
    return sorted(directory.rglob("*.py"))


# ── Test 1: providers only send allowed text ────────────────────────


class _SendCallVisitor(ast.NodeVisitor):
    """AST visitor that collects all send_text() and send_key() call arguments."""

    def __init__(self, filepath: Path) -> None:
        self.filepath = filepath
        self.violations: list[str] = []

    def visit_Call(self, node: ast.Call) -> None:  # noqa: N802
        func = node.func
        method_name: str | None = None

        if isinstance(func, ast.Attribute) and func.attr in ("send_text", "send_key"):
            method_name = func.attr
        elif isinstance(func, ast.Name) and func.id in ("send_text", "send_key"):
            method_name = func.id

        if method_name is not None:
            for arg in node.args:
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                    if arg.value not in ALL_ALLOWED:
                        self.violations.append(
                            f"{self.filepath}:{node.lineno}: {method_name}({arg.value!r}) not in allowlist"
                        )
                elif isinstance(arg, ast.JoinedStr):
                    # f-string arguments are always suspect.
                    self.violations.append(f"{self.filepath}:{node.lineno}: {method_name}() uses f-string argument")
                # Variables that reference an allowlisted constant are OK;
                # we only flag string literals that fail the check.

        self.generic_visit(node)


def test_providers_only_send_allowed_text() -> None:
    """All send_text / send_key calls in providers must use whitelisted literals."""
    violations: list[str] = []
    for pyfile in _python_files(PROVIDERS_DIR):
        source = pyfile.read_text()
        tree = ast.parse(source, filename=str(pyfile))
        visitor = _SendCallVisitor(pyfile)
        visitor.visit(tree)
        violations.extend(visitor.violations)

    assert violations == [], "Found non-whitelisted send_text/send_key calls:\n" + "\n".join(violations)


# ── Test 2: no HTTP calls to provider domains ───────────────────────


BANNED_DOMAIN_STRINGS = [
    "chatgpt.com",
    "openai.com",
    "claude.ai",
    "anthropic.com",
    "gemini.google.com",
    "google.com/generativelanguage",
]

BANNED_HTTP_CALLS = [
    "requests.get",
    "requests.post",
    "httpx",
    "urlopen",
]

BANNED_BROWSER_AUTOMATION = [
    "playwright",
    "selenium",
]

ALL_BANNED = BANNED_DOMAIN_STRINGS + BANNED_HTTP_CALLS + BANNED_BROWSER_AUTOMATION

# Deliberate, narrowly-scoped exemptions (2026-07-05): claude.py's primary
# quota source is the read-only OAuth usage endpoint (GET, consumes no
# quota). ONLY claude.py may reference the anthropic.com domain and urlopen;
# test_claude_only_uses_readonly_usage_endpoint below pins the exact URL.
HTTP_EXEMPTIONS: dict[str, frozenset[str]] = {
    "ai_quota/providers/claude.py": frozenset({"anthropic.com", "urlopen"}),
}


def _is_comment_line(line: str) -> bool:
    """Return True if the line is a Python comment (ignoring leading whitespace)."""
    return line.lstrip().startswith("#")


def test_no_http_to_provider_domains() -> None:
    """No Python file in ai_quota/ may reference provider domains or HTTP
    libraries, except the explicitly exempted read-only API source files."""
    violations: list[str] = []
    for pyfile in _python_files(PACKAGE_DIR):
        rel = str(pyfile.relative_to(REPO_ROOT))
        exempt = HTTP_EXEMPTIONS.get(rel, frozenset())
        lines = pyfile.read_text().splitlines()
        for lineno, line in enumerate(lines, start=1):
            if _is_comment_line(line):
                continue
            for banned in ALL_BANNED:
                if banned in line and banned not in exempt:
                    violations.append(f"{rel}:{lineno}: contains {banned!r}")

    assert violations == [], "Found banned HTTP/domain references:\n" + "\n".join(violations)


def test_claude_only_uses_readonly_usage_endpoint() -> None:
    """Every anthropic.com reference in claude.py must be the read-only OAuth
    usage endpoint — no other API paths may sneak in."""
    claude_py = PROVIDERS_DIR / "claude.py"
    for lineno, line in enumerate(claude_py.read_text().splitlines(), start=1):
        if _is_comment_line(line):
            continue
        if "anthropic.com" in line:
            assert "api.anthropic.com/api/oauth/usage" in line, (
                f"claude.py:{lineno}: anthropic.com reference is not the "
                f"read-only usage endpoint"
            )


# ── Test 3: no credential file access ───────────────────────────────


BANNED_CREDENTIAL_PATTERNS = [
    ".credentials.json",
    "auth.json",
    "oauth_creds.json",
    "credentials.json",
    "client_secret",
    "token.json",
]

# Deliberate exemption (2026-07-05): claude.py reads (read-only) the Bearer
# token Claude Code maintains in .credentials.json to call the usage
# endpoint. The token must never appear in logs or error messages; claude.py
# constructs all SourceError messages from status codes / field names only.
CREDENTIAL_EXEMPTIONS: dict[str, frozenset[str]] = {
    "ai_quota/providers/claude.py": frozenset({".credentials.json", "credentials.json"}),
}


def test_no_credential_file_access() -> None:
    """No Python file in ai_quota/ may access credential files, except the
    explicitly exempted read-only token loads."""
    violations: list[str] = []
    for pyfile in _python_files(PACKAGE_DIR):
        # Skip test files themselves.
        rel = pyfile.relative_to(REPO_ROOT)
        if str(rel).startswith("tests"):
            continue
        exempt = CREDENTIAL_EXEMPTIONS.get(str(rel), frozenset())
        lines = pyfile.read_text().splitlines()
        for lineno, line in enumerate(lines, start=1):
            if _is_comment_line(line):
                continue
            for pattern in BANNED_CREDENTIAL_PATTERNS:
                if pattern in line and pattern not in exempt:
                    violations.append(f"{rel}:{lineno}: contains credential pattern {pattern!r}")

    assert violations == [], "Found credential file references:\n" + "\n".join(violations)
