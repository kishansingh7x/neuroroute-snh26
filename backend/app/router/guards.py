"""Stage A deterministic guards (<2 ms): MIME inspection, regex, and safe AST math detection."""

from __future__ import annotations

import ast
import re
import time
from dataclasses import dataclass

from backend.app.schemas import MediaAttachment


_MATH_KEYWORDS_RE = re.compile(
    r"\b(solve|derivative|integral|integrate|factor|determinant|eigenvalue|eigenvalues|"
    r"simplify|expand|limit|binomial|gcd|lcm|inverse|partial\s+fraction|dot\s+product|"
    r"variance|modulo|taylor\s+series|roots\s+of|sqrt)\b",
    re.IGNORECASE,
)
# An arithmetic/algebraic operator between operands that are numbers, single-letter variables or
# brackets. Hyphenated words ("Cobalt-TX", "Solara-9") and prose do not match.
_OPERAND_L = r"(?:\d|(?<![A-Za-z])[a-z](?![A-Za-z])|[\)\]])"
_OPERAND_R = r"(?:\d|(?<![A-Za-z])[a-z](?![A-Za-z])|[\(\[])"
_EQUATION_RE = re.compile(rf"{_OPERAND_L}\s*(?:\*\*|[\+\-\*/\^=<>]|<=|>=)\s*{_OPERAND_R}")
_MATRIX_RE = re.compile(r"\[\s*\[[^\]]+\]\s*(?:,\s*\[[^\]]+\]\s*)+\]")
# Code-execution attempts look like code (dunder names, calls, module attributes), not English words:
# "When does the library open?" or "How do I compile C?" must not be rejected.
_UNSAFE_CODE_RE = re.compile(
    r"(__\w+__|\b(?:exec|eval|compile|open|getattr|setattr|globals|locals)\s*\(|\bos\.(?:system|popen)|\bsubprocess\.)"
)
_TRIVIAL_GREETING_RE = re.compile(r"^\s*(hi|hello|hey|thanks|thank you|ping|health)\s*[!?.]*\s*$", re.IGNORECASE)

_ALLOWED_AST_NODES = (
    ast.Expression,
    ast.BinOp,
    ast.UnaryOp,
    ast.Constant,
    ast.Name,
    ast.Load,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.FloorDiv,
    ast.Mod,
    ast.Pow,
    ast.USub,
    ast.UAdd,
    ast.Call,
)


@dataclass(slots=True)
class GuardDecision:
    matched: bool
    domain: str | None
    route_hint: str | None
    reason: str
    confidence: float
    margin: float
    latency_ms: float
    unsafe_input: bool = False


def _is_pure_math_ast(expr: str) -> bool:
    candidate = expr.strip().replace("^", "**")
    if not candidate or len(candidate) > 160:
        return False
    try:
        tree = ast.parse(candidate, mode="eval")
    except SyntaxError:
        return False
    has_operator = False
    for node in ast.walk(tree):
        if not isinstance(node, _ALLOWED_AST_NODES):
            return False
        if isinstance(node, (ast.BinOp, ast.Call)):
            has_operator = True
    return has_operator


def evaluate_guards(query: str, media: MediaAttachment | None = None) -> GuardDecision:
    """Run deterministic <2 ms Stage A guards on media MIME, unsafe patterns, math AST, and greetings."""
    t0 = time.perf_counter()

    if _UNSAFE_CODE_RE.search(query):
        return GuardDecision(
            matched=True,
            domain="math_symbolic",
            route_hint="unsafe_reject",
            reason="blocked_unsafe_code_pattern",
            confidence=1.0,
            margin=1.0,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 4),
            unsafe_input=True,
        )

    if media is not None:
        hint = "multimodal_audio" if media.mime_type.startswith("audio/") else "multimodal_vision"
        return GuardDecision(
            matched=True,
            domain="multimodal_high_risk",
            route_hint=hint,
            reason=f"media_mime:{media.mime_type}",
            confidence=1.0,
            margin=1.0,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 4),
        )

    if _TRIVIAL_GREETING_RE.match(query):
        return GuardDecision(
            matched=True,
            domain="factual_qa",
            route_hint="tier_1_small",
            reason="trivial_greeting",
            confidence=0.98,
            margin=0.95,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 4),
        )

    # A math keyword alone ("speed limit", "factor in") is not math: require an actual expression.
    if _is_pure_math_ast(query) or _MATRIX_RE.search(query) or (
        _MATH_KEYWORDS_RE.search(query) and _EQUATION_RE.search(query)
    ):
        return GuardDecision(
            matched=True,
            domain="math_symbolic",
            route_hint="math_tool",
            reason="math_ast_or_symbolic_pattern",
            confidence=0.96,
            margin=0.90,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 4),
        )

    return GuardDecision(
        matched=False,
        domain=None,
        route_hint=None,
        reason="no_deterministic_guard",
        confidence=0.0,
        margin=0.0,
        latency_ms=round((time.perf_counter() - t0) * 1000.0, 4),
    )
