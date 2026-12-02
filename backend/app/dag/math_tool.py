"""Sandboxed Python AST + SymPy symbolic/numeric evaluator (zero raw eval() or exec())."""

from __future__ import annotations

import ast
import operator
import re
import time
from dataclasses import dataclass
from typing import Any

import sympy as sp

_UNSAFE_PATTERN_RE = re.compile(
    r"(__import__|__class__|__subclasses__|__globals__|__builtins__|"
    r"\bexec\b|\beval\b|\bcompile\b|\bopen\b|\bgetattr\b|\bsetattr\b|"
    r"\bos\.|\bsys\.|\bsubprocess\b|\bimportlib\b)",
    re.IGNORECASE,
)

_ALLOWED_FUNCTIONS: dict[str, Any] = {
    "sin": sp.sin,
    "cos": sp.cos,
    "tan": sp.tan,
    "asin": sp.asin,
    "acos": sp.acos,
    "atan": sp.atan,
    "exp": sp.exp,
    "log": sp.log,
    "ln": sp.log,
    "sqrt": sp.sqrt,
    "abs": sp.Abs,
    "factorial": sp.factorial,
    "binomial": sp.binomial,
    "gcd": sp.gcd,
    "lcm": sp.lcm,
    "integrate": sp.integrate,
    "diff": sp.diff,
    "limit": sp.limit,
    "solve": sp.solve,
    "simplify": sp.simplify,
    "expand": sp.expand,
    "factor": sp.factor,
    "sum": sp.summation,
    "summation": sp.summation,
    "Rational": sp.Rational,
    "Matrix": sp.Matrix,
    "det": lambda m: sp.Matrix(m).det(),
}

_ALLOWED_CONSTANTS: dict[str, Any] = {
    "pi": sp.pi,
    "E": sp.E,
    "e": sp.E,
    "oo": sp.oo,
    "inf": sp.oo,
    "I": sp.I,
}

_ALLOWED_SYMBOLS = frozenset({"x", "y", "z", "t", "n", "k", "a", "b", "c"})

_BIN_OPS: dict[type[ast.operator], Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: lambda l, r: sp.Rational(l, r) if isinstance(l, (int, sp.Integer)) and isinstance(r, (int, sp.Integer)) else l / r,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPS: dict[type[ast.unaryop], Any] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_FACTORIAL_RE = re.compile(r"(\d+)\s*!")


class UnsafeMathExpressionError(ValueError):
    """Raised when an expression contains disallowed AST nodes or unsafe symbols."""


@dataclass(slots=True)
class MathEvalResult:
    ok: bool
    exit_code: int  # 0=success, 1=unparsed/eval error, 2=unsafe AST rejected
    result: str | None
    expression: str | None
    latency_ms: float
    unsafe: bool = False
    error: str | None = None


def _preprocess_expr(expr: str) -> str:
    cleaned = expr.strip().replace("^", "**")
    return _FACTORIAL_RE.sub(r"factorial(\1)", cleaned)


def _eval_ast_node(node: ast.AST) -> Any:
    """Recursively evaluate a strictly whitelisted AST without eval() or exec()."""
    if isinstance(node, ast.Expression):
        return _eval_ast_node(node.body)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool):
            raise UnsafeMathExpressionError("Boolean constants are not permitted")
        if isinstance(node.value, int):
            return sp.Integer(node.value)
        if isinstance(node.value, float):
            return sp.nsimplify(node.value, rational=False)
        raise UnsafeMathExpressionError(f"Unsupported constant type: {type(node.value).__name__}")
    if isinstance(node, ast.Name):
        if node.id in _ALLOWED_CONSTANTS:
            return _ALLOWED_CONSTANTS[node.id]
        if node.id in _ALLOWED_SYMBOLS:
            return sp.Symbol(node.id)
        if node.id in _ALLOWED_FUNCTIONS:
            return _ALLOWED_FUNCTIONS[node.id]
        raise UnsafeMathExpressionError(f"Disallowed identifier: {node.id!r}")
    if isinstance(node, ast.BinOp):
        op_fn = _BIN_OPS.get(type(node.op))
        if op_fn is None:
            raise UnsafeMathExpressionError(f"Disallowed binary operator: {type(node.op).__name__}")
        left = _eval_ast_node(node.left)
        right = _eval_ast_node(node.right)
        if isinstance(node.op, ast.Pow) and isinstance(right, (int, float, sp.Integer, sp.Float)):
            if abs(float(right)) > 200:
                raise UnsafeMathExpressionError("Exponent exceeds sandbox safety bound (|exp| <= 200)")
        return op_fn(left, right)
    if isinstance(node, ast.UnaryOp):
        op_fn = _UNARY_OPS.get(type(node.op))
        if op_fn is None:
            raise UnsafeMathExpressionError(f"Disallowed unary operator: {type(node.op).__name__}")
        return op_fn(_eval_ast_node(node.operand))
    if isinstance(node, ast.Tuple):
        return tuple(_eval_ast_node(elt) for elt in node.elts)
    if isinstance(node, ast.List):
        return [_eval_ast_node(elt) for elt in node.elts]
    if isinstance(node, ast.Call):
        if node.keywords:
            raise UnsafeMathExpressionError("Keyword arguments are not allowed in math sandbox")
        if not isinstance(node.func, ast.Name) or node.func.id not in _ALLOWED_FUNCTIONS:
            raise UnsafeMathExpressionError("Disallowed function call in math sandbox")
        fn = _ALLOWED_FUNCTIONS[node.func.id]
        args = [_eval_ast_node(arg) for arg in node.args]
        return fn(*args)
    raise UnsafeMathExpressionError(f"Disallowed AST node: {type(node).__name__}")


def _safe_eval_expr(expr: str) -> Any:
    prepared = _preprocess_expr(expr)
    if not prepared or len(prepared) > 256:
        raise ValueError("Expression empty or exceeds length limit")
    tree = ast.parse(prepared, mode="eval")
    return _eval_ast_node(tree)


def _format_sympy(val: Any) -> str:
    if isinstance(val, sp.Float):
        # Trim trailing fractional zeros cleanly when exact integer/decimal
        rounded = float(val)
        if rounded.is_integer():
            return str(int(rounded))
        return f"{rounded:.10g}"
    if isinstance(val, list):
        return ", ".join(_format_sympy(v) for v in val)
    return str(sp.simplify(val) if isinstance(val, sp.Basic) else val)


def evaluate_math_query(query: str) -> MathEvalResult:
    """Parse and evaluate a math/symbolic query safely via AST + SymPy (zero eval/exec)."""
    t0 = time.perf_counter()
    raw = query.strip()

    if _UNSAFE_PATTERN_RE.search(raw):
        return MathEvalResult(
            ok=False,
            exit_code=2,
            result=None,
            expression=raw,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            unsafe=True,
            error="unsafe_pattern_rejected",
        )

    try:
        # Pattern 1: Solve for <var>: <lhs> = <rhs>
        m_solve = re.match(
            r"^(?:solve\s+(?:for\s+([a-z])\s*:?\s*)?)(.+?)\s*=\s*(.+)$",
            raw,
            re.IGNORECASE,
        )
        if m_solve:
            var_name = (m_solve.group(1) or "x").lower()
            lhs = _safe_eval_expr(m_solve.group(2))
            rhs = _safe_eval_expr(m_solve.group(3))
            sol = sp.solve(sp.Eq(lhs, rhs), sp.Symbol(var_name))
            return MathEvalResult(
                ok=True,
                exit_code=0,
                result=_format_sympy(sol),
                expression=f"solve(Eq({m_solve.group(2).strip()}, {m_solve.group(3).strip()}), {var_name})",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            )

        # Pattern 2: Definite integral "definite integral of <expr> from <var>=<a> to <var>=<b>"
        m_int = re.match(
            r"^(?:evaluate\s+|compute\s+)?(?:the\s+)?definite\s+integral\s+of\s+(.+?)\s+from\s+([a-z])\s*=\s*([^\s]+)\s+to\s+\2\s*=\s*([^\s]+)$",
            raw,
            re.IGNORECASE,
        )
        if m_int:
            expr_val = _safe_eval_expr(m_int.group(1))
            var = sp.Symbol(m_int.group(2).lower())
            lo = _safe_eval_expr(m_int.group(3))
            hi = _safe_eval_expr(m_int.group(4))
            val = sp.integrate(expr_val, (var, lo, hi))
            return MathEvalResult(
                ok=True,
                exit_code=0,
                result=_format_sympy(val),
                expression=f"integrate({m_int.group(1).strip()}, ({var}, {lo}, {hi}))",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            )

        # Pattern 3: Limit "limit of <expr> as <var> approaches <target>"
        m_lim = re.match(
            r"^(?:evaluate\s+|compute\s+)?(?:the\s+)?limit\s+of\s+(.+?)\s+as\s+([a-z])\s+approaches\s+([^\s]+)$",
            raw,
            re.IGNORECASE,
        )
        if m_lim:
            expr_val = _safe_eval_expr(m_lim.group(1))
            var = sp.Symbol(m_lim.group(2).lower())
            target = _safe_eval_expr(m_lim.group(3))
            val = sp.limit(expr_val, var, target)
            return MathEvalResult(
                ok=True,
                exit_code=0,
                result=_format_sympy(val),
                expression=f"limit({m_lim.group(1).strip()}, {var}, {target})",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            )

        # Pattern 4: Determinant of [[...]]
        m_det = re.match(
            r"^(?:compute|calculate|find)\s+(?:the\s+)?determinant\s+of\s+(\[\s*\[.+\]\s*\])$",
            raw,
            re.IGNORECASE,
        )
        if m_det:
            mat_val = _safe_eval_expr(m_det.group(1))
            val = sp.Matrix(mat_val).det()
            return MathEvalResult(
                ok=True,
                exit_code=0,
                result=_format_sympy(val),
                expression=f"det({m_det.group(1).strip()})",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            )

        # Pattern 5: Dot product of vectors [..] and [..]
        m_dot = re.match(
            r"^(?:compute|calculate|find)\s+(?:the\s+)?dot\s+product\s+of\s+(?:vectors\s+)?(\[[^\]]+\])\s+and\s+(\[[^\]]+\])$",
            raw,
            re.IGNORECASE,
        )
        if m_dot:
            v1 = _safe_eval_expr(m_dot.group(1))
            v2 = _safe_eval_expr(m_dot.group(2))
            val = sp.Matrix(v1).dot(sp.Matrix(v2))
            return MathEvalResult(
                ok=True,
                exit_code=0,
                result=_format_sympy(val),
                expression=f"dot({m_dot.group(1)}, {m_dot.group(2)})",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            )

        # Pattern 6: Expand / Factor / Simplify / Derivative
        m_alg = re.match(
            r"^(expand|factor|simplify)\s+(.+)$",
            raw,
            re.IGNORECASE,
        )
        if m_alg:
            fn_name = m_alg.group(1).lower()
            val = _ALLOWED_FUNCTIONS[fn_name](_safe_eval_expr(m_alg.group(2)))
            return MathEvalResult(
                ok=True,
                exit_code=0,
                result=_format_sympy(val),
                expression=f"{fn_name}({m_alg.group(2).strip()})",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            )

        # Pattern 7: Sum of first N positive integers
        m_sum_n = re.match(
            r"^what\s+is\s+the\s+sum\s+of\s+the\s+first\s+(\d+)\s+positive\s+integers\??$",
            raw,
            re.IGNORECASE,
        )
        if m_sum_n:
            n_val = int(m_sum_n.group(1))
            val = sp.Integer(n_val * (n_val + 1) // 2)
            return MathEvalResult(
                ok=True,
                exit_code=0,
                result=str(val),
                expression=f"summation(k, (k, 1, {n_val}))",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            )

        # Pattern 8: Direct expression or "<Verb> <expression>"
        candidate = re.sub(r"^(?:calculate|compute|evaluate|simplify|what\s+is)\s+", "", raw, flags=re.IGNORECASE).rstrip("?. ")
        val = _safe_eval_expr(candidate)
        return MathEvalResult(
            ok=True,
            exit_code=0,
            result=_format_sympy(val),
            expression=candidate,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        )
    except UnsafeMathExpressionError as exc:
        return MathEvalResult(
            ok=False,
            exit_code=2,
            result=None,
            expression=raw,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            unsafe=True,
            error=str(exc),
        )
    except Exception as exc:
        return MathEvalResult(
            ok=False,
            exit_code=1,
            result=None,
            expression=raw,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            unsafe=False,
            error=str(exc),
        )
