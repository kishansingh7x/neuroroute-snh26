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
    "apart": sp.apart,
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
_IMPLICIT_NUM_SYM_RE = re.compile(r"\b(\d+(?:\.\d+)?)\s*([xyztknabc])\b")
_IMPLICIT_PAREN_LEFT_RE = re.compile(r"(\d|\))\s*\(")
_IMPLICIT_PAREN_RIGHT_RE = re.compile(r"\)\s*([xyztknabc0-9])")

_ORDINAL_MAP = {
    "first": 1, "1st": 1,
    "second": 2, "2nd": 2,
    "third": 3, "3rd": 3,
    "fourth": 4, "4th": 4,
    "fifth": 5, "5th": 5,
}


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
    cleaned = _FACTORIAL_RE.sub(r"factorial(\1)", cleaned)
    cleaned = _IMPLICIT_NUM_SYM_RE.sub(r"\1*\2", cleaned)
    cleaned = _IMPLICIT_PAREN_LEFT_RE.sub(r"\1*(", cleaned)
    cleaned = _IMPLICIT_PAREN_RIGHT_RE.sub(r")*\1", cleaned)
    return cleaned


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
        rounded = float(val)
        if rounded.is_integer():
            return str(int(rounded))
        return f"{rounded:.10g}"
    if isinstance(val, dict):
        items = sorted(val.items(), key=lambda kv: str(kv[0]))
        return "{" + ", ".join(f"{k}: {_format_sympy(v)}" for k, v in items) + "}"
    if isinstance(val, list):
        if val and all(isinstance(row, list) for row in val):
            return "[" + ", ".join("[" + ", ".join(_format_sympy(c) for c in row) + "]" for row in val) + "]"
        if len(val) == 1:
            return _format_sympy(val[0])
        return "[" + ", ".join(_format_sympy(v) for v in val) + "]"
    # Numbers are fully evaluated; symbolic results keep the form the requested operation produced
    # (a blanket simplify() turned factor(x**3 - 8) back into x**3 - 8).
    if isinstance(val, sp.Basic) and val.is_number:
        return str(sp.simplify(val))
    return str(val)


def _parse_order(raw_order: str | None) -> int:
    if not raw_order:
        return 1
    low = raw_order.strip().lower()
    if low in _ORDINAL_MAP:
        return _ORDINAL_MAP[low]
    digits = re.match(r"^(\d+)", low)
    return int(digits.group(1)) if digits else 1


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
        # 1. System of equations: "Solve the system: 2*x + y = 11 and x - y = 1"
        m_sys = re.match(r"^solve\s+(?:the\s+)?system\s*:?\s*(.+)$", raw, re.IGNORECASE)
        if m_sys and "=" in m_sys.group(1):
            parts = [p.strip() for p in re.split(r"\band\b|;", m_sys.group(1), flags=re.IGNORECASE) if "=" in p]
            eqs = []
            for part in parts:
                lhs_s, rhs_s = part.split("=", 1)
                eqs.append(sp.Eq(_safe_eval_expr(lhs_s), _safe_eval_expr(rhs_s)))
            sol = sp.solve(eqs, dict=True)
            res_obj = sol[0] if isinstance(sol, list) and len(sol) == 1 else sol
            return MathEvalResult(
                ok=True,
                exit_code=0,
                result=_format_sympy(res_obj),
                expression=f"solve_system({len(eqs)} eqs)",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            )

        # 2. Inequality: "Solve 5*x - 12 <= 18 for x"
        m_ineq = re.match(
            r"^solve\s+(.+?)\s*(<=|>=|<|>)\s*(.+?)(?:\s+for\s+(?:all\s+real\s+|real\s+)?([a-z]))?\??$",
            raw,
            re.IGNORECASE,
        )
        if m_ineq:
            lhs = _safe_eval_expr(m_ineq.group(1))
            op_str = m_ineq.group(2)
            rhs = _safe_eval_expr(m_ineq.group(3))
            var_name = (m_ineq.group(4) or "x").lower()
            var = sp.Symbol(var_name, real=True)
            rel_map = {"<=": sp.Le, ">=": sp.Ge, "<": sp.Lt, ">": sp.Gt}
            reduced = sp.reduce_inequalities(rel_map[op_str](lhs, rhs), var)
            # Extract clean bound from (-oo < x) & (x <= 6)
            clean_str = str(reduced)
            if isinstance(reduced, sp.And):
                bounded = [
                    arg for arg in reduced.args
                    if isinstance(arg, sp.Rel) and sp.oo not in arg.free_symbols and -sp.oo not in arg.atoms()
                ]
                if len(bounded) == 1:
                    rel = bounded[0]
                    if rel.rhs == var and isinstance(rel, sp.Le):
                        clean_str = f"{var} >= {rel.lhs}"
                    elif rel.rhs == var and isinstance(rel, sp.Ge):
                        clean_str = f"{var} <= {rel.lhs}"
                    elif rel.rhs == var and isinstance(rel, sp.Lt):
                        clean_str = f"{var} > {rel.lhs}"
                    elif rel.rhs == var and isinstance(rel, sp.Gt):
                        clean_str = f"{var} < {rel.lhs}"
                    else:
                        clean_str = str(rel)
            return MathEvalResult(
                ok=True,
                exit_code=0,
                result=clean_str,
                expression=f"reduce_inequalities({m_ineq.group(1).strip()} {op_str} {m_ineq.group(3).strip()}, {var})",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            )

        # 3. Solve equation (prefix "Solve for x: ..." OR postfix "Solve <eq> for [all real] x")
        m_solve_pre = re.match(
            r"^solve\s+for\s+([a-z])\s*:?\s*(.+?)\s*=\s*(.+?)\??$",
            raw,
            re.IGNORECASE,
        )
        m_solve_post = re.match(
            r"^solve\s+(?:the\s+(?:quadratic|cubic|polynomial|linear)?\s*equation\s+)?(.+?)\s*=\s*(.+?)(?:\s+for\s+(?:all\s+real\s+|real\s+)?([a-z]))?\??$",
            raw,
            re.IGNORECASE,
        )
        m_roots = re.match(
            r"^(?:find|compute|calculate)\s+(?:all\s+(?:real\s+)?)?(?:the\s+)?(?:roots|zeros|solutions)\s+of\s+(.+?)(?:\s*=\s*(.+?))?\??$",
            raw,
            re.IGNORECASE,
        )
        if m_solve_pre or m_solve_post or m_roots:
            if m_solve_pre:
                var_name = m_solve_pre.group(1).lower()
                lhs_s, rhs_s = m_solve_pre.group(2), m_solve_pre.group(3)
                real_only = False
            elif m_solve_post:
                var_name = (m_solve_post.group(3) or "x").lower()
                lhs_s, rhs_s = m_solve_post.group(1), m_solve_post.group(2)
                real_only = "real" in raw.lower()
            else:
                var_name = "x"
                lhs_s = m_roots.group(1)
                rhs_s = m_roots.group(2) or "0"
                real_only = "real" in raw.lower()
            sym = sp.Symbol(var_name, real=True) if real_only else sp.Symbol(var_name)
            lhs = _safe_eval_expr(lhs_s)
            rhs = _safe_eval_expr(rhs_s)
            # The parser builds plain Symbol(var); swap in the (possibly real=True) solve symbol, otherwise
            # solve() sees no unknown and returns [] for "... for real x".
            sol = sp.solve(sp.Eq(lhs, rhs).subs(sp.Symbol(var_name), sym), sym)
            if isinstance(sol, list) and len(sol) > 1:
                try:
                    sol = sorted(sol, key=lambda v: float(v))
                except Exception:
                    pass
            return MathEvalResult(
                ok=True,
                exit_code=0,
                result=_format_sympy(sol),
                expression=f"solve(Eq({lhs_s.strip()}, {rhs_s.strip()}), {var_name})",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            )

        # 4. Derivative (1st, 2nd, nth order, optional "f(x) = ")
        m_diff = re.match(
            r"^(?:find|compute|calculate|evaluate)\s+(?:the\s+)?(?:(first|second|third|fourth|fifth|1st|2nd|3rd|\d+(?:th|st|nd|rd))\s+)?derivative\s+of\s+(?:[a-z]\([a-z]\)\s*=\s*)?(.+?)(?:\s+with\s+respect\s+to\s+([a-z]))?\??$",
            raw,
            re.IGNORECASE,
        )
        if m_diff:
            order = _parse_order(m_diff.group(1))
            expr_val = _safe_eval_expr(m_diff.group(2))
            var = sp.Symbol((m_diff.group(3) or "x").lower())
            val = sp.diff(expr_val, var, order)
            return MathEvalResult(
                ok=True,
                exit_code=0,
                result=_format_sympy(val),
                expression=f"diff({m_diff.group(2).strip()}, {var}, {order})",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            )

        # 5. Taylor / Maclaurin series
        m_series = re.match(
            r"^(?:find|compute|calculate|evaluate)\s+(?:the\s+)?(?:taylor|maclaurin)\s+series\s+of\s+(.+?)\s+(?:around|at|about)\s+([a-z])\s*=\s*([^\s]+)\s+up\s+to\s+[a-z](?:\*\*|\^)(\d+)\??$",
            raw,
            re.IGNORECASE,
        )
        if m_series:
            expr_val = _safe_eval_expr(m_series.group(1))
            var = sp.Symbol(m_series.group(2).lower())
            pt = _safe_eval_expr(m_series.group(3))
            deg = int(m_series.group(4))
            poly = sp.series(expr_val, var, pt, deg + 1).removeO()
            terms = [poly.coeff(var, k) * (var - pt) ** k for k in range(deg + 1) if poly.coeff(var, k) != 0]
            asc_str = " + ".join(str(t) for t in terms) if terms else "0"
            return MathEvalResult(
                ok=True,
                exit_code=0,
                result=asc_str,
                expression=f"series({m_series.group(1).strip()}, {var}, {pt}, {deg + 1})",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            )

        # 6. Definite integral
        m_int = re.match(
            r"^(?:evaluate\s+|compute\s+|find\s+)?(?:the\s+)?definite\s+integral\s+of\s+(.+?)\s+from\s+([a-z])\s*=\s*([^\s]+)\s+to\s+\2\s*=\s*([^\s]+)\??$",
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

        # 7. Limit
        m_lim = re.match(
            r"^(?:evaluate\s+|compute\s+|find\s+)?(?:the\s+)?limit\s+of\s+(.+?)\s+as\s+([a-z])\s+approaches\s+([^\s]+)\??$",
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

        # 8. Partial fraction decomposition
        m_apart = re.match(
            r"^(?:find|compute|calculate|evaluate)\s+(?:the\s+)?partial\s+fraction\s+(?:decomposition\s+)?of\s+(.+?)\??$",
            raw,
            re.IGNORECASE,
        )
        if m_apart:
            val = sp.apart(_safe_eval_expr(m_apart.group(1)))
            return MathEvalResult(
                ok=True,
                exit_code=0,
                result=str(val),
                expression=f"apart({m_apart.group(1).strip()})",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            )

        # 9. Matrix operations: determinant, inverse, eigenvalues
        m_mat = re.match(
            r"^(?:compute|calculate|find)\s+(?:the\s+)?(determinant|inverse|eigenvalues)\s+of\s+(?:the\s+(?:\d+x\d+\s+)?matrix\s+)?(\[\s*\[.+\]\s*\])\??$",
            raw,
            re.IGNORECASE,
        )
        if m_mat:
            op_kind = m_mat.group(1).lower()
            mat = sp.Matrix(_safe_eval_expr(m_mat.group(2)))
            if op_kind == "determinant":
                out_val = mat.det()
            elif op_kind == "inverse":
                out_val = mat.inv().tolist()
            else:
                out_val = mat.eigenvals()
            return MathEvalResult(
                ok=True,
                exit_code=0,
                result=_format_sympy(out_val),
                expression=f"{op_kind}({m_mat.group(2).strip()})",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            )

        # 10. Dot product of vectors
        m_dot = re.match(
            r"^(?:compute|calculate|find)\s+(?:the\s+)?dot\s+product\s+of\s+(?:vectors\s+)?(\[[^\]]+\])\s+and\s+(\[[^\]]+\])\??$",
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

        # 11. Number theory: GCD, LCM, modular inverse, remainder
        m_gcd_lcm = re.match(
            r"^(?:compute|calculate|find)\s+(?:the\s+)?(greatest\s+common\s+divisor|gcd|least\s+common\s+multiple|lcm)\s+of\s+(.+?)\s+and\s+(.+?)\??$",
            raw,
            re.IGNORECASE,
        )
        if m_gcd_lcm:
            kind = m_gcd_lcm.group(1).lower()
            a_val = _safe_eval_expr(m_gcd_lcm.group(2))
            b_val = _safe_eval_expr(m_gcd_lcm.group(3))
            fn = sp.gcd if ("gcd" in kind or "greatest" in kind) else sp.lcm
            return MathEvalResult(
                ok=True,
                exit_code=0,
                result=_format_sympy(fn(a_val, b_val)),
                expression=f"{fn.__name__}({a_val}, {b_val})",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            )

        m_modinv = re.match(
            r"^(?:evaluate|compute|calculate|find)\s+(?:the\s+)?modular\s+inverse\s+of\s+(.+?)\s+(?:modulo|mod)\s+(.+?)\??$",
            raw,
            re.IGNORECASE,
        )
        if m_modinv:
            a_int = int(_safe_eval_expr(m_modinv.group(1)))
            m_int = int(_safe_eval_expr(m_modinv.group(2)))
            return MathEvalResult(
                ok=True,
                exit_code=0,
                result=str(sp.mod_inverse(a_int, m_int)),
                expression=f"mod_inverse({a_int}, {m_int})",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            )

        m_rem = re.match(
            r"^(?:find|compute|calculate|evaluate)\s+(?:the\s+)?remainder\s+when\s+(.+?)\s+is\s+divided\s+by\s+(.+?)\??$",
            raw,
            re.IGNORECASE,
        )
        if m_rem:
            a_val = _safe_eval_expr(m_rem.group(1))
            b_val = _safe_eval_expr(m_rem.group(2))
            return MathEvalResult(
                ok=True,
                exit_code=0,
                result=_format_sympy(sp.Mod(a_val, b_val)),
                expression=f"Mod({a_val}, {b_val})",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            )

        # 12. Statistics: variance & mean
        m_var = re.match(
            r"^(?:compute|calculate|find)\s+(?:the\s+)?(?:population\s+|sample\s+)?variance\s+of\s+(?:the\s+(?:sample\s+|population\s+)?dataset\s+)?(\[[^\]]+\])(?:\s*\((?:population|sample)\s+variance\))?\??$",
            raw,
            re.IGNORECASE,
        )
        if m_var:
            nums = _safe_eval_expr(m_var.group(1))
            n_len = len(nums)
            mean_val = sum(nums) / sp.Integer(n_len)
            denom = sp.Integer(n_len) if "population" in raw.lower() else sp.Integer(max(1, n_len - 1))
            var_val = sum((x_i - mean_val) ** 2 for x_i in nums) / denom
            return MathEvalResult(
                ok=True,
                exit_code=0,
                result=_format_sympy(var_val),
                expression=f"variance({m_var.group(1)})",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            )

        # 13. Euclidean distance between two points
        m_dist = re.match(
            r"^(?:find|compute|calculate)\s+(?:the\s+)?distance\s+between\s+(?:points?\s+)?\(([^)]+)\)\s+and\s+\(([^)]+)\)\??$",
            raw,
            re.IGNORECASE,
        )
        if m_dist:
            p1 = [_safe_eval_expr(c) for c in m_dist.group(1).split(",")]
            p2 = [_safe_eval_expr(c) for c in m_dist.group(2).split(",")]
            dist_val = sp.sqrt(sum((a_i - b_i) ** 2 for a_i, b_i in zip(p1, p2)))
            return MathEvalResult(
                ok=True,
                exit_code=0,
                result=_format_sympy(dist_val),
                expression=f"distance(({m_dist.group(1)}), ({m_dist.group(2)}))",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            )

        # 14. Expand / Factor / Simplify algebraic expressions
        m_alg = re.match(
            r"^(expand|factor|simplify)\s+(?:the\s+(?:quadratic|algebraic|polynomial|trigonometric)?\s*expression\s+)?(.+?)\??$",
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

        # 15. Sum of first N positive integers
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

        # 16. Direct expression or "<Verb> <expression>"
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
