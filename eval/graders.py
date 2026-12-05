"""Strict, deterministic answer graders for the NeuroRoute benchmark.

Design rules (see docs/Audit-2026-12-05.md, item B1):
* A grade is computed from the answer text only. Gate results and answer length never count as correctness.
* Math is compared by value (SymPy, parsed through the math tool's whitelisted AST evaluator; no eval/exec).
  Only a few bounded candidate spans are checked (a ``FINAL:`` line, the last line, the right-hand side of
  the last ``=``), so an answer that merely *mentions* the gold value somewhere does not pass.
* Short factual golds must appear as whole words/numbers, and not right after a negation ("not Asia").
* RAG golds are split into required facts; every number in the gold and most of its content words must appear.
* Rows without an objective gold (multimodal tasks on synthetic fixtures) return ``None`` = *not graded*,
  and are excluded from accuracy instead of being counted as passed.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Any

import sympy as sp

from backend.app.dag.math_tool import _safe_eval_expr

_FINAL_RE = re.compile(r"^\s*(?:\*\*)?\s*final(?:\s+answer)?\s*(?:\*\*)?\s*[:=]\s*(.+?)\s*$", re.IGNORECASE | re.MULTILINE)
_NEGATION_RE = re.compile(r"\b(?:not|isn't|is not|never|no|neither|nor|rather than|instead of)\s+(?:the\s+|a\s+|an\s+)?$", re.IGNORECASE)
# A figure, not digits inside an identifier ("IPv4", "H2O2", "X25519", "v1.5").
_NUMBER_RE = re.compile(r"(?<![A-Za-z_\d.])-?\d+(?:\.\d+)?")
_STOPWORDS = frozenset(
    "a an and are as at be by for from in into is it of on or the to with within after before than then".split()
)
# Unit words in golds and the abbreviations models commonly write instead.
_UNIT_ALIASES = {
    "meters": ("m", "metres", "meter"),
    "hours": ("h", "hr", "hrs", "hour"),
    "seconds": ("s", "sec", "secs", "second"),
    "minutes": ("min", "mins", "minute"),
    "bytes": ("b", "byte"),
    "kilometers": ("km",),
    "degrees": ("°",),
}
_DASHES = dict.fromkeys(map(ord, "\u2010\u2011\u2012\u2013\u2014\u2212"), "-")
# Superscripts become "^n" *before* NFKC, which would otherwise fold "cm\u00b2" into "cm2" and "2\u2077" into "27".
_SUPERSCRIPTS = str.maketrans("\u2070\u00b9\u00b2\u00b3\u2074\u2075\u2076\u2077\u2078\u2079\u207f\u02e3\u207b",
                              "0123456789nx-")
_SUPERSCRIPT_RUN = re.compile("[\u2070\u00b9\u00b2\u00b3\u2074\u2075\u2076\u2077\u2078\u2079\u207f\u02e3\u207b]+")


def _fold_unicode(text: str) -> str:
    text = _SUPERSCRIPT_RUN.sub(lambda m: "^" + m.group(0).translate(_SUPERSCRIPTS), text or "")
    return unicodedata.normalize("NFKC", text).translate(_DASHES).replace("\u2044", "/")


def normalize_text(text: str) -> str:
    """Make model typography comparable: NFKC (folds narrow/no-break spaces), ASCII dashes, superscripts as
    "^n", digit groups written with spaces ("299 792"), and LaTeX wrappers (\\boxed{...}, \\text{...}, "\\ ")."""
    text = _fold_unicode(text)
    text = re.sub(r"[^\S\n]+", " ", text)
    text = re.sub(r"\b(\d{1,3})((?: \d{3})+)\b", lambda m: m.group(1) + m.group(2).replace(" ", ""), text)
    for _ in range(3):  # innermost first: \boxed{63\ \text{cm}^2}
        text = re.sub(r"\\(?:boxed|text|mathrm|mathbf)\{([^{}]*)\}", r"\1", text)
    return text.replace("\\ ", " ").replace("\\,", "")


def _strip_markup(text: str) -> str:
    """Drop code/LaTeX delimiters. ``*`` is kept: it is multiplication and power in math answers."""
    text = normalize_text(text).replace("\\(", "").replace("\\)", "").replace("\\[", "").replace("\\]", "")
    return re.sub(r"[`$]", "", text).strip()


def _no_thousands(text: str) -> str:
    return re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)


# --------------------------------------------------------------------------------------------- math


def _braced(text: str, start: int) -> tuple[str, int] | None:
    """Content of the balanced ``{...}`` group opening at ``text[start]``, and the index after it."""
    if start >= len(text) or text[start] != "{":
        return None
    depth = 0
    for i in range(start, len(text)):
        depth += {"{": 1, "}": -1}.get(text[i], 0)
        if depth == 0:
            return text[start + 1 : i], i + 1
    return None


def _last_boxed(text: str) -> str | None:
    """The last ``\\boxed{...}`` in the answer (nested braces allowed): the value the model committed to."""
    pos = text.rfind("\\boxed{")
    group = _braced(text, pos + len("\\boxed")) if pos >= 0 else None
    return group[0] if group else None


def _latex_args(text: str, cmd: str, nargs: int, render) -> str:
    """Replace ``\\cmd{a}{b}`` (or the TeX shorthand ``\\cmd12``) with ``render(a, b)``, innermost first."""
    for _ in range(8):
        pos = text.rfind(cmd)
        if pos < 0:
            return text
        i, args = pos + len(cmd), []
        for _ in range(nargs):
            while i < len(text) and text[i] == " ":
                i += 1
            group = _braced(text, i)
            if group:
                args.append(group[0])
                i = group[1]
            elif i < len(text) and text[i].isalnum():
                args.append(text[i])
                i += 1
            else:
                return text
        text = text[:pos] + render(*args) + text[i:]
    return text


_FUNC_NAMES = "sin|cos|tan|sec|csc|cot|ln|log|exp|sqrt"


def _latex_to_expr(text: str) -> str:
    """Rewrite LaTeX / Unicode math into the sandbox's Python syntax (``\\frac{8}{3}`` -> ``(8)/(3)``,
    ``9e^{3x}`` -> ``9*exp(3*x)``, ``\\sec^2 x`` -> ``(1/cos(x))**2``, ``9√2`` -> ``9*sqrt(2)``)."""
    s = re.sub(r"\\(?:left|right|displaystyle|[bB]igg?[lr]?)", "", text)
    s = re.sub(r"\\[,;:!]", " ", s).replace("\\cdot", "*").replace("\\times", "*")
    s = s.replace("\u00d7", "*").replace("\u00b7", "*").replace("\\pi", "pi").replace("\\infty", "oo")
    s = re.sub(r"\\leq?(?![a-z])", "<=", s)
    s = re.sub(r"\\geq?(?![a-z])", ">=", s)
    for cmd in ("\\dfrac", "\\tfrac", "\\frac"):
        s = _latex_args(s, cmd, 2, lambda a, b: f"(({a})/({b}))")
    s = re.sub(r"\\sqrt\s*\[([^\]]+)\]\s*\{([^{}]*)\}", r"(\2)**(1/(\1))", s)
    s = _latex_args(s, "\\sqrt", 1, lambda a: f"sqrt({a})")
    s = re.sub(r"\u221a\s*(\d+|[a-z]|\([^()]*\))", r"sqrt(\1)", s)
    s = re.sub(rf"\\({_FUNC_NAMES})(?![a-z])", r"\1", s)
    s = re.sub(r"(?<![A-Za-z])e\s*\^\s*\{([^{}]*)\}", r"exp(\1)", s)
    s = re.sub(r"(?<![A-Za-z])e\s*\^\s*(\w)", r"exp(\1)", s)
    s = s.replace("{", "(").replace("}", ")").replace("^", "**")
    # "cos**2 x" / "cos 2x" / "sin(x)": apply the function to its argument, power outside.
    s = re.sub(
        rf"(?<![A-Za-z])({_FUNC_NAMES})\s*(?:\*\*\s*(\(\d+\)|\d+))?\s*(\([^()]*\)|\d*\s*[a-z](?![a-z(]))",
        lambda m: f"({m.group(1)}({m.group(3)}))**{m.group(2)}" if m.group(2) else f"{m.group(1)}({m.group(3)})",
        s,
    )
    for name, recip in (("sec", "cos"), ("csc", "sin"), ("cot", "tan")):
        s = re.sub(rf"(?<![A-Za-z]){name}\(", f"1/{recip}(", s)
    s = re.sub(r"(?<![A-Za-z])i(?![A-Za-z])", "I", s)
    s = re.sub(r"(\d)\s*(?=[A-Za-z(])", r"\1*", s)  # 9exp(...), 4x, 2(x - 1)
    s = re.sub(r"\)\s*(?=[A-Za-z\d(])", ")*", s)  # (x-2)(x+2), (x)y
    s = re.sub(rf"(?<![A-Za-z])([a-zI])\s*(?=\()", r"\1*", s)  # x(x + 1); function names are multi-letter
    return s.strip()


def _qualifier_variants(cand: str) -> list[str]:
    """Drop trailing side-conditions and approximations: ``x + 4 \\quad (x \\neq 4)``, ``8/3 \\approx 2.667``,
    ``1 + x + x^2/2 + O(x^4)``. An ``a \\approx b`` relation yields both sides (each is then graded exactly)."""
    s = re.sub(r"\(\s*(?:\u2248|\\approx)[^)]*\)", "", cand)
    s = re.split(r"\\q?quad|\bfor\b|,\s*(?:since|where|when)\b|\+\s*O\s*\(", s)[0]
    out = [s]
    parts = re.split(r"\u2248|\\approx", s)
    if len(parts) == 2:
        out += parts
    return [p.strip().rstrip(".,;").strip() for p in out if p.strip()]


def _line_candidates(line: str) -> list[str]:
    """Spans of one line that may hold the value it commits to."""
    cands = [line]
    if "=" in line:
        cands.append(line.rsplit("=", 1)[1])
    if ":" in line:
        cands.append(line.rsplit(":", 1)[1])
    # "The LCM of 24 and 36 is **72**.": the bolded span, or the value after a final "is", is the answer
    # the line commits to (skipped when negated: "It is not **64**").
    bolds = list(re.finditer(r"\*\*([^*]+?)\*\*", line))
    if bolds and not _NEGATION_RE.search(line[max(0, bolds[-1].start() - 24) : bolds[-1].start()]):
        cands.append(bolds[-1].group(1))
    tail = re.search(r"\b(?:is|equals|are)\s+(?!not\b)([^\s,;]+(?:\s*[\+\-\*/]\s*[^\s,;]+)*)\s*\.?\s*$", line, re.IGNORECASE)
    if tail:
        cands.append(tail.group(1))
    # "The integral converges to 0.5": a prose line committing to exactly one, non-negated number.
    nums = list(_NUMBER_RE.finditer(line))
    if len(nums) == 1 and not re.search(r"[a-z]\s*[\*/\^]|[\*/\^]\s*[a-z]", line):
        if not _NEGATION_RE.search(line[max(0, nums[0].start() - 24) : nums[0].start()]):
            cands.append(nums[0].group(0))
    return cands


def _math_candidates(answer: str) -> list[str]:
    """A small, ordered set of spans that may hold the final value: a ``FINAL:`` line, the last ``\\boxed{}``,
    the last displayed equation, the last line (and its inline math), the opening line when the answer leads
    with its result, and single-variable assignments (``x = 4`` / ``y = 3``) for systems."""
    norm = _no_thousands(normalize_text(answer))
    text = _no_thousands(_strip_markup(answer))
    cands: list[str] = []
    finals = _FINAL_RE.findall(text)
    if finals:
        cands.append(finals[-1])
    boxed = _last_boxed(_no_thousands(_fold_unicode(answer)))
    if boxed is not None:
        boxed = normalize_text(boxed)
        cands += [boxed, *boxed.split("=")[1:]]  # "\boxed{f = a = b}": each stated equal form
    displays = re.findall(r"\$\$(.+?)\$\$|\\\[(.+?)\\\]", norm, re.DOTALL)
    if displays:
        block = [ln.strip().rstrip("\\").strip() for ln in "".join(displays[-1]).splitlines()]
        block = [ln for ln in block if ln]
        if block:
            cands += _line_candidates(block[-1])
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if lines:
        cands += _line_candidates(lines[-1])
        raw_last = [ln for ln in norm.splitlines() if ln.strip()][-1]
        cands += [a or b for a, b in re.findall(r"\\\((.+?)\\\)|\$([^$]+)\$", raw_last)]
        opening = next((ln for ln in lines if not ln.startswith("#")), "")
        if opening != lines[-1]:
            cands += _line_candidates(opening)
    assigns: dict[str, str] = {}
    for m in re.finditer(r"^[*\s]*([a-z])\s*=\s*(-?\d+(?:\.\d+)?)[*\s.]*$", text, re.MULTILINE):
        assigns[m.group(1)] = m.group(2)
    if len(assigns) > 1:
        cands.append(", ".join(f"{k} = {v}" for k, v in sorted(assigns.items())))
    whole = text.strip()
    if "\n" not in whole and "=" in whole:
        cands.append(whole.rsplit("=", 1)[1])
    out: list[str] = []
    for c in cands:
        c = c.strip().strip("*$").strip().rstrip(".").strip()
        forms = [c]
        if re.search(r"(?<![<>!=])=(?!=)", c):  # "x = 7" -> "7" (relations like "<=" are kept whole)
            forms.append(re.split(r"(?<![<>!=])=(?!=)", c)[-1])
        for f in list(forms):
            forms += _qualifier_variants(f)
        for f in list(forms):
            # "63 cm^2" / "324000 requests": a value followed only by its unit.
            unit_value = re.fullmatch(r"(-?\d+(?:\.\d+)?)\s*[A-Za-z°%][A-Za-z°%/]*(?:\s*\^\s*\d+)?", f.strip("*").strip())
            if unit_value:
                forms.append(unit_value.group(1))
        for f in forms:
            f = f.strip().strip("*").strip().rstrip(".").strip()
            if f and f not in out:
                out.append(f)
    return out


def _to_value(text: str) -> Any:
    expr = text.strip()
    if not expr:
        raise ValueError("empty")
    try:
        return _safe_eval_expr(expr)
    except Exception:  # noqa: BLE001 - retry once with LaTeX/Unicode notation rewritten
        return _safe_eval_expr(_latex_to_expr(expr))


def _numbers_in(text: str) -> list[sp.Rational]:
    vals = []
    for tok in _NUMBER_RE.findall(_no_thousands(text)):
        vals.append(sp.nsimplify(tok, rational=True))
    return vals


def _equal_values(a: Any, b: Any) -> bool:
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_equal_values(x, y) for x, y in zip(a, b))
    if isinstance(a, (list, tuple)) or isinstance(b, (list, tuple)):
        return False
    try:
        diff = sp.simplify(sp.sympify(a) - sp.sympify(b))
        if diff == 0:
            return True
        if diff.is_number:
            return abs(complex(sp.N(diff))) < 1e-9
    except (TypeError, ValueError, sp.SympifyError, AttributeError):
        return False
    return False


def _is_collection_gold(expected: str) -> bool:
    e = expected.strip()
    return e.startswith(("[", "{")) or "<=" in e or ">=" in e or "<" in e or ">" in e


def _form_ok(query: str, value: Any) -> bool:
    """Value equality is not enough when the question asks for a form ("factor", "expand")."""
    q = query.lower()
    if not isinstance(value, sp.Basic):
        return True
    if re.search(r"\bfactor(?:ise|ize)?\b", q) and "factorial" not in q:
        return not isinstance(value, sp.Add) or value.is_number
    if re.search(r"\bexpand\b", q):
        return sp.expand(value) == value
    if "partial fraction" in q:
        return isinstance(value, sp.Add)
    return True


def grade_math(expected: str, answer: str, query: str = "") -> bool:
    exp = expected.strip()
    cands = _math_candidates(answer)
    if not cands:
        return False
    if _is_collection_gold(exp):
        # Sets of roots, solution dicts, eigenvalue multiplicities, matrices, inequalities: compare the exact
        # sequence of numbers (order-insensitive for unordered root sets) within one candidate span.
        dict_keys = re.findall(r"(-?\d+(?:\.\d+)?)\s*:", exp)
        # {eigenvalue: multiplicity} -> the eigenvalues are the answer; {x: 4, y: 3} keeps its values.
        gold_nums = [sp.nsimplify(k, rational=True) for k in dict_keys] if dict_keys else _numbers_in(exp)
        ordered = exp.startswith("[[")
        for cand in cands:
            cand_keys = re.findall(r"(-?\d+(?:\.\d+)?)\s*:", cand) if dict_keys else []
            got = [sp.nsimplify(k, rational=True) for k in cand_keys] if cand_keys else _numbers_in(cand)
            if ordered and got == gold_nums:
                return True
            if not ordered and sorted(got) == sorted(gold_nums):
                if "<" in exp or ">" in exp:
                    op = re.search(r"[<>]=?", exp)
                    if op and op.group(0) not in _latex_to_expr(cand).replace("≤", "<=").replace("≥", ">="):
                        continue
                return True
        return False
    try:
        gold_val = _to_value(exp)
    except Exception:  # noqa: BLE001 - a gold that cannot be parsed falls back to exact text
        return any(c.replace(" ", "") == exp.replace(" ", "") for c in cands)
    for cand in cands:
        try:
            cand_val = _to_value(cand)
            if _equal_values(gold_val, cand_val) and _form_ok(query, cand_val):
                return True
        except Exception:  # noqa: BLE001 - unparsable prose span is simply not a match
            continue
    return False


# ------------------------------------------------------------------------------------------ factual


def _aliases(expected: str) -> list[str]:
    """'Network layer (Layer 3)' -> ['Network layer (Layer 3)', 'Network layer', 'Layer 3']."""
    out = [expected.strip()]
    m = re.match(r"^(.*?)\s*\((.+)\)\s*$", expected.strip())
    if m:
        out.extend([m.group(1).strip(), m.group(2).strip()])
    return [a for a in out if a]


def _mentions(term: str, text: str) -> bool:
    # "O-negative" and "O negative" are the same term.
    term, text = term.replace("-", " "), text.replace("-", " ")
    pattern = re.compile(rf"(?<![A-Za-z0-9]){re.escape(term)}(?![A-Za-z0-9])", re.IGNORECASE)
    for m in pattern.finditer(text):
        if not _NEGATION_RE.search(text[max(0, m.start() - 24) : m.start()]):
            return True
    return False


def grade_factual(expected: str, answer: str, aliases: list[str] | None = None) -> bool:
    text = _no_thousands(_strip_markup(answer)).replace("*", "")
    if not text:
        return False
    finals = _FINAL_RE.findall(text)
    scope = finals[-1] if finals else text
    terms = _aliases(expected) + [a for a in (aliases or []) if a]
    if _NUMBER_RE.fullmatch(expected.strip()):
        # A bare-number gold must be the value the answer commits to, not any number in passing.
        cands = _math_candidates(text) if not finals else [scope]
        return any(_equal_values(sp.nsimplify(expected.strip()), n) for c in cands for n in _numbers_in(c)[:1]) or (
            len(_numbers_in(scope)) == 1 and _mentions(expected.strip(), scope)
        )
    if "," in expected and not _aliases(expected)[1:]:
        # A listed gold ("Atomicity, Consistency, Isolation, Durability") needs every item, in any layout.
        return all(_mentions(part.strip(), scope) for part in expected.split(",") if part.strip())
    return any(_mentions(t, scope) for t in terms)


# ---------------------------------------------------------------------------------------------- rag


def required_facts(expected: str) -> list[str]:
    parts = re.split(r";|->|\s\+\s|\band\b", expected)
    return [p.strip() for p in parts if p.strip()]


def _fact_present(fact: str, text_low: str) -> bool:
    nums = _NUMBER_RE.findall(fact)
    for n in nums:
        if not re.search(rf"(?<![\d.]){re.escape(n)}(?![\d])", text_low):
            return False
    words = [w for w in re.findall(r"[a-z][a-z0-9_\-]+", fact.lower()) if w not in _STOPWORDS and len(w) > 2]
    if not words:
        return bool(nums)
    # Match on a 4-letter stem so inflections count ("ranks"/"ranked", "scoring"/"score"); numbers above
    # stay exact, so a paraphrase with a wrong figure still fails.
    def hit(w: str) -> bool:
        if w in text_low or re.search(rf"\b{re.escape(w[:4])}", text_low):
            return True
        return any(re.search(rf"(?<![a-z]){re.escape(a)}(?![a-z])", text_low) for a in _UNIT_ALIASES.get(w, ()))

    # With every figure already required exactly, half of the descriptive words is enough: models drop
    # qualifiers ("within 72 hours" for "within 72 operating hours") without changing the fact.
    return sum(1 for w in words if hit(w)) / len(words) >= 0.5


def grade_rag(expected: str, answer: str) -> bool:
    text_low = _no_thousands(_strip_markup(answer)).replace("*", "").lower()
    expected = _no_thousands(expected)
    if not text_low:
        return False
    facts = required_facts(expected)
    return bool(facts) and all(_fact_present(f, text_low) for f in facts)


# --------------------------------------------------------------------------------------------- entry


def grade(row: dict[str, Any], answer: str) -> bool | None:
    """Return True/False for gradable rows and None for rows without an objective gold."""
    domain = str(row.get("domain", ""))
    expected = str(row.get("expected_answer", ""))
    if domain == "multimodal_high_risk" or not expected:
        return None
    if not answer or not answer.strip():
        return False
    if domain == "math_symbolic":
        return grade_math(expected, answer, str(row.get("query", "")))
    if domain == "rag_multihop":
        return grade_rag(expected, answer)
    return grade_factual(expected, answer, row.get("aliases"))
