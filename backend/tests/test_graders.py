"""Regression tests for eval/graders.py (audit item B1) and the gold fixes (A2)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from backend.app.dag.math_tool import evaluate_math_query
from eval.graders import grade, grade_factual, grade_math, grade_rag

REPO_ROOT = Path(__file__).resolve().parents[2]


# The six answers the old grader accepted (docs/Audit-2026-12-05.md section 2.1). Every one must FAIL.
@pytest.mark.parametrize(
    ("domain", "expected", "answer"),
    [
        ("math_symbolic", "64", "The result is 164"),
        ("math_symbolic", "64", "It is NOT 64"),
        ("math_symbolic", "x - 3", "3 - x"),
        ("factual_qa", "Paris is the capital of France", "I do not know the answer"),
        ("rag_multihop", "120 requests per minute per key", "The limit is 60 requests per minute per key"),
        ("factual_qa", "120 requests per minute per key", "The limit is 60 requests per minute per key"),
    ],
)
def test_known_false_positives_now_fail(domain: str, expected: str, answer: str) -> None:
    assert grade({"domain": domain, "expected_answer": expected, "query": ""}, answer) is False


def test_multimodal_without_objective_gold_is_not_graded() -> None:
    row = {"domain": "multimodal_high_risk", "expected_answer": "vision_clinical_high_risk", "query": ""}
    assert grade(row, "I cannot see any image.") is None


@pytest.mark.parametrize(
    ("expected", "answer", "query"),
    [
        ("64", "Integrating gives x**3 from 0 to 4.\nFINAL: 64", ""),
        ("64", "**64**", ""),
        ("324000", "That is 450 * 720 = 324,000", ""),
        ("1/2", "The integral converges to 0.5", ""),
        ("-sin(x)**2 + cos(x)**2", "cos(2*x)", ""),
        ("[2, 3]", "x = 3 or x = 2", ""),
        ("{x: 4, y: 3}", "x = 4, y = 3", ""),
        ("{-2: 1, 5: 1}", "Eigenvalues: 5, -2", ""),
        ("x <= 6", "x <= 6", ""),
        ("(x - 2)*(x**2 + 2*x + 4)", "(x - 2)*(x**2 + 2*x + 4)", "Evaluate factor(x**3 - 8)"),
    ],
)
def test_math_equivalent_answers_pass(expected: str, answer: str, query: str) -> None:
    assert grade_math(expected, answer, query) is True


@pytest.mark.parametrize(
    ("expected", "answer", "query"),
    [
        ("(x - 2)*(x**2 + 2*x + 4)", "x**3 - 8", "Evaluate factor(x**3 - 8)"),  # equal value, wrong form
        ("x <= 6", "x >= 6", ""),
        ("[1, 2, 3]", "x = 1 or x = 2", ""),
        ("8/3", "17/6", ""),
        ("64", "64 is wrong, the answer is 65", ""),
    ],
)
def test_math_wrong_answers_fail(expected: str, answer: str, query: str) -> None:
    assert grade_math(expected, answer, query) is False


def test_factual_word_boundary_and_negation() -> None:
    assert grade_factual("Asia", "Asia is the largest continent.") is True
    assert grade_factual("Asia", "It is not Asia, it is Africa.") is False
    assert grade_factual("Queue", "A queue is FIFO.") is True
    assert grade_factual("Queue", "Dequeue operations") is False
    assert grade_factual("Network layer (Layer 3)", "Routing happens at Layer 3.") is True
    assert grade_factual("100", "Water boils at 100 degrees Celsius.") is True
    assert grade_factual("100", "Water boils at 1000 degrees.") is False


def test_rag_requires_every_fact() -> None:
    gold = "X25519; 120 seconds"
    assert grade_rag(gold, "Atlas-TLS pairs ML-KEM-768 with X25519, and tickets live 120 seconds.") is True
    assert grade_rag(gold, "Atlas-TLS pairs ML-KEM-768 with X25519.") is False
    assert grade_rag("1,450 nits and 2.2 hours", "Peak is 1450 nits; runtime 2.2 hours.") is True


def test_math_033_gold_is_correct_and_matches_the_sandbox() -> None:
    rows = [json.loads(l) for l in (REPO_ROOT / "eval" / "test.jsonl").read_text(encoding="utf-8").splitlines() if l]
    row = next(r for r in rows if r["id"] == "math_033")
    assert row["expected_answer"] == "8/3"  # mean 5, squared deviations sum 16, 16/6
    tool = evaluate_math_query(row["query"])
    assert grade_math(row["expected_answer"], tool.result or "", row["query"]) is True


def test_solve_for_real_symbol_and_factor_form() -> None:
    assert evaluate_math_query("Solve 2**x = 128 for real x").result == "7"
    assert evaluate_math_query("Evaluate factor(x**3 - 8)").result == "(x - 2)*(x**2 + 2*x + 4)"
    assert evaluate_math_query("Calculate (3 + 4*I) * (3 - 4*I)").result == "25"


def test_gold_audit_and_dataset_locks_pass(monkeypatch: pytest.MonkeyPatch) -> None:
    from eval import check_gold

    monkeypatch.setattr("sys.argv", ["check_gold"])
    assert check_gold.main() == 0


def test_crag_reindexes_when_corpus_text_changes_with_same_doc_count(tmp_path: Path) -> None:
    import numpy as np

    from backend.app.config import load_config
    from backend.app.dag.crag import HybridCragRetriever

    def encoder(texts):  # deterministic stand-in for the embedding model
        return [np.array([len(t) % 7 + 1.0, 1.0, 2.0], dtype=np.float32) for t in texts]

    corpus = tmp_path / "corpus.jsonl"
    doc = {"doc_id": "doc_01", "title": "T", "domain": "d", "text": "old text"}
    corpus.write_text(json.dumps(doc) + "\n", encoding="utf-8")
    cfg = load_config()
    crag = HybridCragRetriever(config=cfg, qdrant_path=tmp_path / "q", corpus_path=corpus, encoder=encoder)
    crag.close()

    corpus.write_text(json.dumps({**doc, "text": "new text"}) + "\n", encoding="utf-8")
    crag = HybridCragRetriever(config=cfg, qdrant_path=tmp_path / "q", corpus_path=corpus, encoder=encoder)
    try:
        payload = crag.client.retrieve(crag.collection_name, ids=[1], with_payload=True)[0].payload
        assert payload["text"] == "new text"
    finally:
        crag.close()


def test_live_smoke_false_negatives_are_fixed_without_loosening_wrong_answers() -> None:
    # Seen in the 2026-12-06 live smoke run: correct answers that the grader rejected.
    assert grade_math("72", "The least common multiple of 24 and 36 is **72**.") is True
    assert grade_math("21", "The greatest common divisor of 462 and 1071 is 21.") is True
    gold = "RRF (k=60) ranks dense/sparse candidates; chunks scoring < 0.45 are graded Incorrect"
    ans = ("RRF combines dense and sparse candidates into one ranked list (k = 60). Any chunk whose score "
           "falls below 0.45 is labeled Incorrect.")
    assert grade_rag(gold, ans) is True
    # ...while wrong values in the same shapes still fail.
    assert grade_math("72", "The least common multiple of 24 and 36 is **48**.") is False
    assert grade_math("64", "It is not **64**.") is False
    assert grade_rag(gold, ans.replace("0.45", "0.5")) is False



def test_model_typography_is_normalised_but_wrong_answers_still_fail() -> None:
    # Seen in the 2026-12-06 live run: narrow no-break spaces, non-breaking hyphens, thin-space digit
    # groups, LaTeX \boxed{} and digits inside identifiers made correct answers fail.
    assert grade_factual("Alexander Fleming", "Alexander Fleming discovered penicillin in 1928.") is True
    assert grade_factual("O negative", "The universal donor type is **O‑negative (O‑)**.") is True
    assert grade_factual("32", "An IPv4 address consists of **32 bits**.") is True
    assert grade_factual("299792", "About **299 792 km/s**.") is True
    assert grade_factual("Atomicity, Consistency, Isolation, Durability",
                         "- **Atomicity**\n- **Consistency**\n- **Isolation**\n- **Durability**") is True
    assert grade_math("63", "A = 7 * 9 = 63 cm^2\n$$\\boxed{63\\ \\text{cm}^2}$$") is True
    assert grade_rag("20 Hz; within 72 operating hours", "Sampled at **20 Hz**; swap within **72 hours**.") is True
    assert grade_rag("4,000 meters; syntactic foam", "Rated to **4,000 m**; syntactic foam gives ascent.") is True
    assert grade_rag("8,192 frames; replay from latest CRC32C footer",
                     "8,192 frames; it replays from the latest CRC32C footer.") is True
    # ...and the same shapes with wrong content still fail.
    assert grade_factual("Alexander Fleming", "It was not Alexander Fleming.") is False
    assert grade_factual("Atomicity, Consistency, Isolation, Durability", "Atomicity and Consistency") is False
    assert grade_factual("32", "An IPv4 address consists of **64 bits**.") is False
    assert grade_rag("20 Hz; within 72 operating hours", "Sampled at 20 Hz; swap within 48 hours.") is False
    assert grade_rag("4,000 meters; syntactic foam", "Rated to 3,000 m; syntactic foam.") is False


# Correct answers from the 2026-12-06 live run that the grader rejected only because of LaTeX/Unicode notation.
@pytest.mark.parametrize(
    ("expected", "answer", "query"),
    [
        ("9*exp(3*x)", "$$\\frac{d^2}{dx^2} e^{3x} = 9e^{3x}$$", ""),
        ("25", "$$9 - 16i^2 = 9 + 16 = \\boxed{25}$$\n\nThe imaginary terms cancel out.", ""),
        ("x + 4", "### Result\n\n$$\\boxed{x + 4} \\quad (x \\neq 4)$$", ""),
        ("x + 4", "\\[\n= x+4 \\qquad\\text{for } x\\neq 4.\n\\]", ""),
        ("9*sqrt(2)", "**9\u221a2**\n\n- 6\u221a2 + 3\u221a2 = **9\u221a2**", ""),
        ("9*sqrt(2)", "\\[\n\\sqrt{72}+\\sqrt{18}=6\\sqrt2+3\\sqrt2=9\\sqrt2.\n\\]", ""),
        ("7", "**x = 7**\n\nSince 128 = 2\u2077, we have 2\u02e3 = 2\u2077, so **x = 7**.", ""),
        ("-sin(x)**2 + cos(x)**2", "$$= \\boxed{\\cos 2x}$$\n\n**Quick check:** \u00bd \u00b7 2 cos 2x = cos 2x.", ""),
        ("tan(x)**2 + 1", "3. Apply the identity: $1 + \\tan^2 x = \\sec^2 x$", ""),
        ("8/3", "$$\\sigma^2 = \\frac{16}{6} = \\boxed{\\tfrac{8}{3} \\approx 2.667}$$", ""),
        ("-1/(2*(x + 1)) + 1/(2*(x - 1))",
         "$$\\boxed{\\frac{1}{x^2-1} = \\frac{1}{2(x-1)} - \\frac{1}{2(x+1)}}$$",
         "Find the partial fraction decomposition of 1 / (x**2 - 1)"),
        ("1 + x + x**2/2 + x**3/6", "$$e^x \\approx 1 + x + \\frac{x^2}{2} + \\frac{x^3}{6}$$", ""),
        ("1 + x + x**2/2 + x**3/6", "\\[\ne^{x}=1 + x + \\frac{x^{2}}{2} + \\frac{x^{3}}{6} + O(x^{4}).\n\\]", ""),
        ("{-2: 1, 5: 1}", "The eigenvalues are **5** and **\u22122**.\n\nThe matrix is already diagonal.", ""),
        ("63", "**Area = \u00bd \u00d7 base \u00d7 height = \u00bd \u00d7 14 \u00d7 9 = 63 cm\u00b2**", ""),
        ("{x: 4, y: 3}", "3x = 12\n**x = 4**\n\n4 \u2212 y = 1\n**y = 3**\n\n**Check:** 2(4) + 3 = 11 \u2713", ""),
        ("4", "| **4** | **12** | **1** |\n\n$$\\boxed{4}$$\n\n**Verification:** 3 \u00d7 4 = 12 \u2261 1 (mod 11)", ""),
        ("x <= 6", "**Solution:** \\(x \\le 6\\)\u2003or in interval notation \\((-\\infty,\\,6]\\).", ""),
        ("(x - 2)*(x**2 + 2*x + 4)",
         "\\[\nx^{3}-8 \\;=\\; (x-2)\\bigl(x^{2}+2x+4\\bigr)\n\\]\n\n(Over the complex numbers it splits further.)",
         "Evaluate factor(x**3 - 8)"),
        ("324000", "= 450 \u00d7 720\n= **324,000 requests**.", ""),
    ],
)
def test_latex_and_unicode_math_notation_is_understood(expected: str, answer: str, query: str) -> None:
    assert grade_math(expected, answer, query) is True


# The same notations carrying a wrong value or form must still fail.
@pytest.mark.parametrize(
    ("expected", "answer", "query"),
    [
        ("9*exp(3*x)", "$$\\frac{d^2}{dx^2} e^{3x} = 3e^{3x}$$", ""),
        ("25", "$$\\boxed{7}$$\n\nThe imaginary terms cancel out.", ""),
        ("8/3", "$$\\boxed{\\tfrac{16}{5} \\approx 3.2}$$", ""),
        ("8/3", "$$\\boxed{2.667}$$", ""),  # a rounded value is not the exact fraction
        ("32", "$$x = \\sqrt[5]{2} = 2^{1/5} \\approx 1.1487$$", ""),
        ("9*sqrt(2)", "**6\u221a2**", ""),
        ("7", "**x = 8**", ""),
        ("{x: 4, y: 3}", "**x = 4**\n**y = 2**", ""),
        ("x <= 6", "**Solution:** \\(x \\ge 6\\)", ""),
        ("1 + x + x**2/2 + x**3/6", "$$e^x \\approx 1 + x + \\frac{x^2}{2}$$", ""),
        ("(x - 2)*(x**2 + 2*x + 4)", "\\[\nx^{3}-8\n\\]", "Evaluate factor(x**3 - 8)"),
        ("-1/(2*(x + 1)) + 1/(2*(x - 1))", "$$\\boxed{\\frac{1}{x^2-1}}$$",
         "Find the partial fraction decomposition of 1 / (x**2 - 1)"),
        ("63", "**Area = 14 \u00d7 9 = 126 cm\u00b2**", ""),
    ],
)
def test_latex_and_unicode_math_with_wrong_values_fail(expected: str, answer: str, query: str) -> None:
    assert grade_math(expected, answer, query) is False
