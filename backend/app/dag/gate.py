"""Multi-signal confidence gate combining tool exit code, schema validity, CRAG grade, and router margin."""

from __future__ import annotations

import re
from dataclasses import dataclass

from backend.app.config import AppConfig, get_config
from backend.app.schemas import ConfidenceGateResult, CragGrade, GateSignals, PresetType

# A standalone figure: not part of an identifier such as "X25519", "doc_07" or "gpt-oss-120b".
_NUMBER_RE = re.compile(r"(?<![A-Za-z_\d.,\-])\d+(?:[.,]\d+)*(?![A-Za-z_\d])")


def _numbers(text: str) -> set[float]:
    out: set[float] = set()
    for raw in _NUMBER_RE.findall(text or ""):
        try:
            out.add(float(raw.replace(",", "")))
        except ValueError:  # "1.2.3" version strings are not figures
            continue
    return out


def _derivable(value: float, allowed: list[float]) -> bool:
    """Multi-hop answers may combine two figures from the evidence (sum, difference, product)."""
    for i, a in enumerate(allowed):
        for b in allowed[i + 1 :]:
            for cand in (a + b, abs(a - b), a * b):
                if abs(cand - value) <= 1e-9 * max(1.0, abs(value)):
                    return True
    return False


def numbers_grounded(answer: str, context: str | None, query: str, min_ratio: float) -> bool | None:
    """Deterministic grounding check: numbers an answer states must come from the evidence or the question.

    Returns None when there is no retrieved context or the answer states no numbers (nothing to check).
    """
    if not context:
        return None
    # Markdown list markers ("1. ", "2) ") are formatting, not claims.
    stated = _numbers(re.sub(r"(?m)^\s*\d+[.)]\s+", "", answer))
    if not stated:
        return None
    allowed = _numbers(context) | _numbers(query)
    ordered = sorted(allowed)
    supported = sum(1 for n in stated if n in allowed or _derivable(n, ordered))
    return supported / len(stated) >= min_ratio


_TIER_ESCALATION: dict[str, str | None] = {
    "tier_1_small": "tier_2_mid",
    "tier_2_mid": "tier_3_frontier",
    "tier_3_frontier": None,
}


@dataclass(slots=True)
class GateEvaluation:
    passed: bool
    signals: GateSignals
    escalate_to: str | None
    confidence_gate: ConfidenceGateResult
    reason: str


class MultiSignalConfidenceGate:
    """Evaluates deterministic and retrieval verification signals without trusting LLM self-confidence."""

    def __init__(self, config: AppConfig | None = None) -> None:
        self.config = config or get_config()

    def evaluate(
        self,
        *,
        hop: int,
        answer: str,
        current_tier: str,
        preset: PresetType,
        router_margin: float,
        router_confidence: float = 1.0,
        tool_exit_code: int | None = None,
        crag_grade: CragGrade | None = None,
        truncated: bool = False,
        context: str | None = None,
        query: str = "",
        verifier_verdict: str | None = None,
    ) -> GateEvaluation:
        stripped = (answer or "").strip()
        grounded = numbers_grounded(stripped, context, query, self.config.gate.min_grounded_number_ratio)
        schema_valid = len(stripped) >= self.config.gate.min_answer_chars
        tool_ok = tool_exit_code is None or tool_exit_code == 0
        crag_ok = crag_grade in (None, "Correct", "Ambiguous")
        margin_ok = (
            router_margin >= self.config.gate.min_router_margin
            or (
                router_confidence >= self.config.router.semantic_threshold
                and router_margin >= self.config.gate.min_confident_margin
            )
        )

        # A REVISE from the independent verifier is a failed check; UNPARSED is no signal either way.
        verifier_ok = verifier_verdict != "REVISE"
        signals = GateSignals(
            schema_valid=schema_valid,
            tool_ok=tool_ok,
            crag_grade=crag_grade,
            margin=round(router_margin, 4),
            grounded=grounded,
            verifier_verdict=verifier_verdict,
        )

        # Unsafe AST/code injection (exit_code == 2) fails immediately with no LLM escalation
        if tool_exit_code == 2:
            return GateEvaluation(
                passed=False,
                signals=signals,
                escalate_to=None,
                confidence_gate=ConfidenceGateResult(
                    passed=False,
                    tool_exit_code=tool_exit_code,
                    schema_valid=schema_valid,
                    crag_grade=crag_grade,
                    router_margin=round(router_margin, 4),
                    grounded=grounded,
                    verifier_verdict=verifier_verdict,
                ),
                reason="unsafe_tool_rejected",
            )

        needs_escalation = (
            not schema_valid
            or truncated
            or not tool_ok
            or grounded is False
            or (not margin_ok and current_tier == "tier_1_small" and preset != "edge_low_latency")
        )

        next_tier = _TIER_ESCALATION.get(current_tier)
        can_escalate = hop < self.config.service.max_hops and next_tier is not None

        if needs_escalation and can_escalate:
            return GateEvaluation(
                passed=False,
                signals=signals,
                escalate_to=next_tier,
                confidence_gate=ConfidenceGateResult(
                    passed=False,
                    tool_exit_code=tool_exit_code,
                    schema_valid=schema_valid,
                    crag_grade=crag_grade,
                    router_margin=round(router_margin, 4),
                    grounded=grounded,
                    verifier_verdict=verifier_verdict,
                ),
                reason="escalate_on_gate_signal",
            )

        # At max_hops or when all required signals pass
        final_passed = (
            schema_valid and not truncated and tool_ok and crag_ok and grounded is not False and verifier_ok
        )
        return GateEvaluation(
            passed=final_passed,
            signals=signals,
            escalate_to=None,
            confidence_gate=ConfidenceGateResult(
                passed=final_passed,
                tool_exit_code=tool_exit_code,
                schema_valid=schema_valid,
                crag_grade=crag_grade,
                router_margin=round(router_margin, 4),
                grounded=grounded,
                verifier_verdict=verifier_verdict,
            ),
            reason="gate_passed" if final_passed else "max_hops_reached",
        )
