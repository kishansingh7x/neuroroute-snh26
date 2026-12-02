"""Multi-signal confidence gate combining tool exit code, schema validity, CRAG grade, and router margin."""

from __future__ import annotations

from dataclasses import dataclass

from backend.app.config import AppConfig, get_config
from backend.app.schemas import ConfidenceGateResult, CragGrade, GateSignals, PresetType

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
        tool_exit_code: int | None = None,
        crag_grade: CragGrade | None = None,
    ) -> GateEvaluation:
        stripped = (answer or "").strip()
        schema_valid = len(stripped) >= self.config.gate.min_answer_chars
        tool_ok = tool_exit_code is None or tool_exit_code == 0
        crag_ok = crag_grade is None or crag_grade == "Correct"
        margin_ok = router_margin >= self.config.gate.min_router_margin

        signals = GateSignals(
            schema_valid=schema_valid,
            tool_ok=tool_ok,
            crag_grade=crag_grade,
            margin=round(router_margin, 4),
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
                ),
                reason="unsafe_tool_rejected",
            )

        needs_escalation = (
            not schema_valid
            or not tool_ok
            or not crag_ok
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
                ),
                reason="escalate_on_gate_signal",
            )

        # At max_hops or when all required signals pass
        final_passed = schema_valid and tool_ok and (crag_grade != "Incorrect")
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
            ),
            reason="gate_passed" if final_passed else "max_hops_reached",
        )
