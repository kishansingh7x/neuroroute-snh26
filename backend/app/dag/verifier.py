"""Cross-model verifier for High-Assurance and high-risk execution paths."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

from backend.app.config import AppConfig, get_config
from backend.app.gateway.providers import ProviderGateway

_JSON_BLOCK_RE = re.compile(r"\{.*\}", re.DOTALL)


@dataclass(slots=True)
class VerificationResult:
    passed: bool
    # The answer returned to the user is always the generator's draft: a REVISE never silently swaps in the
    # verifier's text (often a smaller model); it fails the confidence gate instead and its issues are kept.
    final_answer: str
    issues: list[str]
    verifier_model: str
    verifier_provider: str
    input_tokens: int
    output_tokens: int
    latency_ms: float
    cost_usd: float
    provider_failover: bool
    failover_reason: str | None = None
    cost_is_estimated: bool = False
    attempt_count: int = 1
    queue_wait_ms: float = 0.0
    retry_wait_ms: float = 0.0
    service_ms: float = 0.0
    verdict: str = "UNPARSED"  # "PASS" | "REVISE" | "UNPARSED" (verifier gave no usable JSON verdict)
    revised_answer: str | None = None


class CrossModelVerifier:
    """Uses an independent provider/model to verify draft answers on high-assurance paths."""

    def __init__(self, gateway: ProviderGateway, config: AppConfig | None = None) -> None:
        self.gateway = gateway
        self.config = config or get_config()

    def select_verifier_model(self, generator_provider: str) -> str:
        """Pick an independent model on a different provider from backend/config.json."""
        preferred_keys = ["vision", "tier_2_mid", "nim_text_failover", "tier_3_frontier"]
        for key in preferred_keys:
            model_id = self.config.tier_routing.get(key)
            if model_id and model_id in self.config.models:
                if self.config.models[model_id].provider != generator_provider:
                    return model_id
        return self.config.tier_routing["tier_2_mid"]

    async def verify(
        self,
        *,
        query: str,
        draft_answer: str,
        generator_provider: str,
        context: str | None = None,
        preset: str | None = None,
    ) -> VerificationResult:
        verifier_model = self.select_verifier_model(generator_provider)
        ctx_block = f"\nVerified Context:\n{context}\n" if context else ""
        prompt = (
            "Verify the draft answer for factual consistency, completeness, and safety. "
            'Return strict JSON: {"verdict": "PASS" or "REVISE", "issues": [strings], "revised_answer": string}.\n'
            f"Query: {query}\n{ctx_block}"
            f"Draft Answer: {draft_answer}"
        )
        resp = await self.gateway.generate(
            model_id=verifier_model,
            messages=[
                {"role": "system", "content": "You are an impartial cross-model verifier. Reply with JSON only."},
                {"role": "user", "content": prompt},
            ],
            temperature=0.0,
            max_tokens=512,
            reasoning_effort=self.config.resolve_reasoning_effort(verifier_model, preset),
        )

        # Unparseable or unknown output is "no verdict", never an implicit PASS.
        verdict = "UNPARSED"
        issues: list[str] = []
        revised_answer: str | None = None

        match = _JSON_BLOCK_RE.search(resp.text or "")
        if match:
            try:
                parsed = json.loads(match.group(0))
            except json.JSONDecodeError:
                parsed = None
            if isinstance(parsed, dict):
                raw_verdict = str(parsed.get("verdict", "")).strip().upper()
                if raw_verdict in ("PASS", "REVISE"):
                    verdict = raw_verdict
                raw_issues = parsed.get("issues", [])
                if isinstance(raw_issues, list):
                    issues = [str(item) for item in raw_issues if item]
                revised = str(parsed.get("revised_answer", "") or "").strip()
                revised_answer = revised or None
        if verdict == "UNPARSED":
            issues = issues or ["verifier returned no usable verdict"]

        return VerificationResult(
            passed=verdict == "PASS",
            final_answer=draft_answer,
            issues=issues,
            verifier_model=resp.model,
            verifier_provider=resp.provider,
            input_tokens=resp.input_tokens,
            output_tokens=resp.output_tokens,
            latency_ms=resp.latency_ms,
            cost_usd=resp.cost_usd,
            provider_failover=resp.provider_failover,
            failover_reason=resp.failover_reason,
            cost_is_estimated=resp.cost_is_estimated,
            attempt_count=max(1, len(resp.attempts)),
            queue_wait_ms=resp.queue_wait_ms,
            retry_wait_ms=resp.retry_wait_ms,
            service_ms=resp.service_ms,
            verdict=verdict,
            revised_answer=revised_answer,
        )
