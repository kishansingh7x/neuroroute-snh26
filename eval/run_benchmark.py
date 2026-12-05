"""Reproducible Phase 4 evaluation & 5-config ablation harness for NeuroRoute.

Evaluates strictly on the held-out eval/test.jsonl split across all 4 domains using backend/config.json
and .env (zero hardcoded model names, thresholds, or URLs).

Honesty rules (docs/Audit-2026-12-05.md, section 3):
* Answers are graded by eval/graders.py from the answer text alone. Rows without an objective gold
  (multimodal on synthetic fixtures) are reported as *not graded*, never as passed.
* Every run writes per-query outcomes (``outcomes_<config>.jsonl``) and provenance (git SHA, SHA-256 of
  config and dataset, models, mode) next to the summary, so any number can be traced to its rows.
* ``--mode mock`` is an offline pipeline smoke test. Its answers are echoes, so its accuracy is not a
  quality measure; mock runs write to eval/results/mock/ and never touch docs/Benchmarks.md.
* ``--no-failover`` makes every answer come from the model the configuration names (provider errors are
  recorded per row instead of being silently served by another model).
* Accuracy carries a 95% bootstrap confidence interval (seeded from the dataset seed).
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import hashlib
import json
import math
import os
import random
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Awaitable, Callable, Literal

import httpx

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.app.config import AppConfig, load_config
from backend.app.dag.crag import HybridCragRetriever
from backend.app.dag.executor import DagExecutor, DagServices
from backend.app.dag.gate import MultiSignalConfidenceGate
from backend.app.dag.math_tool import evaluate_math_query
from backend.app.dag.multimodal import MultimodalHandler
from backend.app.dag.verifier import CrossModelVerifier
from backend.app.gateway.cache import SemanticCache
from backend.app.gateway.providers import ProviderGateway
from backend.app.router.bandit import LinUCBBandit
from backend.app.router.onnx_clf import OnnxComplexityClassifier, ZeroLLMPreRouter
from backend.app.router.semantic import SemanticDomainRouter
from backend.app.schemas import InferRequest, MediaAttachment, PresetType
from backend.app.telemetry.otel import TelemetryRecorder
from eval.graders import grade

BenchmarkMode = Literal["mock", "live"]

CONFIG_ORDER = (
    "always_large_baseline",
    "always_large_with_tools",
    "router_only",
    "router_plus_tools",
    "full_neuroroute",
)

_DIRECT_PROMPT = "Provide a direct, accurate, concise answer."
_BOOTSTRAP_SAMPLES = 2000


@dataclass(slots=True)
class QueryOutcome:
    query_id: str
    domain: str
    passed: bool | None  # None = no objective gold for this row (not graded)
    pre_router_ms: float
    e2e_ms: float
    input_tokens: int
    output_tokens: int
    cost_usd: float
    cache_hit: bool
    hops_used: int
    execution_path: list[str]
    model: str
    answer: str = ""
    provider_failover: bool = False
    error: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)


def percentile(values: list[float], pct: float) -> float:
    """Compute linear-interpolated percentile in ms."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return round(ordered[0], 3)
    k = (len(ordered) - 1) * (pct / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return round(ordered[int(k)], 3)
    return round(ordered[f] + (ordered[c] - ordered[f]) * (k - f), 3)


def bootstrap_ci(flags: list[bool], seed: int, samples: int = _BOOTSTRAP_SAMPLES) -> tuple[float, float] | None:
    """95% percentile-bootstrap interval for a pass rate, in percent."""
    n = len(flags)
    if n == 0:
        return None
    rng = random.Random(seed)
    rates = sorted(sum(flags[rng.randrange(n)] for _ in range(n)) / n * 100.0 for _ in range(samples))
    return round(rates[int(0.025 * samples)], 2), round(rates[int(0.975 * samples) - 1], 2)


def evaluate_outcome(row: dict[str, Any], answer: str) -> bool | None:
    """Grade one answer strictly from its text (gate results never count as correctness)."""
    return grade(row, answer)


def compute_token_breakdown(outcomes: list[QueryOutcome]) -> dict[str, dict[str, Any]]:
    """Summarize tokens, latency, and cost across Cold Miss, Warm Cache Hit, and SymPy Offload."""
    ok = [o for o in outcomes if o.error is None]
    total = len(ok)
    buckets: dict[str, list[QueryOutcome]] = {
        "cold_miss": [o for o in ok if not o.cache_hit and o.model != "sympy_ast"],
        "warm_cache_hit": [o for o in ok if o.cache_hit],
        "sympy_offload": [o for o in ok if not o.cache_hit and o.model == "sympy_ast"],
    }
    breakdown: dict[str, dict[str, Any]] = {}
    for label, group in buckets.items():
        gn = len(group)
        breakdown[label] = {
            "count": gn,
            "share_pct": round((gn / total) * 100.0, 2) if total else 0.0,
            "mean_input_tokens": round(sum(o.input_tokens for o in group) / gn, 1) if gn else 0.0,
            "mean_output_tokens": round(sum(o.output_tokens for o in group) / gn, 1) if gn else 0.0,
            "mean_total_tokens": round(sum(o.input_tokens + o.output_tokens for o in group) / gn, 1) if gn else 0.0,
            "mean_e2e_ms": round(sum(o.e2e_ms for o in group) / gn, 3) if gn else 0.0,
            "mean_cost_usd": round(sum(o.cost_usd for o in group) / gn, 6) if gn else 0.0,
        }
    return breakdown


def _accuracy_block(rows: list[QueryOutcome], seed: int) -> dict[str, Any]:
    graded = [bool(o.passed) for o in rows if o.passed is not None]
    answered = [bool(o.passed) for o in rows if o.passed is not None and o.error is None]
    gn = len(graded)
    return {
        "graded_count": gn,
        "not_graded_count": len(rows) - gn,
        "accuracy_pct": round(sum(graded) / gn * 100.0, 2) if gn else None,
        "accuracy_ci95": bootstrap_ci(graded, seed) if gn else None,
        # Same rows minus provider errors (an error is not a wrong answer; reported separately, never instead).
        "answered_graded_count": len(answered),
        "accuracy_excl_errors_pct": round(sum(answered) / len(answered) * 100.0, 2) if answered else None,
        "accuracy_excl_errors_ci95": bootstrap_ci(answered, seed) if answered else None,
    }


def compute_metrics(
    outcomes: list[QueryOutcome],
    domains: list[str],
    baseline_cost_usd: float | None = None,
    seed: int = 0,
) -> dict[str, Any]:
    """Aggregate per-domain and overall benchmark metrics from QueryOutcome records."""
    n = len(outcomes)
    pre_ms = [o.pre_router_ms for o in outcomes]
    e2e_ms = [o.e2e_ms for o in outcomes]
    total_in = sum(o.input_tokens for o in outcomes)
    total_out = sum(o.output_tokens for o in outcomes)
    total_cost = round(sum(o.cost_usd for o in outcomes), 6)
    cache_hits = sum(1 for o in outcomes if o.cache_hit)
    escalated_count = sum(1 for o in outcomes if o.hops_used > 1)

    cost_reduction_pct = 0.0
    if baseline_cost_usd and baseline_cost_usd > 0.0:
        cost_reduction_pct = round(((baseline_cost_usd - total_cost) / baseline_cost_usd) * 100.0, 2)

    per_domain: dict[str, dict[str, Any]] = {}
    for dom in domains:
        dom_rows = [o for o in outcomes if o.domain == dom]
        dn = len(dom_rows)
        dom_pre = [o.pre_router_ms for o in dom_rows]
        dom_e2e = [o.e2e_ms for o in dom_rows]
        per_domain[dom] = {
            "count": dn,
            **_accuracy_block(dom_rows, seed),
            "error_count": sum(1 for o in dom_rows if o.error),
            "mean_pre_router_ms": round(sum(dom_pre) / dn, 3) if dn else 0.0,
            "p50_pre_router_ms": percentile(dom_pre, 50.0),
            "p95_pre_router_ms": percentile(dom_pre, 95.0),
            "mean_e2e_ms": round(sum(dom_e2e) / dn, 3) if dn else 0.0,
            "p50_e2e_ms": percentile(dom_e2e, 50.0),
            "p95_e2e_ms": percentile(dom_e2e, 95.0),
            "escalation_rate_pct": round((sum(1 for o in dom_rows if o.hops_used > 1) / dn) * 100.0, 2) if dn else 0.0,
            "total_tokens": sum(o.input_tokens + o.output_tokens for o in dom_rows),
            "total_cost_usd": round(sum(o.cost_usd for o in dom_rows), 6),
            "cache_hit_rate_pct": round((sum(1 for o in dom_rows if o.cache_hit) / dn) * 100.0, 2) if dn else 0.0,
        }

    return {
        "count": n,
        **_accuracy_block(outcomes, seed),
        "error_count": sum(1 for o in outcomes if o.error),
        "provider_failover_count": sum(1 for o in outcomes if o.provider_failover),
        "mean_pre_router_ms": round(sum(pre_ms) / n, 3) if n else 0.0,
        "p50_pre_router_ms": percentile(pre_ms, 50.0),
        "p95_pre_router_ms": percentile(pre_ms, 95.0),
        "mean_e2e_ms": round(sum(e2e_ms) / n, 3) if n else 0.0,
        "p50_e2e_ms": percentile(e2e_ms, 50.0),
        "p95_e2e_ms": percentile(e2e_ms, 95.0),
        "escalation_rate_pct": round((escalated_count / n) * 100.0, 2) if n else 0.0,
        "mean_hops": round(sum(o.hops_used for o in outcomes) / n, 3) if n else 0.0,
        "total_input_tokens": total_in,
        "total_output_tokens": total_out,
        "total_tokens": total_in + total_out,
        "total_cost_usd": total_cost,
        "cost_reduction_pct": cost_reduction_pct,
        "cache_hit_rate_pct": round((cache_hits / n) * 100.0, 2) if n else 0.0,
        "token_breakdown": compute_token_breakdown(outcomes),
        "per_domain": per_domain,
    }


def _build_mock_client(cfg: AppConfig) -> httpx.AsyncClient:
    """Deterministic offline MockTransport reading provider URLs from backend/config.json."""
    groq_url = cfg.providers["groq"].base_url
    gemini_url = cfg.providers["google_ai_studio"].base_url
    nim_url = cfg.providers["nvidia_nim"].base_url

    async def mock_handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "audio/transcriptions" in url:
            return httpx.Response(
                200,
                json={"text": "Transcribed audio telemetry: nominal operating parameters."},
            )
        if url.startswith(groq_url) or url.startswith(nim_url):
            body = json.loads(request.content.decode("utf-8"))
            model = str(body.get("model", ""))
            messages = body.get("messages", [])
            user_msg = str(messages[-1].get("content", "")) if messages else ""
            in_toks = max(16, len(user_msg.split()) * 2)
            # Echo retrieved CRAG context when present so RAG grounding is genuinely tested
            if "Context:\n" in user_msg:
                ctx_part = user_msg.split("Context:\n", 1)[1].split("\n\nQuestion:", 1)[0]
                reply = f"Grounded [{model}]: {ctx_part[:220]}"
            else:
                reply = f"Direct [{model}]: processed query ({len(user_msg)} chars)."
            out_toks = max(10, len(reply.split()) * 2)
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": reply}}],
                    "usage": {"prompt_tokens": in_toks, "completion_tokens": out_toks},
                },
            )
        if url.startswith(gemini_url):
            raw = request.content.decode("utf-8")
            in_toks = max(24, len(raw) // 12)
            if "verifier" in raw.lower():
                text = '{"verdict": "PASS", "issues": [], "revised_answer": ""}'
            else:
                text = "Visual inspection complete: no critical anomalies detected."
            out_toks = max(12, len(text.split()) * 2)
            return httpx.Response(
                200,
                json={
                    "candidates": [{"content": {"parts": [{"text": text}]}}],
                    "usageMetadata": {"promptTokenCount": in_toks, "candidatesTokenCount": out_toks},
                },
            )
        return httpx.Response(404, json={"error": "unhandled_mock_url"})

    return httpx.AsyncClient(transport=httpx.MockTransport(mock_handler))


def _build_valid_wav_b64() -> str:
    import io, struct, wave
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(struct.pack("<" + "h" * 8000, *([0] * 8000)))
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _build_valid_png_b64() -> str:
    import struct, zlib
    w, h = 16, 16
    raw = b"".join(b"\x00" + (b"\x40\x80\xc0" * w) for _ in range(h))
    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")
    return base64.b64encode(png).decode("ascii")


_VALID_WAV_B64 = _build_valid_wav_b64()
_VALID_PNG_B64 = _build_valid_png_b64()


def _media_for_row(row: dict[str, Any]) -> MediaAttachment | None:
    mime = row.get("media_mime")
    if not mime:
        return None
    if str(mime).startswith("audio/"):
        return MediaAttachment(mime_type="audio/wav", data_base64=_VALID_WAV_B64)
    return MediaAttachment(mime_type="image/png", data_base64=_VALID_PNG_B64)


def _tier_for_router_only(recommended_node: str) -> str:
    if recommended_node == "tier_1_small":
        return "tier_1_small"
    if recommended_node == "tier_3_frontier":
        return "tier_3_frontier"
    return "tier_2_mid"


RowFn = Callable[[dict[str, Any]], Awaitable[QueryOutcome]]


async def _run_rows(rows: list[dict[str, Any]], row_fn: RowFn) -> list[QueryOutcome]:
    """Run one configuration row by row; a failing row is recorded as an error, never dropped or passed."""
    outcomes: list[QueryOutcome] = []
    for row in rows:
        t0 = time.perf_counter()
        try:
            outcome = await row_fn(row)
        except Exception as exc:  # noqa: BLE001 - every failure becomes a visible, failed row
            code = getattr(exc, "code", type(exc).__name__)
            kind = getattr(exc, "kind", "")
            detail = str(getattr(exc, "message", "") or exc)[:300]  # already key-redacted by the gateway
            outcome = QueryOutcome(
                query_id=str(row["id"]),
                domain=str(row["domain"]),
                passed=None if grade(row, "x") is None else False,
                pre_router_ms=0.0,
                e2e_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                input_tokens=0,
                output_tokens=0,
                cost_usd=0.0,
                cache_hit=False,
                hops_used=0,
                execution_path=["error"],
                model="",
                error=f"{code}:{kind}" if kind else str(code),
                extra={"error_detail": detail},
            )
        outcomes.append(outcome)
    return outcomes


def _direct_outcome(row: dict[str, Any], resp: Any, e2e_ms: float, pre_ms: float, path: list[str]) -> QueryOutcome:
    answer = resp.text or ""
    return QueryOutcome(
        query_id=str(row["id"]),
        domain=str(row["domain"]),
        passed=evaluate_outcome(row, answer),
        pre_router_ms=pre_ms,
        e2e_ms=e2e_ms,
        input_tokens=resp.input_tokens,
        output_tokens=resp.output_tokens,
        cost_usd=resp.cost_usd,
        cache_hit=False,
        hops_used=1,
        execution_path=path,
        model=resp.model,
        answer=answer,
        provider_failover=bool(getattr(resp, "provider_failover", False)),
    )


async def _run_always_large(
    rows: list[dict[str, Any]],
    cfg: AppConfig,
    gateway: ProviderGateway,
) -> list[QueryOutcome]:
    frontier_model = cfg.tier_routing["tier_3_frontier"]

    async def row_fn(row: dict[str, Any]) -> QueryOutcome:
        t0 = time.perf_counter()
        resp = await gateway.generate(
            model_id=frontier_model,
            messages=[
                {"role": "system", "content": _DIRECT_PROMPT},
                {"role": "user", "content": str(row["query"])},
            ],
        )
        return _direct_outcome(row, resp, round((time.perf_counter() - t0) * 1000.0, 3), 0.0, ["tier_3_frontier"])

    return await _run_rows(rows, row_fn)


async def _run_always_large_with_tools(
    rows: list[dict[str, Any]],
    cfg: AppConfig,
    gateway: ProviderGateway,
    crag: HybridCragRetriever,
    multimodal: MultimodalHandler,
) -> list[QueryOutcome]:
    """Fair non-routing agent baseline: always uses tier_3_frontier + SymPy + CRAG + Multimodal (no router/bandit/cache)."""
    frontier_model = cfg.tier_routing["tier_3_frontier"]

    async def row_fn(row: dict[str, Any]) -> QueryOutcome:
        t0 = time.perf_counter()
        query = str(row["query"])
        media = _media_for_row(row)
        total_in = 0
        total_out = 0
        total_cost = 0.0
        failover = False
        path: list[str] = []
        used_model = frontier_model
        answer = ""

        async def llm(messages: list[dict[str, str]]) -> str:
            nonlocal total_in, total_out, total_cost, used_model, failover
            resp = await gateway.generate(model_id=frontier_model, messages=messages)
            total_in += resp.input_tokens
            total_out += resp.output_tokens
            total_cost += resp.cost_usd
            used_model = resp.model
            failover = failover or bool(getattr(resp, "provider_failover", False))
            return resp.text or ""

        if media is not None:
            is_audio = media.mime_type.startswith("audio/")
            path.append("multimodal_audio" if is_audio else "multimodal_vision")
            mm_res = await multimodal.process(query, media)
            total_in += mm_res.input_tokens
            total_out += mm_res.output_tokens
            total_cost += mm_res.cost_usd
            used_model = mm_res.model
            if is_audio:
                path.append("tier_3_frontier")
                answer = await llm(
                    [
                        {"role": "system", "content": "Answer concisely using the audio transcript."},
                        {"role": "user", "content": f"Query: {query}\nTranscript: {mm_res.text}"},
                    ]
                )
            else:
                answer = mm_res.text or ""
        else:
            math_res = await asyncio.to_thread(evaluate_math_query, query)
            if math_res.ok and math_res.result is not None:
                path.append("math_tool")
                answer = math_res.result
                used_model = "sympy_ast"
            else:
                crag_res = await asyncio.to_thread(crag.retrieve_and_grade, query)
                if crag_res.grade != "Incorrect":
                    path.extend(["crag_rag", "tier_3_frontier"])
                    messages = [
                        {
                            "role": "system",
                            "content": "Answer strictly from the retrieved context below. Be concise and exact.",
                        },
                        {"role": "user", "content": f"Context:\n{crag_res.format_context()}\n\nQuestion: {query}"},
                    ]
                else:
                    path.append("tier_3_frontier")
                    messages = [
                        {"role": "system", "content": _DIRECT_PROMPT},
                        {"role": "user", "content": query},
                    ]
                answer = await llm(messages)

        return QueryOutcome(
            query_id=str(row["id"]),
            domain=str(row["domain"]),
            passed=evaluate_outcome(row, answer),
            pre_router_ms=0.0,
            e2e_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            input_tokens=total_in,
            output_tokens=total_out,
            cost_usd=round(total_cost, 8),
            cache_hit=False,
            hops_used=1,
            execution_path=path,
            model=used_model,
            answer=answer,
            provider_failover=failover,
        )

    return await _run_rows(rows, row_fn)


async def _run_router_only(
    rows: list[dict[str, Any]],
    cfg: AppConfig,
    pre_router: ZeroLLMPreRouter,
    gateway: ProviderGateway,
) -> list[QueryOutcome]:
    async def row_fn(row: dict[str, Any]) -> QueryOutcome:
        t0 = time.perf_counter()
        pre = await asyncio.to_thread(pre_router.route, str(row["query"]), _media_for_row(row))
        tier = _tier_for_router_only(pre.recommended_node)
        resp = await gateway.generate(
            model_id=cfg.tier_routing[tier],
            messages=[
                {"role": "system", "content": _DIRECT_PROMPT},
                {"role": "user", "content": str(row["query"])},
            ],
        )
        return _direct_outcome(
            row,
            resp,
            round((time.perf_counter() - t0) * 1000.0, 3),
            pre.pre_router_ms,
            [f"router:{pre.router_source}", tier],
        )

    return await _run_rows(rows, row_fn)


async def _run_dag_config(
    rows: list[dict[str, Any]],
    executor: DagExecutor,
    preset: PresetType,
) -> list[QueryOutcome]:
    async def row_fn(row: dict[str, Any]) -> QueryOutcome:
        req = InferRequest(query=str(row["query"]), preset=preset, media=_media_for_row(row), stream=False)
        resp = await executor.run_sync(req)
        return QueryOutcome(
            query_id=str(row["id"]),
            domain=str(row["domain"]),
            passed=evaluate_outcome(row, resp.answer),
            pre_router_ms=resp.telemetry.pre_router_ms,
            e2e_ms=resp.telemetry.total_latency_ms,
            input_tokens=resp.telemetry.input_tokens,
            output_tokens=resp.telemetry.output_tokens,
            cost_usd=resp.telemetry.cost_usd,
            cache_hit=resp.cache_hit,
            hops_used=resp.hops_used,
            execution_path=resp.execution_path,
            model=resp.telemetry.gen_ai_request_model,
            answer=resp.answer,
            provider_failover=resp.provider_failover,
            extra={"gate_passed": resp.confidence_gate.passed, "truncated": resp.telemetry.truncated},
        )

    return await _run_rows(rows, row_fn)


def load_test_dataset(cfg: AppConfig, limit: int | None = None) -> list[dict[str, Any]]:
    """Load strictly the held-out eval/test.jsonl dataset."""
    test_path = cfg.resolve_path(cfg.dataset.test_path)
    rows = [json.loads(line) for line in test_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if limit is not None and limit > 0 and limit < len(rows):
        domains = list(cfg.dataset.domains)
        per_dom = max(1, limit // len(domains))
        sampled: list[dict[str, Any]] = []
        for dom in domains:
            dom_rows = [r for r in rows if r.get("domain") == dom]
            sampled.extend(dom_rows[:per_dom])
        return sampled[:limit]
    return rows


def _fmt_acc(m: dict[str, Any]) -> str:
    if m.get("accuracy_pct") is None:
        return "not graded"
    ci = m.get("accuracy_ci95")
    ci_txt = f" [{ci[0]:.1f}–{ci[1]:.1f}]" if ci else ""
    return f"{m['accuracy_pct']:.2f}%{ci_txt} (n={m['graded_count']})"


def _fmt_acc_excl(m: dict[str, Any]) -> str:
    if m.get("accuracy_excl_errors_pct") is None:
        return "not graded"
    ci = m.get("accuracy_excl_errors_ci95")
    ci_txt = f" [{ci[0]:.1f}–{ci[1]:.1f}]" if ci else ""
    return f"{m['accuracy_excl_errors_pct']:.2f}%{ci_txt} (n={m['answered_graded_count']})"


def render_benchmarks_markdown(report: dict[str, Any]) -> str:
    """Format Obsidian-compatible Markdown tables from a report (numbers only from the report itself)."""
    meta = report["metadata"]
    configs = report["configurations"]
    domains = meta["domains"]
    full_cfg = configs["full_neuroroute"]

    lines: list[str] = [
        "---",
        "title: NeuroRoute Benchmark & Ablation Report",
        "aliases:",
        "  - Benchmarks",
        "  - Ablation Study",
        "tags:",
        "  - neuroroute",
        "  - benchmark",
        "  - ablation",
        f"mode: {meta['mode']}",
        f"git_sha: {meta['provenance']['git_sha']}",
        f"updated: {meta['generated_at'][:10]}",
        "---",
        "",
        "# NeuroRoute Benchmark & Ablation Report",
        "",
        "> [!info] Provenance",
        f"> Generated by `eval/run_benchmark.py` at `{meta['generated_at']}` in **`{meta['mode']}`** mode, preset "
        f"`{meta['preset']}`, failover {'**allowed**' if meta['allow_failover'] else '**disabled** (strict)'}. "
        f"Dataset `{meta['test_path']}` ({meta['total_queries']} rows, sha256 `{meta['provenance']['test_sha256'][:12]}`), "
        f"config sha256 `{meta['provenance']['config_sha256'][:12]}`, git `{meta['provenance']['git_sha'][:10]}`"
        f"{' (dirty)' if meta['provenance']['git_dirty'] else ''}. Per-query rows: `{meta['outcomes_dir']}`.",
        "",
        "> [!warning] How to read accuracy",
        "> Graded by `eval/graders.py` from the answer text only (SymPy value equivalence for math, word-boundary "
        "and negation-guarded matching for facts, every required fact for RAG). Multimodal rows use synthetic "
        "fixtures with no objective gold and are **not graded**. Brackets are 95% bootstrap intervals.",
        "",
    ]
    if meta["mode"] == "mock":
        lines += [
            "> [!caution] Mock mode",
            "> Offline smoke test: model answers are echoes from a mock transport, so accuracy and cost here say "
            "nothing about answer quality.",
            "",
        ]
    lines += [
        "## 1. Overall 5-Configuration Ablation Summary",
        "",
        "| Configuration | Accuracy [95% CI] | Accuracy excl. provider errors | Errors | Failovers | Mean Pre-Router (ms) | P95 Pre-Router (ms) | P50 E2E (ms) | P95 E2E (ms) | Escalation | Total Tokens | Cost (USD) | Cost vs Baseline | Cache Hit |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in CONFIG_ORDER:
        m = configs[name]
        lines.append(
            f"| `{name}` | {_fmt_acc(m)} | {_fmt_acc_excl(m)} | {m['error_count']} | {m['provider_failover_count']} | "
            f"{m['mean_pre_router_ms']:.3f} | {m['p95_pre_router_ms']:.3f} | {m['p50_e2e_ms']:.1f} | {m['p95_e2e_ms']:.1f} | "
            f"{m['escalation_rate_pct']:.1f}% | {m['total_tokens']:,} | ${m['total_cost_usd']:.6f} | "
            f"{-m['cost_reduction_pct']:+.1f}% | {m['cache_hit_rate_pct']:.1f}% |"
        )

    lines.extend(["", "## 2. Per-Domain Breakdown", ""])
    for dom in domains:
        lines.extend(
            [
                f"### Domain: `{dom}`",
                "",
                "| Configuration | Queries | Accuracy [95% CI] | Errors | Mean Pre-Router (ms) | P50 E2E (ms) | P95 E2E (ms) | Escalation | Tokens | Cost (USD) |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for name in CONFIG_ORDER:
            dm = configs[name]["per_domain"][dom]
            lines.append(
                f"| `{name}` | {dm['count']} | {_fmt_acc(dm)} | {dm['error_count']} | {dm['mean_pre_router_ms']:.3f} | "
                f"{dm['p50_e2e_ms']:.1f} | {dm['p95_e2e_ms']:.1f} | {dm['escalation_rate_pct']:.1f}% | "
                f"{dm['total_tokens']:,} | ${dm['total_cost_usd']:.6f} |"
            )
        lines.append("")

    warm_tb = full_cfg.get("warm_workload_token_breakdown", {})
    if warm_tb:
        lines.extend(
            [
                f"## 3. Execution-Path Breakdown (`full_neuroroute`, {full_cfg['warm_workload_queries']} requests incl. "
                f"{full_cfg['warm_workload_queries'] - full_cfg['count']} exact repeats; cache hit rate "
                f"{full_cfg['warm_workload_cache_hit_rate_pct']:.1f}%)",
                "",
                "| Execution Path | Requests | Share | Mean Input Tokens | Mean Output Tokens | Mean E2E (ms) | Mean Cost (USD) |",
                "|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for key, label in (
            ("cold_miss", "Cold miss (LLM / CRAG / multimodal)"),
            ("warm_cache_hit", "Cache hit (SQLite)"),
            ("sympy_offload", "SymPy offload (local AST)"),
        ):
            sb = warm_tb.get(key, {})
            lines.append(
                f"| {label} | {sb.get('count', 0)} | {sb.get('share_pct', 0.0):.1f}% | "
                f"{sb.get('mean_input_tokens', 0.0):.1f} | {sb.get('mean_output_tokens', 0.0):.1f} | "
                f"{sb.get('mean_e2e_ms', 0.0):.1f} | ${sb.get('mean_cost_usd', 0.0):.6f} |"
            )
        lines.append("")

    return "\n".join(lines)


def summarize_configurations(
    results: dict[str, list[QueryOutcome]],
    repeat_outcomes: list[QueryOutcome],
    domains: list[str],
    seed: int,
) -> dict[str, Any]:
    baseline_metrics = compute_metrics(results["always_large_baseline"], domains, None, seed)
    baseline_cost = float(baseline_metrics["total_cost_usd"])
    configurations: dict[str, Any] = {"always_large_baseline": baseline_metrics}
    for name in CONFIG_ORDER[1:]:
        configurations[name] = compute_metrics(results[name], domains, baseline_cost, seed)
    warm_combined = results["full_neuroroute"] + repeat_outcomes
    configurations["full_neuroroute"].update(
        {
            "warm_workload_cache_hit_rate_pct": round(
                sum(1 for o in warm_combined if o.cache_hit) / max(1, len(warm_combined)) * 100.0, 2
            ),
            "warm_workload_queries": len(warm_combined),
            "warm_workload_token_breakdown": compute_token_breakdown(warm_combined),
        }
    )
    return configurations


def rescore(out_dir: Path, output_md: Path | None = None, output_ui_json: Path | None = None) -> dict[str, Any]:
    """Rebuild a report from saved per-query rows with the current graders (no API calls).

    Answers, latencies, tokens and errors are taken unchanged from outcomes_<config>.jsonl; only the
    pass/fail grade is recomputed. The metadata records that the report was rescored and when.
    """
    report = json.loads((out_dir / "benchmark_report.json").read_text(encoding="utf-8"))
    cfg = load_config()
    gold = {
        r["id"]: r
        for r in map(json.loads, cfg.resolve_path(cfg.dataset.test_path).read_text(encoding="utf-8").splitlines())
    }

    def load(name: str) -> list[QueryOutcome]:
        rows = []
        for line in (out_dir / f"outcomes_{name}.jsonl").read_text(encoding="utf-8").splitlines():
            o = QueryOutcome(**json.loads(line))
            graded = grade(gold[o.query_id], o.answer)
            o.passed = graded if o.error is None or graded is None else False
            rows.append(o)
        return rows

    results = {name: load(name) for name in CONFIG_ORDER}
    repeats = load("full_neuroroute_repeats")
    meta = report["metadata"]
    report["configurations"] = summarize_configurations(results, repeats, meta["domains"], int(meta["bootstrap_seed"]))
    meta["rescored_at"] = datetime.now(timezone.utc).isoformat()
    meta["rescore_note"] = "pass/fail recomputed from saved answers with the current eval/graders.py"
    for name, outs in {**results, "full_neuroroute_repeats": repeats}.items():
        _write_outcomes(out_dir, name, outs)
    (out_dir / "benchmark_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (out_dir / "Benchmarks.md").write_text(render_benchmarks_markdown(report), encoding="utf-8")
    if (output_md or output_ui_json) and meta["mode"] == "mock":
        raise ValueError("Refusing to publish a mock run as the benchmark report (use --mode live).")
    if output_md is not None:
        output_md.write_text(render_benchmarks_markdown(report), encoding="utf-8")
    if output_ui_json is not None:
        output_ui_json.parent.mkdir(parents=True, exist_ok=True)
        output_ui_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git(*args: str) -> str:
    try:
        out = subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, timeout=10, check=False)
        return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def _provenance(cfg: AppConfig) -> dict[str, Any]:
    config_path = REPO_ROOT / "backend" / "config.json"
    return {
        "git_sha": _git("rev-parse", "HEAD") or "unknown",
        "git_dirty": bool(_git("status", "--porcelain", "--untracked-files=no")),
        "config_sha256": _sha256(config_path) if config_path.exists() else "unknown",
        "test_sha256": _sha256(cfg.resolve_path(cfg.dataset.test_path)),
        "calibration_sha256": _sha256(cfg.resolve_path(cfg.dataset.calibration_path)),
        "corpus_sha256": _sha256(cfg.resolve_path(cfg.dataset.corpus_path)),
        "python": sys.version.split()[0],
        "models": {tier: model for tier, model in cfg.tier_routing.items()},
    }


def _write_outcomes(out_dir: Path, name: str, outcomes: list[QueryOutcome]) -> None:
    with (out_dir / f"outcomes_{name}.jsonl").open("w", encoding="utf-8") as fh:
        for o in outcomes:
            fh.write(json.dumps(asdict(o), ensure_ascii=False) + "\n")


async def run_benchmark(
    *,
    mode: BenchmarkMode = "mock",
    preset: PresetType = "balanced",
    limit: int | None = None,
    allow_failover: bool = True,
    out_dir: Path | None = None,
    output_md: Path | None = None,
    output_ui_json: Path | None = None,
    max_retries: int | None = None,
    retry_budget_s: float | None = None,
    config: AppConfig | None = None,
) -> dict[str, Any]:
    """Execute all 5 ablation configurations and persist summary, per-query rows and provenance."""
    cfg = (config or load_config()).model_copy(deep=True)
    if mode == "mock":
        os.environ.setdefault("GROQ_API_KEY", "mock-groq-key")
        os.environ.setdefault("GEMINI_API_KEY", "mock-gemini-key")
        os.environ.setdefault("NVIDIA_API_KEY", "mock-nvidia-key")
        # Offline mock transport does not hit live rate limits; disable wall-clock TPM sleep in mock mode
        for prov in cfg.providers.values():
            prov.tpm_enabled = False
            prov.rpm_limit = None

    # Benchmark-only retry policy (serving keeps config's fast-fail values). Retry waits are part of the
    # measured e2e latency, and rows that still fail are recorded as errors, never dropped.
    for prov in cfg.providers.values():
        if max_retries is not None:
            prov.max_retries = max_retries
        if retry_budget_s is not None:
            prov.retry_budget_seconds = retry_budget_s
    seed = int(cfg.dataset.seed)
    rows = load_test_dataset(cfg, limit=limit)
    domains = list(cfg.dataset.domains)
    dest = out_dir or (REPO_ROOT / "eval" / "results" / mode)
    dest.mkdir(parents=True, exist_ok=True)

    client_ctx = _build_mock_client(cfg) if mode == "mock" else httpx.AsyncClient(
        timeout=httpx.Timeout(60.0, connect=5.0)
    )

    with tempfile.TemporaryDirectory(prefix="neuroroute_bench_", ignore_cleanup_errors=True) as tmp_dir:
        tmp_path = Path(tmp_dir)
        db_tools = tmp_path / "tools_traces.db"
        db_full = tmp_path / "full_traces.db"

        sem = SemanticDomainRouter(config=cfg)
        sem.fit_calibration(cfg.resolve_path(cfg.dataset.calibration_path))
        onnx_clf = OnnxComplexityClassifier(config=cfg)
        pre_router = ZeroLLMPreRouter(config=cfg, semantic_router=sem, onnx_classifier=onnx_clf)
        pre_router.warmup()

        crag = HybridCragRetriever(config=cfg, encoder=sem.encoder)
        try:
            async with client_ctx as http_client:
                gateway = ProviderGateway(config=cfg, client=http_client, allow_failover=allow_failover)
                multimodal = MultimodalHandler(gateway=gateway, config=cfg)
                verifier = CrossModelVerifier(gateway=gateway, config=cfg)
                gate = MultiSignalConfidenceGate(config=cfg)

                def services(db: Path) -> DagServices:
                    return DagServices(
                        config=cfg,
                        gateway=gateway,
                        cache=SemanticCache(config=cfg, db_path=db),
                        telemetry=TelemetryRecorder(config=cfg, db_path=db),
                        pre_router=pre_router,
                        crag=crag,
                        bandit=LinUCBBandit(config=cfg, db_path=db),
                        gate=gate,
                        multimodal=multimodal,
                        verifier=verifier,
                    )

                results: dict[str, list[QueryOutcome]] = {}
                results["always_large_baseline"] = await _run_always_large(rows, cfg, gateway)
                results["always_large_with_tools"] = await _run_always_large_with_tools(
                    rows, cfg, gateway, crag, multimodal
                )
                results["router_only"] = await _run_router_only(rows, cfg, pre_router, gateway)
                tools_exec = DagExecutor(services(db_tools), enable_cache=False, enable_bandit=False)
                results["router_plus_tools"] = await _run_dag_config(rows, tools_exec, preset)
                full_exec = DagExecutor(services(db_full), enable_cache=True, enable_bandit=True)
                results["full_neuroroute"] = await _run_dag_config(rows, full_exec, preset)
                # Exact-repeat workload (every 4th query again) measures the cache only; reported separately.
                repeat_outcomes = await _run_dag_config(rows[::4], full_exec, preset)
        finally:
            crag.close()

    for name, outs in results.items():
        _write_outcomes(dest, name, outs)
    _write_outcomes(dest, "full_neuroroute_repeats", repeat_outcomes)

    configurations = summarize_configurations(results, repeat_outcomes, domains, seed)

    report: dict[str, Any] = {
        "metadata": {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "mode": mode,
            "preset": preset,
            "allow_failover": allow_failover,
            "retry_policy": {name: {"max_retries": prov.max_retries, "retry_budget_seconds": prov.retry_budget_seconds}
                             for name, prov in cfg.providers.items()},
            "test_path": cfg.dataset.test_path,
            "calibration_path": cfg.dataset.calibration_path,
            "total_queries": len(rows),
            "limit": limit,
            "domains": domains,
            "onnx_available": onnx_clf.available,
            "onnx_confidence_threshold": cfg.router.onnx_confidence_threshold,
            "frontier_model": cfg.tier_routing["tier_3_frontier"],
            "grader": "eval/graders.py",
            "bootstrap_samples": _BOOTSTRAP_SAMPLES,
            "bootstrap_seed": seed,
            "outcomes_dir": dest.relative_to(REPO_ROOT).as_posix() if dest.is_relative_to(REPO_ROOT) else str(dest),
            "provenance": _provenance(cfg),
        },
        "configurations": configurations,
    }

    (dest / "benchmark_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (dest / "Benchmarks.md").write_text(render_benchmarks_markdown(report), encoding="utf-8")
    if (output_md is not None or output_ui_json is not None) and mode == "mock":
        raise ValueError("Refusing to publish a mock run as the benchmark report (use --mode live).")
    if output_md is not None:
        output_md.parent.mkdir(parents=True, exist_ok=True)
        output_md.write_text(render_benchmarks_markdown(report), encoding="utf-8")
    if output_ui_json is not None:
        output_ui_json.parent.mkdir(parents=True, exist_ok=True)
        output_ui_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="NeuroRoute Phase 4 Ablation & Benchmark Harness")
    parser.add_argument("--mode", choices=("mock", "live"), default="mock")
    parser.add_argument("--preset", choices=("edge_low_latency", "balanced", "high_assurance"), default="balanced")
    parser.add_argument("--limit", type=int, default=None, help="Optional stratified query limit for smoke checks.")
    parser.add_argument(
        "--no-failover",
        action="store_true",
        help="Strict mode: never answer with a model other than the one the configuration names.",
    )
    parser.add_argument("--out-dir", type=Path, default=None, help="Default: eval/results/<mode>/")
    parser.add_argument(
        "--publish-md",
        type=Path,
        default=None,
        help="Also write the Markdown report here (e.g. docs/Benchmarks.md). Live mode only.",
    )
    parser.add_argument(
        "--publish-ui",
        type=Path,
        default=None,
        help="Also write the JSON report for the console's Benchmark view (frontend/public/benchmark.json). Live only.",
    )
    parser.add_argument(
        "--rescore",
        type=Path,
        default=None,
        help="Rebuild the report in this results dir from saved answers with current graders (no API calls).",
    )
    parser.add_argument("--max-retries", type=int, default=None, help="Override per-provider retries (benchmark only).")
    parser.add_argument(
        "--retry-budget", type=float, default=None, help="Override per-provider retry wait budget in seconds."
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    if args.rescore is not None:
        report = rescore(args.rescore, args.publish_md, args.publish_ui)
    else:
            report = asyncio.run(
            run_benchmark(
                mode=args.mode,
                preset=args.preset,
                limit=args.limit,
                allow_failover=not args.no_failover,
                out_dir=args.out_dir,
                output_md=args.publish_md,
                output_ui_json=args.publish_ui,
                max_retries=args.max_retries,
                retry_budget_s=args.retry_budget,
            )
        )
    for name in CONFIG_ORDER:
        m = report["configurations"][name]
        print(
            f"[{name}] acc={_fmt_acc(m)} | excl_errors={_fmt_acc_excl(m)} | errors={m['error_count']} | failovers={m['provider_failover_count']} | "
            f"pre_p50={m['p50_pre_router_ms']:.2f}ms | e2e_p50={m['p50_e2e_ms']:.1f}ms p95={m['p95_e2e_ms']:.1f}ms | "
            f"esc={m['escalation_rate_pct']:.1f}% | tokens={m['total_tokens']} | cost=${m['total_cost_usd']:.6f} | "
            f"cache={m['cache_hit_rate_pct']:.1f}%"
        )
    print(f"outputs: {report['metadata']['outcomes_dir']}")


if __name__ == "__main__":
    main()
