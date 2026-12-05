"""Phase 4 verification suite: evaluation harness (--mode mock), ablation metrics, and report schema."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from backend.app.config import load_config
from eval.run_benchmark import (
    CONFIG_ORDER,
    QueryOutcome,
    compute_metrics,
    evaluate_outcome,
    percentile,
    run_benchmark,
)


def test_ablation_metrics_and_percentile_calculations() -> None:
    assert percentile([], 95.0) == 0.0
    assert percentile([10.0], 95.0) == 10.0
    assert percentile([1.0, 2.0, 3.0, 4.0, 5.0], 95.0) == pytest.approx(4.8)

    domains = ["factual_qa", "rag_multihop", "math_symbolic", "multimodal_high_risk"]
    outcomes = [
        QueryOutcome("q1", "factual_qa", True, 5.0, 40.0, 20, 10, 0.0001, False, 1, ["tier_1_small"], "m1"),
        QueryOutcome("q2", "rag_multihop", True, 6.0, 80.0, 100, 20, 0.0002, False, 1, ["crag_rag"], "m2"),
        QueryOutcome("q3", "math_symbolic", True, 1.0, 12.0, 0, 0, 0.0, False, 1, ["math_tool"], "sympy_ast"),
        QueryOutcome("q4", "multimodal_high_risk", False, 8.0, 120.0, 80, 30, 0.0003, True, 0, ["cache"], "m3"),
    ]
    metrics = compute_metrics(outcomes, domains, baseline_cost_usd=0.0012)
    assert metrics["count"] == 4
    assert metrics["accuracy_pct"] == 75.0
    assert metrics["mean_pre_router_ms"] == pytest.approx(5.0)
    assert metrics["total_tokens"] == 260
    assert metrics["total_cost_usd"] == pytest.approx(0.0006)
    assert metrics["cost_reduction_pct"] == pytest.approx(50.0)
    assert metrics["cache_hit_rate_pct"] == pytest.approx(25.0)
    assert set(metrics["per_domain"].keys()) == set(domains)
    assert metrics["per_domain"]["math_symbolic"]["accuracy_pct"] == 100.0
    assert metrics["per_domain"]["multimodal_high_risk"]["cache_hit_rate_pct"] == 100.0

    assert metrics["graded_count"] == 4
    lo, hi = metrics["accuracy_ci95"]
    assert 0.0 <= lo <= 75.0 <= hi <= 100.0

    # Graders judge the answer text only; multimodal rows without objective gold are not graded.
    assert evaluate_outcome({"domain": "math_symbolic", "expected_answer": "7"}, "7") is True
    assert evaluate_outcome({"domain": "math_symbolic", "expected_answer": "7"}, "42") is False
    assert evaluate_outcome({"domain": "multimodal_high_risk", "expected_answer": "vision_x"}, "anything") is None


def test_not_graded_rows_are_excluded_from_accuracy() -> None:
    outcomes = [
        QueryOutcome("q1", "factual_qa", True, 1.0, 10.0, 1, 1, 0.0, False, 1, ["t"], "m"),
        QueryOutcome("q2", "multimodal_high_risk", None, 1.0, 10.0, 1, 1, 0.0, False, 1, ["t"], "m"),
    ]
    metrics = compute_metrics(outcomes, ["factual_qa", "multimodal_high_risk"])
    assert metrics["accuracy_pct"] == 100.0
    assert metrics["graded_count"] == 1 and metrics["not_graded_count"] == 1
    assert metrics["per_domain"]["multimodal_high_risk"]["accuracy_pct"] is None


@pytest.mark.asyncio
async def test_run_benchmark_mock_mode_and_report_schema(tmp_path: Path) -> None:
    cfg = load_config()
    out_dir = tmp_path / "mock"

    report = await run_benchmark(
        mode="mock",
        preset="balanced",
        limit=8,
        allow_failover=False,
        out_dir=out_dir,
        config=cfg,
    )
    json_out = out_dir / "benchmark_report.json"
    md_out = out_dir / "Benchmarks.md"
    assert json_out.exists()
    assert md_out.exists()

    loaded = json.loads(json_out.read_text(encoding="utf-8"))
    assert loaded == json.loads(json.dumps(report))
    assert loaded["metadata"]["mode"] == "mock"
    assert loaded["metadata"]["allow_failover"] is False
    assert loaded["metadata"]["test_path"] == cfg.dataset.test_path
    assert loaded["metadata"]["total_queries"] == 8
    prov = loaded["metadata"]["provenance"]
    for key in ("git_sha", "config_sha256", "test_sha256", "calibration_sha256", "corpus_sha256", "models"):
        assert prov[key]
    assert list(loaded["configurations"].keys()) == list(CONFIG_ORDER)

    for name in CONFIG_ORDER:
        cfg_metrics = loaded["configurations"][name]
        for key in (
            "count",
            "accuracy_pct",
            "accuracy_ci95",
            "graded_count",
            "error_count",
            "mean_pre_router_ms",
            "p95_pre_router_ms",
            "mean_e2e_ms",
            "p95_e2e_ms",
            "total_tokens",
            "total_cost_usd",
            "cost_reduction_pct",
            "cache_hit_rate_pct",
            "per_domain",
        ):
            assert key in cfg_metrics
        assert cfg_metrics["count"] == 8
        rows = [json.loads(l) for l in (out_dir / f"outcomes_{name}.jsonl").read_text(encoding="utf-8").splitlines()]
        assert len(rows) == 8
        assert all("answer" in r and "passed" in r and "error" in r for r in rows)
        # Multimodal rows are never counted as passed.
        assert all(r["passed"] is None for r in rows if r["domain"] == "multimodal_high_risk")

    # Baseline cost reduction is 0.0%; routed configs should save cost vs always_large_baseline
    assert loaded["configurations"]["always_large_baseline"]["cost_reduction_pct"] == 0.0
    assert loaded["configurations"]["router_only"]["cost_reduction_pct"] > 0.0

    md_text = md_out.read_text(encoding="utf-8")
    assert "Mock mode" in md_text
    for name in CONFIG_ORDER:
        assert f"`{name}`" in md_text


@pytest.mark.asyncio
async def test_mock_run_refuses_to_publish_markdown(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        await run_benchmark(
            mode="mock", limit=4, out_dir=tmp_path / "m", output_md=tmp_path / "Benchmarks.md", config=load_config()
        )
    assert not (tmp_path / "Benchmarks.md").exists()
