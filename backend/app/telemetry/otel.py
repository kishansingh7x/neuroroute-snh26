"""OpenTelemetry GenAI span exporter persisting spans to SQLite backend/data/traces.db."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Sequence

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor, SpanExporter, SpanExportResult
from opentelemetry.trace import Status, StatusCode

from backend.app.config import AppConfig, get_config


class SQLiteSpanExporter(SpanExporter):
    """Persist OpenTelemetry spans with GenAI attributes directly into SQLite traces.db."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        return conn

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS otel_spans (
                    span_id TEXT PRIMARY KEY,
                    trace_id TEXT NOT NULL,
                    parent_span_id TEXT,
                    name TEXT NOT NULL,
                    start_time_ns INTEGER NOT NULL,
                    end_time_ns INTEGER NOT NULL,
                    status_code TEXT NOT NULL,
                    gen_ai_request_model TEXT,
                    gen_ai_system TEXT,
                    input_tokens INTEGER,
                    output_tokens INTEGER,
                    latency_ms REAL,
                    cost_usd REAL,
                    attributes_json TEXT NOT NULL,
                    created_at REAL NOT NULL
                );
                """
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_otel_trace_id ON otel_spans(trace_id);")

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        now = time.time()
        rows = []
        for span in spans:
            ctx = span.get_span_context()
            attrs = dict(span.attributes or {})
            parent_id = f"{span.parent.span_id:016x}" if span.parent else None
            latency_ms = attrs.get("latency_ms")
            if latency_ms is None and span.end_time and span.start_time:
                latency_ms = round((span.end_time - span.start_time) / 1_000_000.0, 3)
            rows.append(
                (
                    f"{ctx.span_id:016x}",
                    f"{ctx.trace_id:032x}",
                    parent_id,
                    span.name,
                    int(span.start_time or 0),
                    int(span.end_time or 0),
                    span.status.status_code.name,
                    attrs.get("gen_ai.request.model"),
                    attrs.get("gen_ai.system"),
                    attrs.get("input_tokens"),
                    attrs.get("output_tokens"),
                    latency_ms,
                    attrs.get("cost_usd"),
                    json.dumps(attrs, default=str),
                    now,
                )
            )
        with self._lock, self._connect() as conn:
            conn.executemany(
                """
                INSERT OR REPLACE INTO otel_spans (
                    span_id, trace_id, parent_span_id, name, start_time_ns, end_time_ns,
                    status_code, gen_ai_request_model, gen_ai_system, input_tokens,
                    output_tokens, latency_ms, cost_usd, attributes_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
        return SpanExportResult.SUCCESS

    def shutdown(self) -> None:
        return None


class TelemetryRecorder:
    """Thin OTel tracer wrapper emitting GenAI spans to SQLite."""

    def __init__(self, config: AppConfig | None = None, db_path: str | Path | None = None) -> None:
        self.config = config or get_config()
        resolved = Path(db_path) if db_path else self.config.resolve_path(self.config.cache.sqlite_path)
        self.db_path = resolved
        self.exporter = SQLiteSpanExporter(resolved)
        resource = Resource.create({"service.name": self.config.service.name})
        self.provider = TracerProvider(resource=resource)
        self.provider.add_span_processor(SimpleSpanProcessor(self.exporter))
        self.tracer = self.provider.get_tracer(self.config.service.name, self.config.service.version)

    @contextmanager
    def span(self, name: str, attributes: dict[str, Any] | None = None) -> Iterator[trace.Span]:
        with self.tracer.start_as_current_span(name, attributes=attributes or {}) as current:
            try:
                yield current
            except Exception as exc:
                current.record_exception(exc)
                current.set_status(Status(StatusCode.ERROR, str(exc)))
                raise

    def record_genai_span(
        self,
        *,
        span_name: str,
        app_trace_id: str,
        model: str,
        provider: str,
        input_tokens: int,
        output_tokens: int,
        latency_ms: float,
        cost_usd: float,
        cache_hit: bool = False,
        provider_failover: bool = False,
        extra_attributes: dict[str, Any] | None = None,
        error_message: str | None = None,
    ) -> None:
        attrs: dict[str, Any] = {
            "neuroroute.trace_id": app_trace_id,
            "gen_ai.request.model": model,
            "gen_ai.system": provider,
            "gen_ai.usage.input_tokens": input_tokens,
            "gen_ai.usage.output_tokens": output_tokens,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "latency_ms": latency_ms,
            "cost_usd": cost_usd,
            "cache_hit": cache_hit,
            "provider_failover": provider_failover,
        }
        if extra_attributes:
            attrs.update(extra_attributes)
        with self.span(span_name, attrs) as current:
            if error_message:
                current.set_status(Status(StatusCode.ERROR, error_message))

    def fetch_spans(self, app_trace_id: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
        with sqlite3.connect(self.db_path, timeout=10.0) as conn:
            conn.row_factory = sqlite3.Row
            if app_trace_id is not None:
                rows = conn.execute(
                    """SELECT * FROM otel_spans WHERE json_extract(attributes_json, '$."neuroroute.trace_id"') = ? ORDER BY created_at DESC LIMIT ?""",
                    (app_trace_id, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM otel_spans ORDER BY created_at DESC LIMIT ?",
                    (limit,),
                ).fetchall()
        return [dict(r) for r in rows]
