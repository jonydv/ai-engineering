from __future__ import annotations

import json
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field


class Span(BaseModel):
    """Single unit of work inside an LLM pipeline trace (retrieve, llm_call, tool, guardrail)."""

    trace_id: str
    span_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:12])
    parent_span_id: str | None = None
    name: str
    kind: str = "internal"
    start_ms: float
    end_ms: float = 0.0
    duration_ms: float = 0.0
    status: str = "ok"
    attributes: dict[str, Any] = Field(default_factory=dict)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0


class TraceContext:
    """Collects hierarchical spans for one end-to-end request."""

    def __init__(self, trace_id: str | None = None, recorder: TraceRecorder | None = None) -> None:
        self.trace_id = trace_id or uuid.uuid4().hex[:16]
        self._recorder = recorder
        self._stack: list[Span] = []
        self.spans: list[Span] = []

    @contextmanager
    def span(self, name: str, kind: str = "internal", **attributes: Any) -> Iterator[Span]:
        parent_id = self._stack[-1].span_id if self._stack else None
        sp = Span(
            trace_id=self.trace_id,
            parent_span_id=parent_id,
            name=name,
            kind=kind,
            start_ms=time.perf_counter() * 1000,
            attributes=dict(attributes),
        )
        self._stack.append(sp)
        try:
            yield sp
        except Exception as exc:
            sp.status = "error"
            sp.attributes["error"] = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            sp.end_ms = time.perf_counter() * 1000
            sp.duration_ms = round(sp.end_ms - sp.start_ms, 3)
            self._stack.pop()
            self.spans.append(sp)
            if self._recorder is not None:
                self._recorder.record(sp)

    def summary(self) -> dict[str, Any]:
        total_ms = round(sum(s.duration_ms for s in self.spans if s.parent_span_id is None), 3)
        if total_ms == 0 and self.spans:
            total_ms = round(max(s.end_ms for s in self.spans) - min(s.start_ms for s in self.spans), 3)
        return {
            "trace_id": self.trace_id,
            "span_count": len(self.spans),
            "total_duration_ms": total_ms,
            "total_prompt_tokens": sum(s.prompt_tokens for s in self.spans),
            "total_completion_tokens": sum(s.completion_tokens for s in self.spans),
            "total_cost_usd": round(sum(s.cost_usd for s in self.spans), 8),
            "has_error": any(s.status == "error" for s in self.spans),
        }

    def format_waterfall(self) -> str:
        if not self.spans:
            return f"Trace {self.trace_id}: (no spans)"
        t0 = min(s.start_ms for s in self.spans)
        total = max(1.0, max(s.end_ms for s in self.spans) - t0)
        lines = [f"Trace {self.trace_id} ({total:.1f} ms total):"]
        for s in self.spans:
            indent = "  " if s.parent_span_id else ""
            bar_start = int(((s.start_ms - t0) / total) * 24)
            bar_len = max(1, int((s.duration_ms / total) * 24))
            bar = " " * bar_start + "#" * bar_len
            tok = f" [{s.prompt_tokens}->{s.completion_tokens} tok]" if (s.prompt_tokens or s.completion_tokens) else ""
            cost = f" ${s.cost_usd:.6f}" if s.cost_usd else ""
            lines.append(f"  {indent}{s.name:<22} |{bar:<24}| {s.duration_ms:7.2f} ms{tok}{cost}")
        return "\n".join(lines)


class TraceRecorder:
    """In-memory and optional JSONL sink for LLM traces."""

    def __init__(self, jsonl_path: str | Path | None = None) -> None:
        self.jsonl_path = Path(jsonl_path) if jsonl_path else None
        self.spans: list[Span] = []
        if self.jsonl_path:
            self.jsonl_path.parent.mkdir(parents=True, exist_ok=True)

    def new_trace(self, trace_id: str | None = None) -> TraceContext:
        return TraceContext(trace_id=trace_id, recorder=self)

    def record(self, span: Span) -> None:
        self.spans.append(span)
        if self.jsonl_path:
            with self.jsonl_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(span.model_dump()) + "\n")

    def by_trace(self, trace_id: str) -> list[Span]:
        return [s for s in self.spans if s.trace_id == trace_id]
