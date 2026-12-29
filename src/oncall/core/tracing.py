from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from enum import StrEnum
from typing import Any, Literal, Protocol, cast

from langfuse import Langfuse
from opentelemetry.sdk.trace.export import SpanExporter

from oncall.core.settings import Settings


class SpanKind(StrEnum):
    REQUEST = "span"
    LLM = "generation"
    RETRIEVER = "retriever"
    TOOL = "tool"
    AGENT = "agent"
    GUARDRAIL = "guardrail"


ObservationType = Literal["span"]


class Span(Protocol):
    trace_id: str

    def update(self, **fields: Any) -> None: ...


class Tracer(Protocol):
    def span(self, name: str, kind: SpanKind, **fields: Any) -> Any: ...

    def score(self, trace_id: str, name: str, value: float, comment: str | None) -> None: ...

    def flush(self) -> None: ...


class _NullSpan:
    trace_id = ""

    def update(self, **fields: Any) -> None:
        return None


class NullTracer:
    @contextmanager
    def span(self, name: str, kind: SpanKind, **fields: Any) -> Iterator[Span]:
        yield _NullSpan()

    def score(self, trace_id: str, name: str, value: float, comment: str | None) -> None:
        return None

    def flush(self) -> None:
        return None


class _LangfuseSpan:
    def __init__(self, observation: Any) -> None:
        self._observation = observation
        self.trace_id: str = observation.trace_id

    def update(self, **fields: Any) -> None:
        self._observation.update(**fields)


class LangfuseTracer:
    def __init__(self, settings: Settings, span_exporter: SpanExporter | None = None) -> None:
        self._client = Langfuse(
            public_key=settings.langfuse_public_key,
            secret_key=settings.langfuse_secret_key.get_secret_value(),
            base_url=settings.langfuse_base_url,
            span_exporter=span_exporter,
        )

    @contextmanager
    def span(self, name: str, kind: SpanKind, **fields: Any) -> Iterator[Span]:
        with self._client.start_as_current_observation(
            name=name, as_type=cast(ObservationType, kind.value), **fields
        ) as observation:
            yield _LangfuseSpan(observation)

    def score(self, trace_id: str, name: str, value: float, comment: str | None) -> None:
        self._client.create_score(trace_id=trace_id, name=name, value=value, comment=comment)

    def flush(self) -> None:
        self._client.flush()


def build_tracer(settings: Settings) -> Tracer:
    if settings.langfuse_public_key and settings.langfuse_secret_key.get_secret_value():
        return LangfuseTracer(settings)
    return NullTracer()
