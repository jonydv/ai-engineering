FROM python:3.12-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    PYTHONPATH="/app/packages/shared/src:/app/01-enterprise-knowledge-rag/src:/app/03-mcp-multiagent-ops/src:/app/04-ai-gateway-guardrails-llmops/src" \
    APP_MODULE="ai_gateway.api:app" \
    PORT="8000"

WORKDIR /app

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project

COPY packages/ ./packages/
COPY 01-enterprise-knowledge-rag/src/ ./01-enterprise-knowledge-rag/src/
COPY 01-enterprise-knowledge-rag/data/ ./01-enterprise-knowledge-rag/data/
COPY 03-mcp-multiagent-ops/src/ ./03-mcp-multiagent-ops/src/
COPY 04-ai-gateway-guardrails-llmops/src/ ./04-ai-gateway-guardrails-llmops/src/

RUN useradd --create-home --shell /bin/sh appuser && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\", \"8000\")}/health')"

CMD ["sh", "-c", "/app/.venv/bin/uvicorn ${APP_MODULE} --host 0.0.0.0 --port ${PORT}"]
