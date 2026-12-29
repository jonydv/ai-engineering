# Reusable production Dockerfile for the FastAPI services in this monorepo.
# Build once and select the service via APP_MODULE:
#   - enterprise_rag.api:app (Project 01 - Enterprise Knowledge RAG)
#   - ai_gateway.api:app     (Project 04 - AI Gateway & Guardrails)

FROM python:3.12-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    PYTHONPATH="/app/packages/shared/src:/app/01-enterprise-knowledge-rag/src:/app/03-mcp-multiagent-ops/src:/app/04-ai-gateway-guardrails-llmops/src" \
    APP_MODULE="ai_gateway.api:app" \
    PORT="8000"

WORKDIR /app

# Install uv for fast, deterministic dependency resolution
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

# Install runtime dependencies first for better Docker layer caching
COPY pyproject.toml ./
RUN uv sync --no-dev --no-install-project

# Copy source packages
COPY packages/ ./packages/
COPY 01-enterprise-knowledge-rag/src/ ./01-enterprise-knowledge-rag/src/
COPY 01-enterprise-knowledge-rag/data/ ./01-enterprise-knowledge-rag/data/
COPY 03-mcp-multiagent-ops/src/ ./03-mcp-multiagent-ops/src/
COPY 04-ai-gateway-guardrails-llmops/src/ ./04-ai-gateway-guardrails-llmops/src/

# Run as non-root user
RUN useradd --create-home --shell /bin/sh appuser && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\", \"8000\")}/health')"

CMD ["sh", "-c", "/app/.venv/bin/uvicorn ${APP_MODULE} --host 0.0.0.0 --port ${PORT}"]
