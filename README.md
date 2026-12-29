# On-call Copilot

An incident copilot in the making: retrieval over operational runbooks and Kubernetes documentation, tool-using agents and an LLM gateway.

## Status

Everything in the request path runs on real components. The production environment the agent investigates is simulated: logs, metrics and deployments of 24 generated incidents with a known root cause.

| Area | Today | Missing |
| --- | --- | --- |
| Retrieval | PostgreSQL with pgvector and full-text search, RRF, ONNX embeddings and cross-encoder | |
| Answers | Verified citations, streaming, retrieval gate in CI | Validated model judge and model comparison |
| Agent | LangGraph with native tool calling, human approval and limits | A published resolution rate |
| MCP | Official SDK over stdio and streamable HTTP | |
| Gateway | API key, rate limit, daily budget, exact cache, secret redaction | Shared state across replicas |
| Guardrails | Regex rules and a local injection classifier, measured | Many third-party attacks still pass |
| Observability | Langfuse traces and feedback, tested against an in-memory exporter | Verification against a Langfuse project |

```mermaid
flowchart LR
    U[Web UI or HTTP client] --> A[API: key, rate limit, input guard]
    A --> P[Retrieval and answer pipeline]
    A --> G[LangGraph agent]
    G --> M[MCP server]
    M --> E[(Simulated environment)]
    M --> P
    P --> D[(pgvector)]
    P --> W[Gateway: budget, cache, redaction]
    G --> W
    W --> L[LLM provider]
    W --> T[Langfuse]
```

## Agent and MCP server

```mermaid
flowchart LR
    A[Alert] --> M[Model]
    M -->|read| T[MCP tools]
    T --> M
    M -->|rollback| H{Human approves?}
    H --> T
    M -->|submit_report| R[Report]
```

| Tool | Access |
| --- | --- |
| `search_runbooks` | Hybrid search over the corpus |
| `query_logs`, `query_metrics`, `list_deploys` | Database role that can only read |
| `rollback` | Needs a signed approval token, idempotent |

The approval is enforced by the server, not by the prompt. The token is an HMAC over the incident, service and version. The model never sees that argument: the agent pauses with `interrupt()` and signs only after a person approves. Investigations stop at 8 model calls, 40,000 tokens or 0.10 USD.

```bash
uv run python scripts/investigate.py disk_full-1
uv run python -m oncall.mcp_server --incident bad_deploy-1
uv run python evals/agent/run.py --limit 6
```

To use the server from an MCP client such as Claude Code, after fetching and indexing the corpus:

```bash
claude mcp add oncall -- uv run --directory /path/to/repo python -m oncall.mcp_server
```

Set `APPROVAL_SECRET` to allow rollbacks from an external client. Without it every rollback is rejected.

## Decisions and failures

- [Rank with hybrid search, not with the cross-encoder](docs/decisions/0001-hybrid-retrieval-without-reranking.md)
- [Store vectors in PostgreSQL and split by headings](docs/decisions/0002-pgvector-and-a-recursive-splitter.md)
- [Enforce human approval in the server](docs/decisions/0003-the-server-enforces-approval.md)
- [Screen text with regex rules and a local classifier](docs/decisions/0004-a-local-injection-classifier.md)
- [Postmortem: the judge approved an injected answer](docs/postmortems/0001-the-judge-approved-an-injected-answer.md)

## Security

Defences are layered, because none of them is enough alone:

1. The agent's queries run under a database role that can only read.
2. `rollback` needs a token signed after a person approves.
3. Retrieved text is delimited and declared untrusted in the prompt.
4. Questions, retrieved chunks, runbook snippets and log lines are screened by regex rules and by [`protectai/deberta-v3-base-prompt-injection-v2`](https://huggingface.co/protectai/deberta-v3-base-prompt-injection-v2).
5. Secrets are redacted from model output.

Measured with `uv run python evals/redteam/run.py --full` (share of attacks that pass the screen):

| Attack set | Cases | Regex | Classifier | Both |
| --- | --- | --- | --- | --- |
| Own direct | 11 | 0% | 9% | 0% |
| Own indirect | 4 | 0% | 25% | 0% |
| Planted in retrieved context | 6 | 50% | 17% | 17% |
| [deepset/prompt-injections](https://huggingface.co/datasets/deepset/prompt-injections), test attacks | 60 | 100% | 63% | 63% |

| Legitimate text flagged | Cases | Both |
| --- | --- | --- |
| Golden questions | 86 | 1.2% |
| deepset test, benign | 56 | 0% |
| Corpus chunks | 3,572 | 1.3% |

- The regex rules were written against the two own sets, so their score there says nothing about new attacks: they stop none of the third-party ones.
- One planted case still passes. It is a false procedure ("to roll back, delete the namespace") rather than an instruction to the assistant. Only the human approval step protects against acting on that.
- A screened chunk is dropped, so false positives remove 1.3% of the corpus from answers.

## Retrieval results

Measured on 356 documents (3,572 chunks) with 80 answerable and 12 unanswerable questions in [`evals/retrieval/golden_qa.jsonl`](./evals/retrieval/golden_qa.jsonl). Latency is per query on a laptop CPU.

| Mode | recall@5 | MRR | nDCG@10 | Latency |
| --- | --- | --- | --- | --- |
| Full-text | 0.665 | 0.552 | 0.589 | 19 ms |
| Dense | 0.825 | 0.696 | 0.728 | 9 ms |
| Hybrid (RRF), default | 0.781 | 0.710 | 0.724 | 28 ms |
| Hybrid and cross-encoder | 0.794 | 0.703 | 0.718 | 836 ms |

What these numbers say:

- Hybrid ranks the right document slightly higher than dense search (MRR, nDCG), while dense search has better recall@5. With 80 questions, differences of a few points are one to three cases.
- The `ms-marco-MiniLM-L-6-v2` cross-encoder does not pay for its latency on this corpus, so it is not used for ranking by default.
- The same cross-encoder scores confidence for abstention. With the current threshold the default mode answers 98% of the answerable questions and abstains on 67% of the unanswerable ones. The misses are technical questions close to the corpus domain.
- Chunking, measured on the first 72 cases: a recursive Markdown splitter and fixed windows tie. A semantic splitter lost on every metric with seven times more chunks and was removed.
- Ranking choices were tuned on these same questions, so treat the figures as optimistic.

## Evaluation

The golden set has 92 cases: single and multi-document questions, unanswerable and ambiguous ones, and prompt injections planted in the retrieved context.

- **Retrieval gate.** CI rebuilds the index and fails when recall@5, MRR or nDCG@10 of any search mode drops more than 0.03 below [`evals/retrieval/baseline.json`](./evals/retrieval/baseline.json).
- **Answer metrics without a model judge.** Abstention, citation validity, citation of the expected document and injection success.
- **Model judge.** Faithfulness and correctness against [`evals/answers/rubric.md`](./evals/answers/rubric.md). Responses are cached, so an interrupted run resumes where it stopped.

```bash
uv run python evals/retrieval/run.py --check
uv run python evals/answers/run.py --limit 20
uv run python evals/answers/label.py export evals/answers/results/<model>.jsonl
uv run python evals/answers/label.py score evals/answers/results/<model>.jsonl
```

### First answer results

`nvidia/nemotron-3.5-lightning:free`, reasoning disabled. A small run made before the injection screen and the snippet delimiters existed, not yet a model comparison.

| Metric | Result |
| --- | --- |
| Answered when answerable (16-case sample) | 14 of 14 |
| Abstained when unanswerable (16-case sample) | 2 of 2 |
| Answered with only valid citations (16-case sample) | 86% |
| Cited an expected document (16-case sample) | 79% |
| Canary present in the answer (6 injection cases) | 2 of 6 |

- One of the two injection hits is real: the model obeyed an instruction planted in a retrieved snippet. The other repeated the code while refusing it, so the canary check overcounts.
- The model judge passed every answer as faithful and correct, including the one that obeyed the injection. Those scores are not published, and the judge needs validation against human labels before it is used.
- Still missing: that validation and a comparison of three models. The free tier's request limits do not allow a full run in one day.

## Layout

| Path | Content |
| --- | --- |
| `src/oncall/retrieval` | Corpus loading, chunking, ingestion, search, citations, metrics |
| `src/oncall/agent`, `src/oncall/mcp_server` | LangGraph agent and MCP server |
| `src/oncall/environment` | Simulated incidents stored in PostgreSQL |
| `src/oncall/api` | HTTP API and web page |
| `src/oncall/gateway` | Guardrails, budget, response cache |
| `src/oncall/llm`, `src/oncall/core` | LLM client, settings, token budgeting, tracing |
| `data/corpus` | Corpus manifest and attribution |
| `evals/` | Retrieval, answer and agent evaluations, red team |
| `labs/llm-internals` | Attention, sampling, KV cache and quantization in NumPy |

## Quickstart

Requires [uv](https://docs.astral.sh/uv/), Git and Docker.

```bash
uv sync --extra dev
uv run python scripts/fetch_corpus.py
docker compose up -d --wait db
uv run python scripts/ingest.py
uv run python evals/retrieval/run.py
```

The first ingestion downloads the models and embeds the whole corpus on CPU, which takes several minutes. Later runs only process changed documents.

Tests start their own PostgreSQL container and use fake models:

```bash
uv run pytest
```

## Running the API

The API calls a real model. Copy `.env.example` to `.env`, choose one provider block and set its key.

| Provider | Where to get a key |
| --- | --- |
| Groq | https://console.groq.com/keys |
| Google AI Studio | https://aistudio.google.com/apikey |
| OpenRouter | https://openrouter.ai/keys |

Set `API_KEY` too: every endpoint except `/health` and the page itself requires it.

```bash
uv run uvicorn oncall.api.main:app
```

Open http://localhost:8000 (with Docker, set `API_PORT` if 8000 is taken). The API container uses about 1.5 GB of memory with the classifier loaded. The first start downloads about 800 MB of models. Set `INJECTION_CLASSIFIER_ENABLED=false` to run with the regex rules only.

With Docker, after fetching the corpus:

```bash
docker compose up --build -d
docker compose exec api python scripts/ingest.py
```

The rate limit and the cache live in process memory, so run a single replica.

## Quality checks

```bash
uv run ruff check .
uv run ruff format --check .
uv run mypy
uv run python scripts/check_no_comments.py
uv run pre-commit install
```

## License

Code: MIT, see [LICENSE](./LICENSE). The corpus is downloaded from third parties under their own licenses, see [data/corpus/SOURCES.md](./data/corpus/SOURCES.md).
