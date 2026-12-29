# On-call Copilot

An incident copilot in the making: retrieval over operational runbooks and Kubernetes documentation, tool-using agents and an LLM gateway.

## Status

Retrieval runs on real components and is measured. The agent, MCP and gateway parts are still simulated.

| Area | Today | Planned |
| --- | --- | --- |
| Retrieval | PostgreSQL with pgvector and full-text search, RRF, ONNX embeddings and cross-encoder | Tuning driven by evals |
| Answers | OpenAI-compatible client with verified citations | Real model evaluations |
| Agents | Scripted responses | Native tool calling |
| MCP | In-process JSON-RPC imitation, not the protocol | Official MCP SDK |
| Guardrails | Regex baseline, easy to bypass | Layered permissions, approval and a classifier |
| Costs | Illustrative prices | Provider usage data |

The gateway does not yet sit in front of the retrieval and agent services.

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

`nvidia/nemotron-3.5-lightning:free`, reasoning disabled. A small run, not yet a model comparison.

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
| `src/oncall/agent`, `src/oncall/mcp_server` | Tools and agent loop for incident investigation |
| `src/oncall/gateway` | Guardrails, response cache, routing |
| `src/oncall/llm`, `src/oncall/core` | LLM client, settings, token budgeting, traces |
| `data/corpus` | Corpus manifest and attribution |
| `evals/` | Retrieval golden set, red-team data, cost comparison |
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

## Running the APIs

The APIs call a real model. Copy `.env.example` to `.env`, choose one provider block and set its key.

| Provider | Where to get a key |
| --- | --- |
| Groq | https://console.groq.com/keys |
| Google AI Studio | https://aistudio.google.com/apikey |
| OpenRouter | https://openrouter.ai/keys |

```bash
uv run uvicorn oncall.api.retrieval:app
uv run uvicorn oncall.api.gateway:app --port 8004
```

With Docker, after fetching the corpus:

```bash
docker compose up --build -d
docker compose exec rag-api python scripts/ingest.py
```

The APIs have no authentication or rate limiting yet. Do not expose them publicly with a paid key.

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
