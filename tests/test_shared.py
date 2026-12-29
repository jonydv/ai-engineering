from oncall.core.schemas import Message
from oncall.core.telemetry import TraceRecorder
from oncall.core.tokens import ContextBudget, ContextBudgetManager, TokenCounter
from oncall.llm.client import DeterministicMockLLM, LLMRequest
from oncall.llm.pricing import estimate_cost_usd


def test_token_counter_and_truncation():
    counter = TokenCounter()
    text = "The quick brown fox jumps over the lazy dog near the kubernetes cluster."
    n = counter.count_text(text)
    assert n > 5
    clipped = counter.truncate_to_tokens(text, 4)
    assert counter.count_text(clipped) <= 4
    assert clipped != ""


def test_context_budget_evicts_oldest_history_and_tail_docs():
    budget = ContextBudget(
        max_context_tokens=120,
        max_output_tokens=20,
        history_reserve_tokens=25,
        safety_margin_tokens=10,
    )
    mgr = ContextBudgetManager(budget=budget)
    history = [
        Message(role="user", content="first very old turn " * 5),
        Message(role="assistant", content="first reply " * 4),
        Message(role="user", content="latest question context"),
    ]
    docs = [
        "Most relevant runbook snippet for outage recovery.",
        "Secondary reference doc " * 20,
    ]
    res = mgr.pack(
        system_prompt="You are a concise SRE assistant.",
        user_question="How do I roll back payments?",
        history=history,
        retrieved_docs=docs,
    )
    assert res.total_input_tokens <= budget.max_input_tokens
    assert res.dropped_history_count >= 1
    assert res.kept_docs[0].startswith("Most relevant")
    assert res.truncated is True


def test_mock_llm_and_trace_waterfall():
    recorder = TraceRecorder()
    trace = recorder.new_trace()
    llm = DeterministicMockLLM()
    with trace.span("request"), trace.span("llm_call", kind="llm") as sp:
        resp = llm.generate(LLMRequest(messages=[Message(role="user", content="Hello")]))
        sp.prompt_tokens = resp.prompt_tokens
        sp.completion_tokens = resp.completion_tokens
        sp.cost_usd = resp.cost_usd
    assert resp.cost_usd == estimate_cost_usd(
        resp.model, resp.prompt_tokens, resp.completion_tokens
    )
    summary = trace.summary()
    assert summary["span_count"] == 2
    assert "llm_call" in trace.format_waterfall()
