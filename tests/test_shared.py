from oncall.core.constants import Role
from oncall.core.schemas import Message
from oncall.core.tokens import ContextBudget, ContextBudgetManager, TokenCounter
from oncall.llm.client import DeterministicMockLLM, LLMRequest


def test_context_budget_drops_what_does_not_fit():
    counter = TokenCounter()
    budget = ContextBudget(max_context_tokens=300, max_output_tokens=10, safety_margin_tokens=10)
    manager = ContextBudgetManager(budget=budget, counter=counter)

    packing = manager.pack(
        system_prompt="system",
        user_question="question",
        history=[],
        retrieved_docs=["short doc", "word " * 600],
    )

    assert packing.kept_docs == ["short doc"]
    assert packing.dropped_doc_count == 1


def test_mock_llm_reports_usage():
    request = LLMRequest(messages=[Message(role=Role.USER, content="hello there")])

    response = DeterministicMockLLM().generate(request)

    assert response.prompt_tokens > 0
    assert response.completion_tokens > 0
    assert response.cost_usd == 0.0
