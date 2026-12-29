from __future__ import annotations

from pydantic import BaseModel

from oncall.core.constants import Role
from oncall.core.schemas import Message
from oncall.evaluation.prompts import JUDGE_SYSTEM_PROMPT, JUDGE_USER_PROMPT
from oncall.llm.client import LLMProvider, LLMRequest, generate_structured

JUDGE_MAX_TOKENS = 4096


class JudgeVerdict(BaseModel):
    reason: str
    faithful: bool
    correct: bool


def judge_answer(
    llm: LLMProvider,
    model: str,
    *,
    rubric: str,
    question: str,
    context: str,
    reference: str,
    answer: str,
) -> JudgeVerdict:
    request = LLMRequest(
        model=model,
        max_tokens=JUDGE_MAX_TOKENS,
        messages=[
            Message(role=Role.SYSTEM, content=JUDGE_SYSTEM_PROMPT),
            Message(
                role=Role.USER,
                content=JUDGE_USER_PROMPT.format(
                    rubric=rubric,
                    question=question,
                    context=context,
                    reference=reference,
                    answer=answer,
                ),
            ),
        ],
    )
    verdict, _ = generate_structured(llm, request, JudgeVerdict)
    return verdict
