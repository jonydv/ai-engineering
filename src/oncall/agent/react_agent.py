from __future__ import annotations

import json
from typing import Any

from pydantic import BaseModel, Field

from oncall.core.schemas import Message
from oncall.core.telemetry import TraceContext
from oncall.llm.client import LLMProvider, LLMRequest
from oncall.mcp_server.server import OpsMCPClient


class ReActStep(BaseModel):
    step: int
    thought: str
    action: str | None = None
    action_input: dict[str, Any] = Field(default_factory=dict)
    observation: str | None = None


class ReActResult(BaseModel):
    goal: str
    final_answer: str
    steps: list[ReActStep] = Field(default_factory=list)
    stopped_reason: str = "completed"
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0


def _parse_agent_json(text: str) -> dict[str, Any]:
    raw = text.strip()
    if raw.startswith("```"):
        raw = raw.strip("`")
        if raw.startswith("json"):
            raw = raw[4:].strip()
    parsed: dict[str, Any] = json.loads(raw)
    return parsed


class ReActAgent:
    def __init__(
        self,
        llm: LLMProvider,
        mcp_client: OpsMCPClient,
        *,
        name: str = "react-agent",
        max_steps: int = 5,
        allowed_tools: set[str] | None = None,
    ) -> None:
        self.llm = llm
        self.mcp_client = mcp_client
        self.name = name
        self.max_steps = max_steps
        self.allowed_tools = allowed_tools

    def run(self, goal: str, *, trace: TraceContext | None = None) -> ReActResult:
        messages = [
            Message(
                role="system",
                content=(
                    f"You are {self.name}. Respond ONLY with JSON containing "
                    '{"thought": str, "action": str|null, "action_input": object, "final_answer": str|null}.'
                ),
            ),
            Message(role="user", content=goal),
        ]
        steps: list[ReActStep] = []
        seen_calls: set[str] = set()
        prompt_tok = 0
        comp_tok = 0

        for idx in range(1, self.max_steps + 1):
            req = LLMRequest(messages=messages, model="small-fast", temperature=0.0)
            if trace is not None:
                with trace.span(f"{self.name}.reason_{idx}", kind="llm") as sp:
                    resp = self.llm.generate(req)
                    sp.prompt_tokens = resp.prompt_tokens
                    sp.completion_tokens = resp.completion_tokens
                    sp.cost_usd = resp.cost_usd
            else:
                resp = self.llm.generate(req)
            prompt_tok += resp.prompt_tokens
            comp_tok += resp.completion_tokens

            try:
                parsed = _parse_agent_json(resp.content)
            except Exception as exc:
                obs = f"JSON parse error: {exc}. Emit valid JSON."
                steps.append(ReActStep(step=idx, thought="(invalid format)", observation=obs))
                messages.append(Message(role="user", content=f"Observation: {obs}"))
                continue

            thought = str(parsed.get("thought", ""))
            action = parsed.get("action")
            action_input = parsed.get("action_input") or {}
            final_answer = parsed.get("final_answer")

            if not action and final_answer:
                steps.append(ReActStep(step=idx, thought=thought))
                return ReActResult(
                    goal=goal,
                    final_answer=str(final_answer),
                    steps=steps,
                    stopped_reason="completed",
                    total_prompt_tokens=prompt_tok,
                    total_completion_tokens=comp_tok,
                )

            call_sig = f"{action}:{json.dumps(action_input, sort_keys=True)}"
            if call_sig in seen_calls:
                steps.append(
                    ReActStep(
                        step=idx,
                        thought=thought,
                        action=action,
                        action_input=action_input,
                        observation="Duplicate call blocked.",
                    )
                )
                return ReActResult(
                    goal=goal,
                    final_answer="Stopped early to prevent a repeated tool-calling loop.",
                    steps=steps,
                    stopped_reason="loop_detected",
                    total_prompt_tokens=prompt_tok,
                    total_completion_tokens=comp_tok,
                )
            seen_calls.add(call_sig)

            if self.allowed_tools is not None and action not in self.allowed_tools:
                obs = f"Tool '{action}' is not permitted for {self.name}."
            else:
                if trace is not None:
                    with trace.span(f"{self.name}.tool:{action}", kind="tool"):
                        res = self.mcp_client.call_tool(str(action), dict(action_input))
                else:
                    res = self.mcp_client.call_tool(str(action), dict(action_input))
                obs = json.dumps(res.output) if res.ok else f"ERROR: {res.error}"

            steps.append(
                ReActStep(
                    step=idx,
                    thought=thought,
                    action=str(action),
                    action_input=dict(action_input),
                    observation=obs,
                )
            )
            messages.append(Message(role="assistant", content=resp.content))
            messages.append(Message(role="user", content=f"Observation: {obs}"))

        return ReActResult(
            goal=goal,
            final_answer="Reached max_steps before completing the investigation.",
            steps=steps,
            stopped_reason="max_steps",
            total_prompt_tokens=prompt_tok,
            total_completion_tokens=comp_tok,
        )
