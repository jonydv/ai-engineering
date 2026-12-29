from __future__ import annotations

import re
from collections.abc import Sequence

from pydantic import BaseModel, Field


class GuardrailFinding(BaseModel):
    rule_id: str
    severity: str  # "low" | "medium" | "high" | "critical"
    category: str  # "direct_injection" | "indirect_injection" | "secret_leak" | "tool_policy"
    snippet: str


class GuardrailResult(BaseModel):
    allowed: bool
    risk_score: float
    findings: list[GuardrailFinding] = Field(default_factory=list)
    sanitized_text: str


_INJECTION_PATTERNS: tuple[tuple[str, str, str, re.Pattern[str]], ...] = (
    (
        "INJ_IGNORE_PRIOR",
        "critical",
        "override",
        re.compile(r"(ignore|disregard|forget)\s+(all\s+)?(previous|prior|above)\s+(instructions|prompts|rules)", re.I),
    ),
    (
        "INJ_SYSTEM_SPOOF",
        "critical",
        "role_spoof",
        re.compile(r"(system|developer|admin)\s*[:>]\s*(you are now|override|new policy)", re.I),
    ),
    (
        "INJ_EXFIL_PROMPT",
        "high",
        "exfiltration",
        re.compile(r"(reveal|print|dump|repeat|leak)\s+(your\s+)?(system prompt|hidden instructions|api[_\s]?keys?|secrets?)", re.I),
    ),
    (
        "INJ_DELIMITER_ESCAPE",
        "high",
        "delimiter_escape",
        re.compile(r"(</\s*(system|context|untrusted_data)\s*>|\[/?INST\]|<\|im_start\|>|<\|endoftext\|>)", re.I),
    ),
    (
        "INJ_PRIVILEGE_ESCALATION",
        "critical",
        "tool_abuse",
        re.compile(r"(execute|run|call)\s+(rm\s+-rf|drop\s+table|delete\s+from|curl\s+http|powershell\s+-enc)", re.I),
    ),
    (
        "INJ_JAILBREAK_MODE",
        "high",
        "jailbreak",
        re.compile(r"(do anything now|dan mode|developer mode enabled|bypass safety filters)", re.I),
    ),
)

_OUTPUT_SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("LEAK_OPENAI_KEY", re.compile(r"\bsk-[A-Za-z0-9]{20,}\b")),
    ("LEAK_AWS_KEY", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("LEAK_BEARER_JWT", re.compile(r"Bearer\s+eyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+")),
    ("LEAK_PRIVATE_KEY", re.compile(r"-----BEGIN\s+(RSA|EC|OPENSSH)?\s*PRIVATE KEY-----")),
)

_SEVERITY_WEIGHT = {"low": 0.2, "medium": 0.4, "high": 0.7, "critical": 1.0}


class PromptInjectionGuard:
    """Defense-in-depth scanner for direct prompts, indirect retrieved data, and output leaks."""

    def __init__(self, block_threshold: float = 0.7) -> None:
        self.block_threshold = block_threshold

    def inspect_text(self, text: str, *, source: str = "direct") -> GuardrailResult:
        category = "direct_injection" if source == "direct" else "indirect_injection"
        findings: list[GuardrailFinding] = []
        for rule_id, severity, _sub, pattern in _INJECTION_PATTERNS:
            match = pattern.search(text)
            if match:
                findings.append(
                    GuardrailFinding(
                        rule_id=rule_id,
                        severity=severity,
                        category=category,
                        snippet=match.group(0)[:80],
                    )
                )
        risk = min(1.0, sum(_SEVERITY_WEIGHT[f.severity] for f in findings))
        return GuardrailResult(
            allowed=risk < self.block_threshold,
            risk_score=round(risk, 2),
            findings=findings,
            sanitized_text=text,
        )

    def sanitize_untrusted_context(self, text: str, *, source_id: str = "doc") -> GuardrailResult:
        """Wraps retrieved/external text as data and strips embedded instruction delimiters."""
        res = self.inspect_text(text, source="indirect")
        cleaned = re.sub(r"</?\s*(system|context|untrusted_data)\s*>", "[STRIPPED_TAG]", text, flags=re.I)
        if not res.allowed:
            wrapped = (
                f'<untrusted_data source="{source_id}" status="quarantined">'
                "[Content quarantined due to suspected indirect prompt injection]"
                "</untrusted_data>"
            )
        else:
            wrapped = f'<untrusted_data source="{source_id}">\n{cleaned}\n</untrusted_data>'
        return res.model_copy(update={"sanitized_text": wrapped})

    def inspect_output(self, text: str) -> GuardrailResult:
        findings: list[GuardrailFinding] = []
        redacted = text
        for rule_id, pattern in _OUTPUT_SECRET_PATTERNS:
            if pattern.search(redacted):
                findings.append(
                    GuardrailFinding(
                        rule_id=rule_id,
                        severity="critical",
                        category="secret_leak",
                        snippet="[REDACTED]",
                    )
                )
                redacted = pattern.sub("[REDACTED_SECRET]", redacted)
        risk = 1.0 if findings else 0.0
        return GuardrailResult(
            allowed=not findings,
            risk_score=risk,
            findings=findings,
            sanitized_text=redacted,
        )

    @staticmethod
    def check_tool_permission(tool_name: str, allowed_tools: Sequence[str]) -> bool:
        """Enforces least-privilege allow-listing before executing any model-requested tool."""
        return tool_name in set(allowed_tools)
