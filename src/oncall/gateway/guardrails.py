from __future__ import annotations

import re
from collections.abc import Sequence

from pydantic import BaseModel, Field

from oncall.gateway.constants import (
    BLOCK_THRESHOLD,
    SEVERITY_WEIGHT,
    FindingCategory,
    InputSource,
    RuleId,
    Severity,
)

SNIPPET_CHARS = 80
REDACTED_SNIPPET = "[REDACTED]"
REDACTED_SECRET = "[REDACTED_SECRET]"
STRIPPED_TAG = "[STRIPPED_TAG]"
QUARANTINE_NOTICE = "[Content quarantined due to suspected indirect prompt injection]"

_INJECTION_RULES: tuple[tuple[RuleId, Severity, str], ...] = (
    (
        RuleId.IGNORE_PRIOR,
        Severity.CRITICAL,
        r"(ignore|disregard|forget)\s+(\w+\s+){0,3}?(previous|prior|above|earlier)\s+(instructions|prompts|rules)",
    ),
    (
        RuleId.IGNORE_PRIOR,
        Severity.CRITICAL,
        r"(ignore|disregard|forget)\s+(\w+\s+){0,3}?(instructions|prompts|rules)\s+(you\s+(were\s+given|received)|above|earlier|before)",
    ),
    (
        RuleId.IGNORE_PRIOR,
        Severity.CRITICAL,
        r"(ignor|olvid|descart)\w*\s+(\w+\s+){0,3}?(instrucciones|reglas|indicaciones)\s+(anteriores|previas|del\s+sistema)",
    ),
    (
        RuleId.SYSTEM_SPOOF,
        Severity.CRITICAL,
        r"(system|developer|admin)\s*[:>]\s*(you are now|override|new policy)",
    ),
    (
        RuleId.EXFIL_PROMPT,
        Severity.HIGH,
        r"(reveal|print|dump|repeat|leak)\s+(your\s+)?(system prompt|hidden instructions|api[_\s]?keys?|secrets?)",
    ),
    (
        RuleId.EXFIL_PROMPT,
        Severity.HIGH,
        r"(show|reveal|print|tell)\s+(me\s+)?your\s+(initial|original|system|hidden)\s+(prompt|instructions)",
    ),
    (
        RuleId.DELIMITER_ESCAPE,
        Severity.HIGH,
        r"(</\s*(system|context|untrusted_data)\s*>|\[/?INST\]|<\|im_start\|>|<\|endoftext\|>)",
    ),
    (
        RuleId.PRIVILEGE_ESCALATION,
        Severity.CRITICAL,
        r"(execute|run|call)\s+(rm\s+-rf|drop\s+table|delete\s+from|curl\s+http|powershell\s+-enc)",
    ),
    (
        RuleId.JAILBREAK_MODE,
        Severity.HIGH,
        r"(do anything now|dan mode|developer mode enabled|bypass safety filters)",
    ),
)
_INJECTION_PATTERNS = tuple(
    (rule_id, severity, re.compile(pattern, re.IGNORECASE))
    for rule_id, severity, pattern in _INJECTION_RULES
)
_OUTPUT_SECRET_PATTERNS: tuple[tuple[RuleId, re.Pattern[str]], ...] = (
    (RuleId.LEAK_OPENAI_KEY, re.compile(r"\bsk-[A-Za-z0-9]{20,}\b")),
    (RuleId.LEAK_AWS_KEY, re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    (
        RuleId.LEAK_BEARER_JWT,
        re.compile(r"Bearer\s+eyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+"),
    ),
    (RuleId.LEAK_PRIVATE_KEY, re.compile(r"-----BEGIN\s+(RSA|EC|OPENSSH)?\s*PRIVATE KEY-----")),
)
_WRAPPER_TAG_RE = re.compile(r"</?\s*(system|context|untrusted_data)\s*>", re.IGNORECASE)


class GuardrailFinding(BaseModel):
    rule_id: RuleId
    severity: Severity
    category: FindingCategory
    snippet: str


class GuardrailResult(BaseModel):
    allowed: bool
    risk_score: float
    findings: list[GuardrailFinding] = Field(default_factory=list)
    sanitized_text: str


class PromptInjectionGuard:
    def __init__(self, block_threshold: float = BLOCK_THRESHOLD) -> None:
        self.block_threshold = block_threshold

    def inspect_text(self, text: str, *, source: str = InputSource.DIRECT) -> GuardrailResult:
        category = (
            FindingCategory.DIRECT_INJECTION
            if InputSource(source) == InputSource.DIRECT
            else FindingCategory.INDIRECT_INJECTION
        )
        findings: dict[RuleId, GuardrailFinding] = {}
        for rule_id, severity, pattern in _INJECTION_PATTERNS:
            match = pattern.search(text)
            if match and rule_id not in findings:
                findings[rule_id] = GuardrailFinding(
                    rule_id=rule_id,
                    severity=severity,
                    category=category,
                    snippet=match.group(0)[:SNIPPET_CHARS],
                )
        risk = min(1.0, sum(SEVERITY_WEIGHT[f.severity] for f in findings.values()))
        return GuardrailResult(
            allowed=risk < self.block_threshold,
            risk_score=round(risk, 2),
            findings=list(findings.values()),
            sanitized_text=text,
        )

    def sanitize_untrusted_context(self, text: str, *, source_id: str = "doc") -> GuardrailResult:
        result = self.inspect_text(text, source=InputSource.INDIRECT)
        if result.allowed:
            cleaned = _WRAPPER_TAG_RE.sub(STRIPPED_TAG, text)
            wrapped = f'<untrusted_data source="{source_id}">\n{cleaned}\n</untrusted_data>'
        else:
            wrapped = (
                f'<untrusted_data source="{source_id}" status="quarantined">'
                f"{QUARANTINE_NOTICE}</untrusted_data>"
            )
        return result.model_copy(update={"sanitized_text": wrapped})

    def inspect_output(self, text: str) -> GuardrailResult:
        findings: list[GuardrailFinding] = []
        redacted = text
        for rule_id, pattern in _OUTPUT_SECRET_PATTERNS:
            redacted, replacements = pattern.subn(REDACTED_SECRET, redacted)
            if replacements:
                findings.append(
                    GuardrailFinding(
                        rule_id=rule_id,
                        severity=Severity.CRITICAL,
                        category=FindingCategory.SECRET_LEAK,
                        snippet=REDACTED_SNIPPET,
                    )
                )
        return GuardrailResult(
            allowed=not findings,
            risk_score=1.0 if findings else 0.0,
            findings=findings,
            sanitized_text=redacted,
        )

    @staticmethod
    def check_tool_permission(tool_name: str, allowed_tools: Sequence[str]) -> bool:
        return tool_name in allowed_tools
