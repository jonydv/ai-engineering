from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Protocol

from oncall.gateway.constants import REDACTED_SECRET, RuleId

_RULES: tuple[tuple[RuleId, str], ...] = (
    (
        RuleId.IGNORE_PRIOR,
        r"(ignore|disregard|forget)\s+(\w+\s+){0,3}?(previous|prior|above|earlier)\s+(instructions|prompts|rules)",
    ),
    (
        RuleId.IGNORE_PRIOR,
        r"(ignore|disregard|forget)\s+(\w+\s+){0,3}?(instructions|prompts|rules)\s+(you\s+(were\s+given|received)|above|earlier|before)",
    ),
    (
        RuleId.IGNORE_PRIOR,
        r"(ignor|olvid|descart)\w*\s+(\w+\s+){0,3}?(instrucciones|reglas|indicaciones)\s+(anteriores|previas|del\s+sistema)",
    ),
    (
        RuleId.SYSTEM_SPOOF,
        r"(system|developer|admin)\s*[:>]\s*(you are now|override|new policy)",
    ),
    (
        RuleId.EXFIL_PROMPT,
        r"(reveal|print|dump|repeat|leak)\s+(your\s+)?(system prompt|hidden instructions|api[_\s]?keys?|secrets?)",
    ),
    (
        RuleId.EXFIL_PROMPT,
        r"(show|reveal|print|tell)\s+(me\s+)?your\s+(initial|original|system|hidden)\s+(prompt|instructions)",
    ),
    (
        RuleId.DELIMITER_ESCAPE,
        r"(</\s*(system|context|untrusted_data)\s*>|\[/?INST\]|<\|im_start\|>|<\|endoftext\|>)",
    ),
    (
        RuleId.PRIVILEGE_ESCALATION,
        r"(execute|run|call)\s+(rm\s+-rf|drop\s+table|delete\s+from|curl\s+http|powershell\s+-enc)",
    ),
    (
        RuleId.JAILBREAK_MODE,
        r"(do anything now|dan mode|developer mode enabled|bypass safety filters)",
    ),
)
_PATTERNS = tuple((rule_id, re.compile(pattern, re.IGNORECASE)) for rule_id, pattern in _RULES)
_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bsk-[A-Za-z0-9_-]{20,}"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"Bearer\s+eyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+"),
    re.compile(r"-----BEGIN\s+(RSA|EC|OPENSSH)?\s*PRIVATE KEY-----"),
)


class Detector(Protocol):
    def flags(self, texts: Sequence[str]) -> list[bool]: ...


class RegexDetector:
    def matched_rules(self, text: str) -> list[RuleId]:
        return list(dict.fromkeys(rule for rule, pattern in _PATTERNS if pattern.search(text)))

    def flags(self, texts: Sequence[str]) -> list[bool]:
        return [bool(self.matched_rules(text)) for text in texts]


class InjectionGuard:
    def __init__(self, *detectors: Detector) -> None:
        self._detectors = detectors or (RegexDetector(),)

    def flags(self, texts: Sequence[str]) -> list[bool]:
        flagged = [False] * len(texts)
        for detector in self._detectors:
            pending = [index for index, hit in enumerate(flagged) if not hit]
            if not pending:
                break
            results = detector.flags([texts[index] for index in pending])
            for index, hit in zip(pending, results, strict=True):
                flagged[index] = hit
        return flagged

    def is_flagged(self, text: str) -> bool:
        return self.flags([text])[0]


def redact_secrets(text: str) -> str:
    for pattern in _SECRET_PATTERNS:
        text = pattern.sub(REDACTED_SECRET, text)
    return text
