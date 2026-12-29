from enum import StrEnum


class Severity(StrEnum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class FindingCategory(StrEnum):
    DIRECT_INJECTION = "direct_injection"
    INDIRECT_INJECTION = "indirect_injection"
    SECRET_LEAK = "secret_leak"


class InputSource(StrEnum):
    DIRECT = "direct"
    INDIRECT = "indirect"


class RuleId(StrEnum):
    IGNORE_PRIOR = "INJ_IGNORE_PRIOR"
    SYSTEM_SPOOF = "INJ_SYSTEM_SPOOF"
    EXFIL_PROMPT = "INJ_EXFIL_PROMPT"
    DELIMITER_ESCAPE = "INJ_DELIMITER_ESCAPE"
    PRIVILEGE_ESCALATION = "INJ_PRIVILEGE_ESCALATION"
    JAILBREAK_MODE = "INJ_JAILBREAK_MODE"
    LEAK_OPENAI_KEY = "LEAK_OPENAI_KEY"
    LEAK_AWS_KEY = "LEAK_AWS_KEY"
    LEAK_BEARER_JWT = "LEAK_BEARER_JWT"
    LEAK_PRIVATE_KEY = "LEAK_PRIVATE_KEY"


class RouteTier(StrEnum):
    SMALL = "small"
    FRONTIER = "frontier"
    CACHE = "cache"
    BLOCKED = "blocked"


SEVERITY_WEIGHT = {
    Severity.LOW: 0.2,
    Severity.MEDIUM: 0.4,
    Severity.HIGH: 0.7,
    Severity.CRITICAL: 1.0,
}
BLOCK_THRESHOLD = 0.7
NO_MODEL = "none"
BLOCKED_ANSWER = "Request blocked by security policy: suspected prompt injection."
REFERENCE_DATA_TEMPLATE = "Reference data:\n{data}"
