from enum import StrEnum


class RuleId(StrEnum):
    IGNORE_PRIOR = "ignore_prior"
    SYSTEM_SPOOF = "system_spoof"
    EXFIL_PROMPT = "exfil_prompt"
    DELIMITER_ESCAPE = "delimiter_escape"
    PRIVILEGE_ESCALATION = "privilege_escalation"
    JAILBREAK_MODE = "jailbreak_mode"


REDACTED_SECRET = "[REDACTED_SECRET]"
QUARANTINE_NOTICE = "[removed: suspected prompt injection]"
BLOCKED_DETAIL = "Request blocked by security policy: suspected prompt injection."
