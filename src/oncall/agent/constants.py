from enum import StrEnum


class Node(StrEnum):
    MODEL = "model"
    APPROVE = "approve"
    TOOLS = "tools"


class StopReason(StrEnum):
    REPORTED = "reported"
    MAX_STEPS = "max_steps"
    MAX_TOKENS = "max_tokens"
    MAX_COST = "max_cost"
    NO_TOOL_CALL = "no_tool_call"


REPORT_TOOL = "submit_report"
REPORT_DESCRIPTION = "Finish the investigation. Call this exactly once, at the end."
MAX_OBSERVATION_CHARS = 6000
MAX_REMINDERS = 1
RECURSION_PER_STEP = 3
