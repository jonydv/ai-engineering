from enum import StrEnum


class Role(StrEnum):
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"


class ModelAlias(StrEnum):
    SMALL = "small-fast"
    LARGE = "frontier-reasoning"


class SpanKind(StrEnum):
    INTERNAL = "internal"
    SERVER = "server"
    LLM = "llm"
    TOOL = "tool"
    AGENT = "agent"
    RETRIEVER = "retriever"
    SECURITY = "security"
    OPTIMIZER = "optimizer"
    CACHE = "cache"


class SpanStatus(StrEnum):
    OK = "ok"
    ERROR = "error"


DEFAULT_LLM_BASE_URL = "https://api.openai.com/v1"
DEFAULT_LLM_MODEL = "openrouter/auto"
OPENROUTER_HOST = "openrouter.ai"
OPENROUTER_FREE_MODEL = "openrouter/free"
OPENROUTER_TITLE = "AI Engineering Portfolio"
CHAT_COMPLETIONS_PATH = "/chat/completions"
ENCODING = "utf-8"
