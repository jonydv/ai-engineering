from pathlib import Path

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from oncall.core.constants import DEFAULT_LLM_BASE_URL, DEFAULT_LLM_MODEL, ENCODING


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding=ENCODING, extra="ignore")

    llm_base_url: str = DEFAULT_LLM_BASE_URL
    llm_api_key: SecretStr = SecretStr("")
    llm_small_model: str = DEFAULT_LLM_MODEL
    llm_large_model: str | None = None
    llm_timeout_s: float = 90.0
    llm_reasoning: bool = False
    incident_id: str = "bad_deploy-1"
    approval_secret: SecretStr = SecretStr("")

    api_key: SecretStr = SecretStr("")
    rate_limit_per_minute: int = 20
    daily_token_budget: int = 500_000
    daily_cost_budget_usd: float = 1.0
    cache_ttl_s: float = 3600.0

    injection_classifier_enabled: bool = True
    injection_classifier_model: str = "protectai/deberta-v3-base-prompt-injection-v2"
    injection_classifier_revision: str = "90c9989b1a342275dd0d1a95aad283c04e075671"
    injection_threshold: float = 0.5

    langfuse_public_key: str = ""
    langfuse_secret_key: SecretStr = SecretStr("")
    langfuse_base_url: str = "https://cloud.langfuse.com"

    database_url: str = "postgresql://postgres:dev@localhost:5433/oncall"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dimension: int = 384
    reranker_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"
    model_cache_dir: Path = Path(".cache/models")
