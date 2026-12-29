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

    database_url: str = "postgresql://postgres:dev@localhost:5433/oncall"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dimension: int = 384
    reranker_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"
    model_cache_dir: Path = Path(".cache/models")
