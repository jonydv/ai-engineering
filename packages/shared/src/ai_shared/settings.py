from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from ai_shared.constants import DEFAULT_LLM_BASE_URL, DEFAULT_LLM_MODEL, ENCODING


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding=ENCODING, extra="ignore")

    llm_base_url: str = DEFAULT_LLM_BASE_URL
    llm_api_key: SecretStr = SecretStr("")
    llm_small_model: str = DEFAULT_LLM_MODEL
    llm_large_model: str | None = None
    llm_timeout_s: float = 30.0
