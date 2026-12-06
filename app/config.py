"""Settings, read from environment variables or a local .env file."""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    groq_api_key: str = ""
    primary_model: str = "openai/gpt-oss-120b"
    fallback_model: str = "openai/gpt-oss-20b"

    max_retries: int = 3      # tries per model before moving to the fallback
    max_steps: int = 12       # the agent loop never runs longer than this
    history_turns: int = 6    # short-term memory: how many recent user turns to keep

    rate_limit_per_minute: int = 10
    data_dir: str = "data"    # preferences.json and plans/ live here

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


@lru_cache
def get_settings() -> Settings:
    return Settings()
