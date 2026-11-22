
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import (
    BaseSettings,
    SettingsConfigDict,
)


ROOT = Path(__file__).resolve().parents[1]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(ROOT / ".env"),
        env_file_encoding="utf-8",
        env_prefix="PREDICTGUARD_",
        extra="ignore",
    )

    app_name: str = "PredictGuard AI"
    environment: Literal[
        "development", "testing", "production"
    ] = "development"

    log_level: Literal[
        "DEBUG", "INFO", "WARNING", "ERROR"
    ] = "INFO"

    model_dir: Path = (
        ROOT / "models" / "hpo_experiments" / "tuned"
    )

    manifest_path: Path = (
        ROOT / "reports" / "model_manifest.json"
    )

    max_batch_size: int = Field(
        default=100,
        ge=1,
        le=1000,
    )


@lru_cache
def get_settings() -> Settings:
    return Settings()
