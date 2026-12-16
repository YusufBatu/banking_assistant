from pathlib import Path
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application configuration loaded from environment variables or .env file."""

    app_name: str = "Bankacılık Ücret ve Komisyon Asistanı"
    app_version: str = "0.1.0"
    app_env: str = "development"
    log_level: str = "INFO"

    data_raw_dir: Path = Path("data/raw")
    data_processed_dir: Path = Path("data/processed")
    chroma_db_dir: Path = Path("db")

    embedding_model_name: str = "./Bilge-embedding-1B"
    embedding_device: str = "cpu"
    embedding_batch_size: int = 1

    reranker_enabled: bool = False
    reranker_device: str = "cpu"
    max_upload_size_mb: int = Field(default=25, ge=1, le=100)

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


settings = Settings()
