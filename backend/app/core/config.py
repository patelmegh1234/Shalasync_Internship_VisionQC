"""Configuration, quantization gate thresholds, and object storage settings for VisionQC."""

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="VISIONQC_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "VisionQC Edge Defect & Active Learning API"
    app_version: str = "1.0.0"
    environment: str = "production"

    base_dir: Path = Field(default_factory=lambda: Path(__file__).resolve().parents[2])
    artifacts_dir: Path = Field(default_factory=lambda: Path(__file__).resolve().parents[2] / "artifacts")
    samples_dir: Path = Field(default_factory=lambda: Path(__file__).resolve().parents[2] / "samples")
    object_store_dir: Path = Field(
        default_factory=lambda: Path(__file__).resolve().parents[2] / "storage" / "minio_bucket"
    )
    database_url: str = "sqlite:///./visionqc_registry.db"

    # Optional external MinIO endpoint (falls back to local S3-compatible bucket dir)
    minio_endpoint: str = ""
    minio_access_key: str = ""
    minio_secret_key: str = ""

    # Image & batcher bounds
    input_size: int = 128
    max_image_bytes: int = 10 * 1024 * 1024
    max_batch_size: int = 8
    max_batch_wait_ms: int = 12
    max_queue_depth: int = 64

    # Uncertainty sampling thresholds
    entropy_route_threshold: float = 0.55
    margin_route_threshold: float = 0.25
    conf_threshold: float = 0.42

    # Model promotion gates
    min_speedup_gate: float = 2.0
    max_map_drop_pct_gate: float = 1.5
    min_map_50_gate: float = 0.70

    # Security
    cors_origins: list[str] = Field(
        default_factory=lambda: [
            "http://localhost:5175",
            "http://localhost:3000",
            "http://127.0.0.1:5175",
        ]
    )
    api_key_enabled: bool = False
    api_key: str = ""
    rate_limit_inspect: str = "120/minute"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
