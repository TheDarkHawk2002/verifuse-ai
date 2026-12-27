from __future__ import annotations

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "VeriFuse AI"
    app_version: str = "1.0.0"
    api_prefix: str = "/api"

    base_dir: Path = Path(__file__).resolve().parent.parent
    artifacts_dir: Path = base_dir / "artifacts"
    demos_dir: Path = base_dir / "artifacts" / "demos"
    models_dir: Path = base_dir / "artifacts" / "models"
    mlruns_dir: Path = base_dir / "mlruns"

    # Optional external LLM enrichment (100% offline/deterministic by default!)
    llm_provider: str = "local_grounded"  # local_grounded | ollama | anthropic | openai
    anthropic_api_key: str | None = None
    openai_api_key: str | None = None
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.2"

    # Calibrated decision thresholds (tuned for label_smoothing=0.08 + temperature scaling; max_ent=ln(5)=1.61)
    ood_confidence_threshold: float = 0.52
    ood_entropy_threshold: float = 1.25
    injection_block_threshold: float = 0.55

    model_config = SettingsConfigDict(env_prefix="VERIFUSE_", extra="ignore")


settings = Settings()
settings.artifacts_dir.mkdir(parents=True, exist_ok=True)
settings.demos_dir.mkdir(parents=True, exist_ok=True)
settings.models_dir.mkdir(parents=True, exist_ok=True)
