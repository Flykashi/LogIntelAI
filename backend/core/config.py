"""Application settings loaded from environment variables / .env (never hard-coded secrets)."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import List, Optional

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=str(PROJECT_ROOT / ".env"), extra="ignore", env_ignore_empty=True)

    app_mode: str = Field("demo", description="demo = no LLM calls; live = use Groq when key+model are set")
    groq_api_key: str = ""
    groq_model: str = ""
    llm_timeout_s: float = 20.0
    llm_max_retries: int = 3
    llm_cache_size: int = 2048

    cors_origins: str = "http://localhost:8501,http://127.0.0.1:8501"
    rate_limit_per_minute: int = 240
    max_upload_mb: int = 10
    max_batch_size: int = 5000

    database_path: str = "./data/resolveai.db"
    chroma_persist_directory: str = "./data/chroma"
    model_dir: str = "./models"
    reports_dir: str = "./reports"
    knowledge_base_dir: str = "./data/knowledge_base"
    samples_dir: str = "./data/samples"

    embedding_model: str = "all-MiniLM-L6-v2"
    embedding_backend: str = "auto"  # auto | sentence-transformers | hashing
    reranker_model: str = ""  # optional cross-encoder id, e.g. cross-encoder/ms-marco-MiniLM-L-6-v2

    ml_confidence_threshold: Optional[float] = None  # None = use the threshold tuned on validation data and stored with the model
    classifier_run: str = "auto"  # models/<run>; auto = combined if trained, else synthetic
    classifier_model: str = "auto"  # auto | minilm_lr | tfidf_lr | tfidf_svm
    data_dir: str = "./data"
    chunk_size: int = 800
    chunk_overlap: int = 120
    retrieval_top_k: int = 5
    rrf_k: int = 60
    legacy_llm_sources: str = "LegacyCRM"

    agent_max_iterations: int = 2
    agent_timeout_s: float = 60.0
    log_level: str = "INFO"

    def resolve(self, p: str) -> Path:
        path = Path(p)
        return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()

    @property
    def db_path(self) -> Path:
        return self.resolve(self.database_path)

    @property
    def chroma_dir(self) -> Path:
        return self.resolve(self.chroma_persist_directory)

    @property
    def models_path(self) -> Path:
        return self.resolve(self.model_dir)

    @property
    def reports_path(self) -> Path:
        return self.resolve(self.reports_dir)

    @property
    def embedding_cache_path(self) -> Path:
        return self.models_path / "cache"

    @property
    def kb_store_path(self) -> Path:
        return self.db_path.parent / "kb_store"

    @property
    def kb_path(self) -> Path:
        return self.resolve(self.knowledge_base_dir)

    @property
    def samples_path(self) -> Path:
        return self.resolve(self.samples_dir)

    @property
    def cors_list(self) -> List[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    @property
    def legacy_sources(self) -> set:
        return {s.strip() for s in self.legacy_llm_sources.split(",") if s.strip()}

    @property
    def llm_configured(self) -> bool:
        return bool(self.groq_api_key.strip() and self.groq_model.strip())

    @property
    def llm_enabled(self) -> bool:
        return self.app_mode.lower() == "live" and self.llm_configured

    def masked_key(self) -> str:
        k = self.groq_api_key.strip()
        if not k:
            return "(not set)"
        return k[:4] + "…" + "*" * 6 if len(k) > 8 else "*" * len(k)


@lru_cache
def get_settings() -> Settings:
    return Settings()
