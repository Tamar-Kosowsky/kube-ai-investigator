from pathlib import Path

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore", env_ignore_empty=True)

    api_token: SecretStr = Field(min_length=12)
    openai_api_key: SecretStr | None = None
    model_name: str = "gpt-6-luna"
    eval_model_name: str = "gpt-6-luna"
    model_reasoning_effort: str = "none"
    namespace: str = "agent-demo"
    cluster_id: str = "personal-kind"
    kubeconfig: Path = Path(".credentials/reader.yaml")
    writer_kubeconfig: Path = Path(".credentials/writer.yaml")
    data_dir: Path = Path("data")
    runbook_dir: Path = Path("runbooks")
    reranker_cache: Path = Path("/tmp/flashrank")
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_cache: Path = Path("/opt/fastembed")
    qdrant_url: str = "http://localhost:6333"
    session_retention_days: int = Field(default=30, ge=1)
    context_trigger: int = 6000
    context_target: int = 4000
    context_limit: int = 8000
    max_model_calls: int = 12
    max_tool_calls: int = 16
    max_input_tokens: int = 40000
    investigation_timeout: int = 180
    verification_timeout: int = 90
    cache_similarity: float = 0.90
    decision_routing_enabled: bool = True
    decision_min_confidence: float = Field(default=0.85, ge=0, le=1)
    decision_timeout: float = Field(default=5.0, gt=0)
    background_poll_seconds: float = Field(default=1.0, gt=0)
    background_job_timeout: float = Field(default=90.0, gt=0)
    langfuse_public_key: str = ""
    langfuse_secret_key: SecretStr | None = None
    langfuse_base_url: str = "https://cloud.langfuse.com"

    @model_validator(mode="after")
    def validate_limits(self):
        if self.openai_api_key and not self.openai_api_key.get_secret_value().strip():
            self.openai_api_key = None
        if self.langfuse_secret_key and not self.langfuse_secret_key.get_secret_value().strip():
            self.langfuse_secret_key = None
        if not 0 < self.context_target < self.context_trigger < self.context_limit:
            raise ValueError("Context target < trigger < limit is required")
        return self
