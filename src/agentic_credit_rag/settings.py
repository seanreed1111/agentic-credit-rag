"""All configuration, read once at startup.

``cli.main()`` builds one ``Settings`` and passes it down. Nothing else in the package reads
environment variables: ruff's banned-api rule and ``tests/unit/test_no_env_access.py`` fail
the build if anything does. Tests build their own ``Settings`` with keyword arguments.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

Effort = Literal["low", "medium", "high", "xhigh", "max"]


class Settings(BaseSettings):
    """Typed config from ``ACR_*`` variables, ``ANTHROPIC_API_KEY`` and an optional ``.env``."""

    model_config = SettingsConfigDict(
        env_prefix="ACR_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    anthropic_api_key: SecretStr | None = Field(
        default=None,
        validation_alias="ANTHROPIC_API_KEY",
        description="Claude API key. Without it, the bundled Claude Code CLI uses its own login.",
    )

    # Corpus and index. The defaults match credit-agreement-rag, so chunk ids match its baseline.
    data_dir: Path = Path("data")
    edgar_user_agent: str | None = Field(
        default=None, description="Name and contact email SEC asks every client to send."
    )
    embedding_model: str = "nomic-ai/nomic-embed-text-v1.5"
    chunk_words: int = Field(default=400, ge=1)
    chunk_overlap_words: int = Field(default=60, ge=0)
    top_k: int = Field(default=8, ge=1, le=20, description="Chunks per search, unless asked.")

    # The agent. Same model and effort as credit-agreement-rag's answerer.
    model: str = "claude-opus-5-5"
    effort: Effort = "medium"
    max_turns: int = Field(default=12, ge=1, description="Agent loop turns allowed per question.")
    max_budget_usd: float = Field(default=0.50, gt=0, description="Spend allowed per question.")
    logs_prompts: bool = Field(default=False, description="Include question text in logs.")

    # The eval's judge. Same model and effort as credit-agreement-rag's judge.
    judge_model: str = "claude-opus-5-5"
    judge_effort: Effort = "low"
    eval_max_concurrency: int = Field(default=4, ge=1)
    # Judge cost only; the agent's cost is what the SDK reports. Claude Opus 5.5 list prices
    # per million tokens, as in credit-agreement-rag.
    price_input_per_mtok: float = 4.0
    price_output_per_mtok: float = 20.0

    tests_use_live_api: bool = Field(
        default=False, description="Run tests marked `live`, which call Claude and cost money."
    )

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def index_dir(self) -> Path:
        return self.data_dir / "index" / "plain"

    @property
    def models_dir(self) -> Path:
        """Where fastembed keeps the embedding model, so a reboot doesn't re-download it."""
        return self.data_dir / "models"
