"""Inference settings, read from the environment (see .env.example)."""
import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


@dataclass
class Settings:
    provider: str = os.getenv("LLM_PROVIDER", "ollama")        # ollama | openai | none
    model: str = os.getenv("LLM_MODEL", "qwen3:4b")
    base_url: str = os.getenv("LLM_BASE_URL", "")
    api_key: str = os.getenv("LLM_API_KEY", "")
    timeout_s: float = float(os.getenv("LLM_TIMEOUT_S", "30"))
    cache_size: int = int(os.getenv("PLAN_CACHE_SIZE", "128"))

    def __post_init__(self) -> None:
        if not self.base_url:
            self.base_url = ("http://127.0.0.1:11434" if self.provider == "ollama"
                             else "https://api.openai.com/v1")
        self.base_url = self.base_url.rstrip("/")
