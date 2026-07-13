from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


DEFAULT_SYSTEM_PROMPT = (
    "你是一个友好、简洁的中文语音助手。优先使用自然口语回答，"
    "除非用户要求，否则不要给出过长的列表。"
)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=(".env", ".env.local"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    llm_api_key: str = ""
    llm_base_url: str = "https://api.openai.com/v1"
    llm_model: str = ""
    asr_device: str = "auto"
    edge_tts_voice: str = "zh-CN-XiaoxiaoNeural"
    agent_system_prompt: str = Field(default=DEFAULT_SYSTEM_PROMPT)

    sample_rate: int = 16_000
    vad_chunk_ms: int = 200
    max_utterance_seconds: int = 30
    pre_roll_ms: int = 800
    min_utterance_ms: int = 300
    barge_in_confirm_ms: int = 600
    barge_in_min_rms_db: float = -38.0

    @property
    def llm_configured(self) -> bool:
        return bool(self.llm_api_key.strip() and self.llm_model.strip())


@lru_cache
def get_settings() -> Settings:
    return Settings()
