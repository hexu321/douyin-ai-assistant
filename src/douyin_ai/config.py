"""Environment-driven configuration for Douyin Video AI Assistant."""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass
from pathlib import Path


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    db_path: Path
    work_dir: Path
    host: str
    port: int
    ffmpeg_bin: str | None
    ffprobe_bin: str | None
    bailian_api_key: str | None
    bailian_asr_endpoint: str
    bailian_asr_model: str
    whisper_model_size: str
    whisper_prefer_cuda: bool
    min_transcript_chars: int
    openai_api_key: str | None
    openai_base_url: str
    openai_model: str
    http_timeout_sec: float

    @classmethod
    def from_env(cls) -> "Settings":
        db_path = Path(os.getenv("DOUYIN_AI_DB_PATH", "./data/knowledge.db")).expanduser()
        work_dir = Path(os.getenv("DOUYIN_AI_WORK_DIR", "./data/downloads")).expanduser()
        ffmpeg_bin = os.getenv("FFMPEG_BIN") or shutil.which("ffmpeg")
        ffprobe_bin = os.getenv("FFPROBE_BIN") or shutil.which("ffprobe")
        return cls(
            db_path=db_path,
            work_dir=work_dir,
            host=os.getenv("DOUYIN_AI_HOST", "127.0.0.1"),
            port=int(os.getenv("DOUYIN_AI_PORT", "8000")),
            ffmpeg_bin=ffmpeg_bin,
            ffprobe_bin=ffprobe_bin,
            bailian_api_key=os.getenv("BAILIAN_API_KEY") or os.getenv("DASHSCOPE_API_KEY") or None,
            bailian_asr_endpoint=os.getenv(
                "BAILIAN_ASR_ENDPOINT",
                "https://dashscope.aliyuncs.com/api/v1/services/audio/asr/transcription",
            ),
            bailian_asr_model=os.getenv("BAILIAN_ASR_MODEL", "paraformer-v2"),
            whisper_model_size=os.getenv("WHISPER_MODEL_SIZE", "small"),
            whisper_prefer_cuda=_env_bool("WHISPER_PREFER_CUDA", True),
            min_transcript_chars=int(os.getenv("MIN_TRANSCRIPT_CHARS", "12")),
            openai_api_key=os.getenv("OPENAI_API_KEY") or None,
            openai_base_url=os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/"),
            openai_model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
            http_timeout_sec=float(os.getenv("DOUYIN_AI_HTTP_TIMEOUT", "25.0")),
        )

    @property
    def has_llm(self) -> bool:
        return bool(self.openai_api_key)

    @property
    def has_cloud_asr(self) -> bool:
        return bool(self.bailian_api_key)
