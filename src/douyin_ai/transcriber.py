"""3-Tier Fault-Tolerant Transcription Pipeline.

Tier 1: Cloud ASR (Aliyun Bailian / DashScope compatible) with defensive response parsing.
Tier 2: Local ffmpeg (16kHz mono WAV) + faster-whisper (CUDA-first, CPU int8 fallback).
Tier 3: Metadata / title graceful fallback so batch pipelines never crash mid-run.
"""

from __future__ import annotations

import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Protocol

import httpx

from .config import Settings
from .parser import ParsedVideo


@dataclass
class TranscriptSegment:
    start: float
    end: float
    text: str


@dataclass
class TranscriptResult:
    video_id: str
    text: str
    tier: str  # "provided" | "tier1_cloud" | "tier2_local_cuda" | "tier2_local_cpu_int8" | "tier3_title_fallback"
    fallback_chain: list[str] = field(default_factory=list)
    latency_ms: float = 0.0
    warnings: list[str] = field(default_factory=list)
    segments: list[TranscriptSegment] = field(default_factory=list)
    device_used: str = "none"


class CloudASRProvider(Protocol):
    def transcribe(self, media_url: str, video: ParsedVideo) -> tuple[str, list[TranscriptSegment]]:
        ...


class LocalASRProvider(Protocol):
    def transcribe(
        self, media_url_or_path: str, video: ParsedVideo
    ) -> tuple[str, list[TranscriptSegment], str]:
        """Returns (text, segments, device_used)."""
        ...


def parse_bailian_asr_response(payload: Any) -> tuple[str, list[TranscriptSegment]]:
    """Defensively extract transcript text and optional segments from Bailian/DashScope JSON."""
    if not isinstance(payload, dict):
        raise ValueError("Cloud ASR response is not a JSON object")

    segments: list[TranscriptSegment] = []
    texts: list[str] = []

    output = payload.get("output") if isinstance(payload.get("output"), dict) else payload

    # Shape A: output.text
    direct_text = output.get("text")
    if isinstance(direct_text, str) and direct_text.strip():
        texts.append(direct_text.strip())

    # Shape B: output.sentences -> [{begin_time, end_time, text}]
    sentences = output.get("sentences")
    if isinstance(sentences, list):
        for s in sentences:
            if not isinstance(s, dict):
                continue
            t = str(s.get("text") or "").strip()
            if t:
                start = float(s.get("begin_time") or s.get("start") or 0.0)
                end = float(s.get("end_time") or s.get("end") or start)
                if start > 1000 or end > 1000:
                    start, end = start / 1000.0, end / 1000.0
                segments.append(TranscriptSegment(start=round(start, 2), end=round(end, 2), text=t))

    # Shape C: transcripts -> [{text, sentences: [...]}]
    transcripts = payload.get("transcripts") or output.get("transcripts")
    if isinstance(transcripts, list) and not texts:
        for tr in transcripts:
            if not isinstance(tr, dict):
                continue
            t = str(tr.get("text") or "").strip()
            if t:
                texts.append(t)
            for s in tr.get("sentences") or []:
                if isinstance(s, dict) and str(s.get("text") or "").strip():
                    st = float(s.get("begin_time") or s.get("start") or 0.0)
                    en = float(s.get("end_time") or s.get("end") or st)
                    if st > 1000 or en > 1000:
                        st, en = st / 1000.0, en / 1000.0
                    segments.append(TranscriptSegment(start=round(st, 2), end=round(en, 2), text=str(s["text"]).strip()))

    combined = " ".join(texts).strip()
    if not combined and segments:
        combined = " ".join(seg.text for seg in segments).strip()

    if not combined:
        code = payload.get("code") or output.get("task_status") or "empty_transcript"
        raise ValueError(f"Cloud ASR returned empty transcript (status={code})")

    return combined, segments


class BailianCloudASRAdapter:
    """HTTP adapter for Aliyun Bailian / DashScope compatible ASR endpoints."""

    def __init__(self, settings: Settings, client: httpx.Client | None = None) -> None:
        self.settings = settings
        self._client = client

    def transcribe(self, media_url: str, video: ParsedVideo) -> tuple[str, list[TranscriptSegment]]:
        if not self.settings.bailian_api_key:
            raise RuntimeError("BAILIAN_API_KEY is not configured")
        if not media_url:
            raise ValueError("media_url is empty")

        headers = {
            "Authorization": f"Bearer {self.settings.bailian_api_key}",
            "Content-Type": "application/json",
        }
        body = {
            "model": self.settings.bailian_asr_model,
            "input": {"file_urls": [media_url]},
            "parameters": {"language_hints": ["zh", "en"]},
        }

        if self._client is not None:
            resp = self._client.post(
                self.settings.bailian_asr_endpoint,
                headers=headers,
                json=body,
                timeout=self.settings.http_timeout_sec,
            )
            resp.raise_for_status()
            return parse_bailian_asr_response(resp.json())

        with httpx.Client(timeout=self.settings.http_timeout_sec) as client:
            resp = client.post(self.settings.bailian_asr_endpoint, headers=headers, json=body)
            resp.raise_for_status()
            return parse_bailian_asr_response(resp.json())


def extract_wav_16k_mono(input_path: Path, output_wav: Path, ffmpeg_bin: str) -> Path:
    """Convert media file to 16kHz mono PCM WAV using ffmpeg."""
    cmd = [
        ffmpeg_bin,
        "-y",
        "-i",
        str(input_path),
        "-vn",
        "-ar",
        "16000",
        "-ac",
        "1",
        "-acodec",
        "pcm_s16le",
        str(output_wav),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "ffmpeg failed").strip()[-300:]
        raise RuntimeError(f"ffmpeg conversion failed (code={proc.returncode}): {err}")
    return output_wav


class LocalWhisperAdapter:
    """Tier 2 local fallback: download media -> ffmpeg 16k mono WAV -> faster-whisper (CUDA -> CPU int8)."""

    def __init__(
        self,
        settings: Settings,
        model_loader: Callable[[str, str, str], Any] | None = None,
    ) -> None:
        self.settings = settings
        self._model_loader = model_loader

    def _load_whisper(self, device: str, compute_type: str) -> Any:
        if self._model_loader is not None:
            return self._model_loader(self.settings.whisper_model_size, device, compute_type)
        try:
            from faster_whisper import WhisperModel  # type: ignore
        except ImportError as exc:
            raise RuntimeError("faster-whisper is not installed (pip install '.[local-asr]')") from exc
        return WhisperModel(self.settings.whisper_model_size, device=device, compute_type=compute_type)

    def _prepare_audio(self, media_url_or_path: str, tmpdir: Path) -> Path:
        ffmpeg_bin = self.settings.ffmpeg_bin
        if not ffmpeg_bin:
            raise RuntimeError("ffmpeg binary not found in PATH or FFMPEG_BIN")

        src_path = Path(media_url_or_path)
        if not src_path.exists():
            if not media_url_or_path.startswith(("http://", "https://")):
                raise FileNotFoundError(f"Local media file not found: {media_url_or_path}")
            src_path = tmpdir / "input_media.mp4"
            with httpx.Client(timeout=self.settings.http_timeout_sec, follow_redirects=True) as client:
                with client.stream("GET", media_url_or_path) as resp:
                    resp.raise_for_status()
                    with src_path.open("wb") as fh:
                        for chunk in resp.iter_bytes():
                            fh.write(chunk)

        wav_path = tmpdir / "audio_16k_mono.wav"
        return extract_wav_16k_mono(src_path, wav_path, ffmpeg_bin)

    def transcribe(
        self, media_url_or_path: str, video: ParsedVideo
    ) -> tuple[str, list[TranscriptSegment], str]:
        with tempfile.TemporaryDirectory(prefix="douyin_ai_") as tmp:
            wav_path = self._prepare_audio(media_url_or_path, Path(tmp))

            attempts: list[tuple[str, str]] = (
                [("cuda", "float16"), ("cpu", "int8")]
                if self.settings.whisper_prefer_cuda
                else [("cpu", "int8")]
            )
            last_err: Exception | None = None
            for device, compute_type in attempts:
                try:
                    model = self._load_whisper(device, compute_type)
                    raw_segments, _info = model.transcribe(str(wav_path), vad_filter=True)
                    segments: list[TranscriptSegment] = []
                    texts: list[str] = []
                    for seg in raw_segments:
                        t = str(getattr(seg, "text", "") or "").strip()
                        if t:
                            st = round(float(getattr(seg, "start", 0.0)), 2)
                            en = round(float(getattr(seg, "end", st)), 2)
                            segments.append(TranscriptSegment(start=st, end=en, text=t))
                            texts.append(t)
                    combined = " ".join(texts).strip()
                    if not combined:
                        raise ValueError(f"Whisper ({device}/{compute_type}) returned empty transcript")
                    device_tag = "cuda" if device == "cuda" else "cpu_int8"
                    return combined, segments, device_tag
                except Exception as exc:  # noqa: BLE001
                    last_err = exc
                    continue

            raise RuntimeError(f"Local Whisper failed on all devices: {last_err}")


class FaultTolerantTranscriber:
    """Orchestrates the 3-tier transcription pipeline with strict fallback telemetry."""

    def __init__(
        self,
        settings: Settings,
        cloud_provider: CloudASRProvider | None = None,
        local_provider: LocalASRProvider | None = None,
    ) -> None:
        self.settings = settings
        self.cloud_provider = cloud_provider or BailianCloudASRAdapter(settings)
        self.local_provider = local_provider or LocalWhisperAdapter(settings)

    def transcribe(
        self,
        video: ParsedVideo,
        transcript_override: str | None = None,
    ) -> TranscriptResult:
        t0 = time.perf_counter()
        fallback_chain: list[str] = []
        warnings: list[str] = list(video.warnings)
        min_chars = self.settings.min_transcript_chars

        # Fast-path: caller supplied verified transcript text directly
        if transcript_override and len(transcript_override.strip()) >= min_chars:
            return TranscriptResult(
                video_id=video.video_id,
                text=transcript_override.strip(),
                tier="provided",
                fallback_chain=["provided_transcript"],
                latency_ms=round((time.perf_counter() - t0) * 1000, 2),
                warnings=warnings,
                device_used="none",
            )

        media_target = video.media_url or ""

        # Tier 1: Cloud ASR
        if media_target:
            try:
                text, segments = self.cloud_provider.transcribe(media_target, video)
                if len(text.strip()) < min_chars:
                    raise ValueError(f"transcript_too_short({len(text.strip())}<{min_chars})")
                fallback_chain.append("tier1_cloud_ok")
                return TranscriptResult(
                    video_id=video.video_id,
                    text=text.strip(),
                    tier="tier1_cloud",
                    fallback_chain=fallback_chain,
                    latency_ms=round((time.perf_counter() - t0) * 1000, 2),
                    warnings=warnings,
                    segments=segments,
                    device_used="cloud",
                )
            except Exception as exc:  # noqa: BLE001
                reason = f"{type(exc).__name__}:{str(exc)[:120]}"
                fallback_chain.append(f"tier1_cloud_failed:{reason}")
                warnings.append(f"tier1_failed:{type(exc).__name__}")
        else:
            fallback_chain.append("tier1_cloud_skipped:no_media_url")

        # Tier 2: Local ffmpeg + faster-whisper (CUDA -> CPU int8)
        if media_target:
            try:
                text, segments, device_used = self.local_provider.transcribe(media_target, video)
                if len(text.strip()) < min_chars:
                    raise ValueError(f"transcript_too_short({len(text.strip())}<{min_chars})")
                tier = "tier2_local_cuda" if device_used == "cuda" else "tier2_local_cpu_int8"
                fallback_chain.append(f"{tier}_ok")
                return TranscriptResult(
                    video_id=video.video_id,
                    text=text.strip(),
                    tier=tier,
                    fallback_chain=fallback_chain,
                    latency_ms=round((time.perf_counter() - t0) * 1000, 2),
                    warnings=warnings,
                    segments=segments,
                    device_used=device_used,
                )
            except Exception as exc:  # noqa: BLE001
                reason = f"{type(exc).__name__}:{str(exc)[:120]}"
                fallback_chain.append(f"tier2_local_failed:{reason}")
                warnings.append(f"tier2_failed:{type(exc).__name__}")
        else:
            fallback_chain.append("tier2_local_skipped:no_media_url")

        # Tier 3: Title / metadata graceful fallback
        fallback_chain.append("tier3_title_fallback")
        warnings.append("degraded_to_title_fallback")
        fallback_text = f"【标题兜底】{video.title}（作者：{video.author}）"
        return TranscriptResult(
            video_id=video.video_id,
            text=fallback_text,
            tier="tier3_title_fallback",
            fallback_chain=fallback_chain,
            latency_ms=round((time.perf_counter() - t0) * 1000, 2),
            warnings=warnings,
            segments=[],
            device_used="fallback",
        )
