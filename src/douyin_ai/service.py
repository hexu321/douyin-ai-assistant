"""High-level orchestration service shared by FastAPI routes and MCP Server tools."""

from __future__ import annotations

from typing import Any

from .config import Settings
from .demo_data import DEMO_VIDEOS
from .parser import parse_douyin_payload, parse_share_text
from .rag import AskResponse, HybridRAGStore, SearchHit
from .summarizer import NoteSummarizer
from .transcriber import CloudASRProvider, FaultTolerantTranscriber, LocalASRProvider, TranscriptResult


class DouyinAIService:
    """Facade combining parsing, 3-tier transcription, summarization, and Hybrid RAG."""

    def __init__(
        self,
        settings: Settings | None = None,
        store: HybridRAGStore | None = None,
        transcriber: FaultTolerantTranscriber | None = None,
        summarizer: NoteSummarizer | None = None,
        cloud_provider: CloudASRProvider | None = None,
        local_provider: LocalASRProvider | None = None,
    ) -> None:
        self.settings = settings or Settings.from_env()
        self.store = store or HybridRAGStore(self.settings.db_path, settings=self.settings)
        self.transcriber = transcriber or FaultTolerantTranscriber(
            self.settings,
            cloud_provider=cloud_provider,
            local_provider=local_provider,
        )
        self.summarizer = summarizer or NoteSummarizer(self.settings)

    def ingest_video(
        self,
        *,
        share_text: str = "",
        title: str | None = None,
        author: str | None = None,
        media_url: str | None = None,
        transcript: str | None = None,
        payload: dict[str, Any] | None = None,
        video_id: str | None = None,
    ) -> dict[str, Any]:
        if payload is not None:
            parsed = parse_douyin_payload(payload, source_url=share_text)
        else:
            parsed = parse_share_text(
                share_text or (title or ""),
                title_hint=title,
                author_hint=author,
                media_url_hint=media_url,
            )

        if video_id:
            parsed.video_id = video_id
        if title:
            parsed.title = title
        if author:
            parsed.author = author

        tr: TranscriptResult = self.transcriber.transcribe(parsed, transcript_override=transcript)
        note = self.summarizer.summarize(parsed.title, tr.text)
        saved = self.store.upsert_video(
            video_id=parsed.video_id,
            title=parsed.title,
            author=parsed.author,
            source_url=parsed.source_url,
            transcript=tr.text,
            tier=tr.tier,
            fallback_chain=tr.fallback_chain,
            note=note,
        )
        return {
            **saved,
            "url_format": parsed.url_format,
            "transcript": tr.text,
            "latency_ms": tr.latency_ms,
            "warnings": tr.warnings,
            "device_used": tr.device_used,
        }

    def transcribe_only(
        self,
        *,
        share_text: str = "",
        title: str | None = None,
        author: str | None = None,
        media_url: str | None = None,
        transcript: str | None = None,
    ) -> dict[str, Any]:
        parsed = parse_share_text(
            share_text or (title or ""),
            title_hint=title,
            author_hint=author,
            media_url_hint=media_url,
        )
        tr = self.transcriber.transcribe(parsed, transcript_override=transcript)
        return {
            "video_id": parsed.video_id,
            "title": parsed.title,
            "author": parsed.author,
            "url_format": parsed.url_format,
            "text": tr.text,
            "tier": tr.tier,
            "fallback_chain": tr.fallback_chain,
            "latency_ms": tr.latency_ms,
            "warnings": tr.warnings,
            "device_used": tr.device_used,
        }

    def seed_demo_data(self) -> dict[str, Any]:
        ingested: list[dict[str, Any]] = []
        for item in DEMO_VIDEOS:
            res = self.ingest_video(
                share_text=item["source_url"],
                video_id=item["video_id"],
                title=item["title"],
                author=item["author"],
                transcript=item["transcript"],
            )
            ingested.append(
                {
                    "video_id": res["video_id"],
                    "title": res["title"],
                    "chunk_count": res["chunk_count"],
                    "tags": res["note"]["tags"],
                }
            )
        return {
            "seeded_count": len(ingested),
            "videos": ingested,
            "stats": self.store.stats(),
        }

    def search_knowledge(
        self, query: str, top_k: int = 5, mode: str = "hybrid", video_id: str | None = None
    ) -> list[dict[str, Any]]:
        hits: list[SearchHit] = self.store.search(query, top_k=top_k, mode=mode, video_id=video_id)
        return [h.to_dict() for h in hits]

    def ask_knowledge(self, question: str, top_k: int = 4, video_id: str | None = None) -> dict[str, Any]:
        ans: AskResponse = self.store.ask(question, top_k=top_k, video_id=video_id)
        return ans.to_dict()

    def list_videos(self) -> list[dict[str, Any]]:
        return self.store.list_videos()
