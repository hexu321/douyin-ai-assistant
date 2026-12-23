"""MCP Server for Douyin Video AI Assistant.

Exposes 5 standardized tools:
- ingest_video
- transcribe_with_fallback
- search_knowledge
- ask_knowledge
- list_videos

Works both via direct callable handlers (easy unit testing & Python embedding)
and as a stdio MCP Server when the optional mcp package is installed.
"""

from __future__ import annotations

import json
from typing import Any

from .config import Settings
from .service import DouyinAIService


class DouyinMCPTools:
    """Testable tool handler registry backing the MCP Server."""

    def __init__(self, service: DouyinAIService | None = None) -> None:
        self.service = service or DouyinAIService(Settings.from_env())

    def ingest_video(
        self,
        share_text: str = "",
        title: str | None = None,
        author: str | None = None,
        media_url: str | None = None,
        transcript: str | None = None,
    ) -> dict[str, Any]:
        """Parse a Douyin share link/text, run 3-tier transcription, extract structured notes, and index into Hybrid RAG."""
        return self.service.ingest_video(
            share_text=share_text,
            title=title,
            author=author,
            media_url=media_url,
            transcript=transcript,
        )

    def transcribe_with_fallback(
        self,
        share_text: str = "",
        title: str | None = None,
        author: str | None = None,
        media_url: str | None = None,
    ) -> dict[str, Any]:
        """Run the 3-tier fault-tolerant transcription pipeline (Cloud ASR -> Local Whisper -> Title fallback) without indexing."""
        return self.service.transcribe_only(
            share_text=share_text,
            title=title,
            author=author,
            media_url=media_url,
        )

    def search_knowledge(
        self,
        query: str,
        top_k: int = 5,
        mode: str = "hybrid",
        video_id: str | None = None,
    ) -> dict[str, Any]:
        """Search indexed Douyin video chunks using Hybrid RAG (BM25 + TF-IDF cosine fused with RRF)."""
        hits = self.service.search_knowledge(query=query, top_k=top_k, mode=mode, video_id=video_id)
        return {"query": query, "mode": mode, "count": len(hits), "hits": hits}

    def ask_knowledge(
        self,
        question: str,
        top_k: int = 4,
        video_id: str | None = None,
    ) -> dict[str, Any]:
        """Answer a question across indexed Douyin videos with traceable [1]/[2] chunk citations."""
        return self.service.ask_knowledge(question=question, top_k=top_k, video_id=video_id)

    def list_videos(self) -> dict[str, Any]:
        """List all indexed videos with structured note metadata, transcription tier, and chunk counts."""
        videos = self.service.list_videos()
        return {"count": len(videos), "videos": videos}


def create_fastmcp_server(service: DouyinAIService | None = None) -> Any:
    """Create a FastMCP stdio server instance when the mcp package is installed."""
    try:
        from mcp.server.fastmcp import FastMCP  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "The 'mcp' package is required to run the stdio MCP server. Install with: pip install '.[mcp]'"
        ) from exc

    tools = DouyinMCPTools(service=service)
    mcp = FastMCP("douyin-ai-assistant")

    @mcp.tool()
    def ingest_video(
        share_text: str = "",
        title: str | None = None,
        author: str | None = None,
        media_url: str | None = None,
        transcript: str | None = None,
    ) -> str:
        """解析抖音分享文本/链接，执行三级容错转写与结构化纪要提炼，并写入 Hybrid RAG 知识库。"""
        return json.dumps(
            tools.ingest_video(
                share_text=share_text,
                title=title,
                author=author,
                media_url=media_url,
                transcript=transcript,
            ),
            ensure_ascii=False,
        )

    @mcp.tool()
    def transcribe_with_fallback(
        share_text: str = "",
        title: str | None = None,
        author: str | None = None,
        media_url: str | None = None,
    ) -> str:
        """执行三级容错语音转写（云端 ASR -> 本地 ffmpeg+Whisper -> 标题兜底）并返回降级链日志。"""
        return json.dumps(
            tools.transcribe_with_fallback(
                share_text=share_text,
                title=title,
                author=author,
                media_url=media_url,
            ),
            ensure_ascii=False,
        )

    @mcp.tool()
    def search_knowledge(query: str, top_k: int = 5, mode: str = "hybrid", video_id: str | None = None) -> str:
        """使用 BM25 + TF-IDF + RRF 混合检索视频知识库片段。"""
        return json.dumps(
            tools.search_knowledge(query=query, top_k=top_k, mode=mode, video_id=video_id),
            ensure_ascii=False,
        )

    @mcp.tool()
    def ask_knowledge(question: str, top_k: int = 4, video_id: str | None = None) -> str:
        """基于已入库抖音视频知识库进行带引用编号 [1]/[2] 的跨视频问答。"""
        return json.dumps(
            tools.ask_knowledge(question=question, top_k=top_k, video_id=video_id),
            ensure_ascii=False,
        )

    @mcp.tool()
    def list_videos() -> str:
        """列出知识库中所有已入库视频、结构化纪要标签与转写容错级别。"""
        return json.dumps(tools.list_videos(), ensure_ascii=False)

    return mcp


def main() -> None:
    server = create_fastmcp_server()
    server.run(transport="stdio")


if __name__ == "__main__":
    main()
