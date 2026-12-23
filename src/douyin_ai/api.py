"""FastAPI Web Server for Douyin Video AI Assistant."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import __version__
from .config import Settings
from .service import DouyinAIService


class IngestRequest(BaseModel):
    share_text: str = Field(default="", description="抖音分享文案或视频 URL")
    title: str | None = Field(default=None, description="可选视频标题")
    author: str | None = Field(default=None, description="可选作者名")
    media_url: str | None = Field(default=None, description="可选直链媒体 URL")
    transcript: str | None = Field(default=None, description="可选已有文案（提供后直接入库提炼）")
    payload: dict[str, Any] | None = Field(default=None, description="可选原始抖音 JSON 载荷")


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, description="检索关键词或自然语言问题")
    top_k: int = Field(default=5, ge=1, le=20)
    mode: str = Field(default="hybrid", pattern="^(hybrid|bm25|tfidf)$")
    video_id: str | None = None


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, description="跨视频问答问题")
    top_k: int = Field(default=4, ge=1, le=10)
    video_id: str | None = None


def create_app(service: DouyinAIService | None = None) -> FastAPI:
    svc = service or DouyinAIService(Settings.from_env())
    app = FastAPI(
        title="抖音视频 AI 助手 (Douyin Video AI Assistant)",
        version=__version__,
        description="三级容错转写 + 结构化纪要 + Hybrid RAG (BM25 + TF-IDF + RRF) + MCP Server",
    )
    app.state.service = svc

    static_dir = Path(__file__).resolve().parents[2] / "static"
    if static_dir.exists():
        app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

    @app.get("/", include_in_schema=False)
    def index() -> Any:
        index_html = static_dir / "index.html"
        if index_html.exists():
            return FileResponse(str(index_html))
        return {"message": "Douyin Video AI Assistant API is running", "docs": "/docs"}

    @app.get("/health")
    def health() -> dict[str, Any]:
        stats = svc.store.stats()
        return {
            "status": "ok",
            "version": __version__,
            "llm_enabled": svc.settings.has_llm,
            "cloud_asr_enabled": svc.settings.has_cloud_asr,
            "ffmpeg_available": bool(svc.settings.ffmpeg_bin),
            "stats": stats,
        }

    @app.get("/api/videos")
    def list_videos() -> dict[str, Any]:
        videos = svc.list_videos()
        return {"count": len(videos), "videos": videos}

    @app.get("/api/videos/{video_id}")
    def get_video(video_id: str) -> dict[str, Any]:
        video = svc.store.get_video(video_id)
        if not video:
            raise HTTPException(status_code=404, detail="Video not found")
        return video

    @app.delete("/api/videos/{video_id}")
    def delete_video(video_id: str) -> dict[str, Any]:
        deleted = svc.store.delete_video(video_id)
        if not deleted:
            raise HTTPException(status_code=404, detail="Video not found")
        return {"deleted": True, "video_id": video_id}

    @app.post("/api/ingest")
    def ingest_video(req: IngestRequest) -> dict[str, Any]:
        if not (req.share_text or req.title or req.transcript or req.payload):
            raise HTTPException(status_code=400, detail="请至少提供 share_text、title、transcript 或 payload 之一")
        return svc.ingest_video(
            share_text=req.share_text,
            title=req.title,
            author=req.author,
            media_url=req.media_url,
            transcript=req.transcript,
            payload=req.payload,
        )

    @app.post("/api/demo/seed")
    def seed_demo() -> dict[str, Any]:
        return svc.seed_demo_data()

    @app.post("/api/search")
    def search(req: SearchRequest) -> dict[str, Any]:
        hits = svc.search_knowledge(
            query=req.query,
            top_k=req.top_k,
            mode=req.mode,
            video_id=req.video_id,
        )
        return {"query": req.query, "mode": req.mode, "count": len(hits), "hits": hits}

    @app.post("/api/ask")
    def ask(req: AskRequest) -> dict[str, Any]:
        return svc.ask_knowledge(question=req.question, top_k=req.top_k, video_id=req.video_id)

    return app


app = create_app()


def main() -> None:
    settings = Settings.from_env()
    uvicorn.run("douyin_ai.api:app", host=settings.host, port=settings.port, reload=False)


if __name__ == "__main__":
    main()
