"""Persistent SQLite + Hybrid RAG Engine (BM25 + TF-IDF Cosine + RRF).

Designed for zero-heavy-weight local execution with Chinese + English aware tokenization,
overlapping sentence-aware chunking, exact character spans, and citation-grounded Q&A.
"""

from __future__ import annotations

import json
import math
import re
import sqlite3
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

from .config import Settings
from .summarizer import StructuredNote


CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff]+")
ALNUM_RE = re.compile(r"[a-z0-9][a-z0-9_\-\.+#]{1,}", re.IGNORECASE)
SENT_BOUNDARY_RE = re.compile(r"[。！？!?\n]")

ZH_STOPWORDS = frozenset(
    "的 了 在 是 我 有 和 就 不 人 都 一 上 也 很 到 说 要 去 你 会 着 没 看 好 这 那 个 与 及 为 把 被 让 对 从 向 而 但 却 并 或 很 更 最 吗 呢 吧 啊 呀 哦 嗯".split()
)


def tokenize_zh_en(text: str) -> list[str]:
    """Chinese + English aware tokenizer (alnum tokens + CJK unigrams & bigrams)."""
    if not text:
        return []
    tokens: list[str] = []

    for m in ALNUM_RE.finditer(text.lower()):
        tok = m.group(0).strip(".-_")
        if len(tok) >= 2:
            tokens.append(tok)

    for m in CJK_RUN_RE.finditer(text):
        run = m.group(0)
        # Emit bigrams first (high precision for Chinese phrases)
        for i in range(len(run) - 1):
            bg = run[i : i + 2]
            if bg[0] not in ZH_STOPWORDS or bg[1] not in ZH_STOPWORDS:
                tokens.append(bg)
        # Emit filtered unigrams for single-character recall
        for ch in run:
            if ch not in ZH_STOPWORDS:
                tokens.append(ch)

    return tokens


@dataclass
class TextChunk:
    video_id: str
    title: str
    chunk_index: int
    char_start: int
    char_end: int
    text: str


def chunk_text(
    video_id: str,
    title: str,
    text: str,
    chunk_size: int = 240,
    overlap: int = 60,
) -> list[TextChunk]:
    """Split text into overlapping chunks preserving exact char spans."""
    cleaned = (text or "").strip()
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [
            TextChunk(
                video_id=video_id,
                title=title,
                chunk_index=0,
                char_start=0,
                char_end=len(cleaned),
                text=cleaned,
            )
        ]

    chunks: list[TextChunk] = []
    n = len(cleaned)
    start = 0
    idx = 0
    step_min = max(40, chunk_size - overlap)

    while start < n:
        hard_end = min(n, start + chunk_size)
        end = hard_end
        if hard_end < n:
            # Try to break cleanly at a sentence boundary in the second half of the window
            window = cleaned[start + step_min // 2 : hard_end]
            matches = list(SENT_BOUNDARY_RE.finditer(window))
            if matches:
                end = start + step_min // 2 + matches[-1].end()

        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(
                TextChunk(
                    video_id=video_id,
                    title=title,
                    chunk_index=idx,
                    char_start=start,
                    char_end=end,
                    text=piece,
                )
            )
            idx += 1

        if end >= n:
            break
        start = max(start + 1, end - overlap)

    return chunks


@dataclass
class SearchHit:
    video_id: str
    title: str
    chunk_index: int
    char_start: int
    char_end: int
    text: str
    score: float
    bm25_score: float = 0.0
    tfidf_score: float = 0.0
    bm25_rank: int | None = None
    tfidf_rank: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "video_id": self.video_id,
            "title": self.title,
            "chunk_index": self.chunk_index,
            "char_start": self.char_start,
            "char_end": self.char_end,
            "text": self.text,
            "score": round(self.score, 6),
            "bm25_score": round(self.bm25_score, 4),
            "tfidf_score": round(self.tfidf_score, 4),
            "bm25_rank": self.bm25_rank,
            "tfidf_rank": self.tfidf_rank,
        }


@dataclass
class AskResponse:
    question: str
    answer: str
    citations: list[dict[str, Any]] = field(default_factory=list)
    mode: str = "extractive"
    latency_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "question": self.question,
            "answer": self.answer,
            "citations": self.citations,
            "mode": self.mode,
            "latency_ms": round(self.latency_ms, 2),
        }


class HybridRAGStore:
    """SQLite-backed knowledge base with BM25 + TF-IDF Cosine + RRF Hybrid Search."""

    def __init__(self, db_path: Path | str, settings: Settings | None = None) -> None:
        self.db_path = Path(db_path)
        self.settings = settings or Settings.from_env()
        if str(self.db_path) != ":memory:":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        cur = self._conn.cursor()
        cur.execute("PRAGMA journal_mode=WAL;")
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS videos (
                video_id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                author TEXT NOT NULL,
                source_url TEXT NOT NULL,
                transcript TEXT NOT NULL,
                tier TEXT NOT NULL,
                fallback_chain TEXT NOT NULL,
                note_json TEXT NOT NULL,
                created_at REAL NOT NULL
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS chunks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                video_id TEXT NOT NULL,
                title TEXT NOT NULL,
                chunk_index INTEGER NOT NULL,
                char_start INTEGER NOT NULL,
                char_end INTEGER NOT NULL,
                text TEXT NOT NULL,
                FOREIGN KEY(video_id) REFERENCES videos(video_id) ON DELETE CASCADE
            )
            """
        )
        cur.execute("CREATE INDEX IF NOT EXISTS idx_chunks_video_id ON chunks(video_id)")
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    def upsert_video(
        self,
        *,
        video_id: str,
        title: str,
        author: str,
        source_url: str,
        transcript: str,
        tier: str,
        fallback_chain: list[str],
        note: StructuredNote,
        chunk_size: int = 240,
        overlap: int = 60,
    ) -> dict[str, Any]:
        now = time.time()
        cur = self._conn.cursor()
        cur.execute(
            """
            INSERT INTO videos (
                video_id, title, author, source_url, transcript, tier, fallback_chain, note_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(video_id) DO UPDATE SET
                title=excluded.title,
                author=excluded.author,
                source_url=excluded.source_url,
                transcript=excluded.transcript,
                tier=excluded.tier,
                fallback_chain=excluded.fallback_chain,
                note_json=excluded.note_json,
                created_at=excluded.created_at
            """,
            (
                video_id,
                title,
                author,
                source_url,
                transcript,
                tier,
                json.dumps(fallback_chain, ensure_ascii=False),
                json.dumps(note.to_dict(), ensure_ascii=False),
                now,
            ),
        )
        cur.execute("DELETE FROM chunks WHERE video_id = ?", (video_id,))
        chunks = chunk_text(video_id, title, transcript, chunk_size=chunk_size, overlap=overlap)
        cur.executemany(
            """
            INSERT INTO chunks (video_id, title, chunk_index, char_start, char_end, text)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            [
                (c.video_id, c.title, c.chunk_index, c.char_start, c.char_end, c.text)
                for c in chunks
            ],
        )
        self._conn.commit()
        return {
            "video_id": video_id,
            "title": title,
            "author": author,
            "source_url": source_url,
            "tier": tier,
            "fallback_chain": fallback_chain,
            "chunk_count": len(chunks),
            "note": note.to_dict(),
        }

    def list_videos(self) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            """
            SELECT v.*, (SELECT COUNT(*) FROM chunks c WHERE c.video_id = v.video_id) AS chunk_count
            FROM videos v
            ORDER BY v.created_at DESC
            """
        ).fetchall()
        results: list[dict[str, Any]] = []
        for r in rows:
            results.append(
                {
                    "video_id": r["video_id"],
                    "title": r["title"],
                    "author": r["author"],
                    "source_url": r["source_url"],
                    "transcript_chars": len(r["transcript"]),
                    "tier": r["tier"],
                    "fallback_chain": json.loads(r["fallback_chain"]),
                    "note": json.loads(r["note_json"]),
                    "chunk_count": r["chunk_count"],
                    "created_at": r["created_at"],
                }
            )
        return results

    def get_video(self, video_id: str) -> dict[str, Any] | None:
        r = self._conn.execute("SELECT * FROM videos WHERE video_id = ?", (video_id,)).fetchone()
        if not r:
            return None
        return {
            "video_id": r["video_id"],
            "title": r["title"],
            "author": r["author"],
            "source_url": r["source_url"],
            "transcript": r["transcript"],
            "tier": r["tier"],
            "fallback_chain": json.loads(r["fallback_chain"]),
            "note": json.loads(r["note_json"]),
            "created_at": r["created_at"],
        }

    def delete_video(self, video_id: str) -> bool:
        cur = self._conn.cursor()
        cur.execute("DELETE FROM chunks WHERE video_id = ?", (video_id,))
        cur.execute("DELETE FROM videos WHERE video_id = ?", (video_id,))
        self._conn.commit()
        return cur.rowcount > 0

    def stats(self) -> dict[str, int]:
        v_count = self._conn.execute("SELECT COUNT(*) FROM videos").fetchone()[0]
        c_count = self._conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        return {"videos": int(v_count), "chunks": int(c_count)}

    def _load_chunks(self, video_id: str | None = None) -> list[TextChunk]:
        if video_id:
            rows = self._conn.execute(
                "SELECT video_id, title, chunk_index, char_start, char_end, text FROM chunks WHERE video_id = ?",
                (video_id,),
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT video_id, title, chunk_index, char_start, char_end, text FROM chunks"
            ).fetchall()
        return [
            TextChunk(
                video_id=r["video_id"],
                title=r["title"],
                chunk_index=r["chunk_index"],
                char_start=r["char_start"],
                char_end=r["char_end"],
                text=r["text"],
            )
            for r in rows
        ]

    def search(
        self,
        query: str,
        top_k: int = 5,
        mode: str = "hybrid",
        video_id: str | None = None,
        rrf_k: int = 60,
    ) -> list[SearchHit]:
        """Search chunks using 'hybrid' (BM25 + TF-IDF via RRF), 'bm25', or 'tfidf'."""
        q_tokens = tokenize_zh_en(query)
        if not q_tokens:
            return []

        chunks = self._load_chunks(video_id=video_id)
        if not chunks:
            return []

        # Include title lightly in indexed representation so title keywords help retrieval
        doc_tokens = [tokenize_zh_en(f"{c.title} {c.text}") for c in chunks]
        n_docs = len(doc_tokens)
        avg_dl = sum(len(dt) for dt in doc_tokens) / max(1, n_docs)

        df: Counter[str] = Counter()
        doc_tfs: list[Counter[str]] = []
        for dt in doc_tokens:
            tf = Counter(dt)
            doc_tfs.append(tf)
            for term in tf:
                df[term] += 1

        q_tf = Counter(q_tokens)

        # 1) BM25 scores (Okapi BM25, k1=1.5, b=0.75)
        k1 = 1.5
        b = 0.75
        bm25_scores: list[float] = [0.0] * n_docs
        for idx, tf in enumerate(doc_tfs):
            dl = len(doc_tokens[idx])
            score = 0.0
            for term in q_tf:
                f = tf.get(term, 0)
                if f <= 0:
                    continue
                n_qi = df.get(term, 0)
                idf = math.log(1.0 + (n_docs - n_qi + 0.5) / (n_qi + 0.5))
                denom = f + k1 * (1.0 - b + b * dl / max(1.0, avg_dl))
                score += idf * (f * (k1 + 1.0)) / denom
            bm25_scores[idx] = score

        # 2) Sublinear TF-IDF cosine similarity
        idf_map = {
            term: math.log((n_docs + 1.0) / (count + 1.0)) + 1.0 for term, count in df.items()
        }
        q_vec = {
            term: (1.0 + math.log(cnt)) * idf_map.get(term, 1.0)
            for term, cnt in q_tf.items()
            if term in idf_map
        }
        q_norm = math.sqrt(sum(v * v for v in q_vec.values())) or 1.0

        tfidf_scores: list[float] = [0.0] * n_docs
        for idx, tf in enumerate(doc_tfs):
            dot = 0.0
            d_norm_sq = 0.0
            for term, cnt in tf.items():
                w = (1.0 + math.log(cnt)) * idf_map[term]
                d_norm_sq += w * w
                if term in q_vec:
                    dot += w * q_vec[term]
            if dot > 0.0 and d_norm_sq > 0.0:
                tfidf_scores[idx] = dot / (math.sqrt(d_norm_sq) * q_norm)

        # Build rank maps (only for documents with positive score)
        bm25_order = [i for i in sorted(range(n_docs), key=lambda i: bm25_scores[i], reverse=True) if bm25_scores[i] > 0]
        tfidf_order = [i for i in sorted(range(n_docs), key=lambda i: tfidf_scores[i], reverse=True) if tfidf_scores[i] > 0]

        bm25_rank = {doc_idx: r for r, doc_idx in enumerate(bm25_order, start=1)}
        tfidf_rank = {doc_idx: r for r, doc_idx in enumerate(tfidf_order, start=1)}

        candidates = set(bm25_order) | set(tfidf_order)
        hits: list[SearchHit] = []
        for idx in candidates:
            br = bm25_rank.get(idx)
            tr = tfidf_rank.get(idx)
            if mode == "bm25":
                if br is None:
                    continue
                final_score = bm25_scores[idx]
            elif mode == "tfidf":
                if tr is None:
                    continue
                final_score = tfidf_scores[idx]
            else:
                # Reciprocal Rank Fusion
                final_score = (1.0 / (rrf_k + br) if br is not None else 0.0) + (
                    1.0 / (rrf_k + tr) if tr is not None else 0.0
                )
            c = chunks[idx]
            hits.append(
                SearchHit(
                    video_id=c.video_id,
                    title=c.title,
                    chunk_index=c.chunk_index,
                    char_start=c.char_start,
                    char_end=c.char_end,
                    text=c.text,
                    score=final_score,
                    bm25_score=bm25_scores[idx],
                    tfidf_score=tfidf_scores[idx],
                    bm25_rank=br,
                    tfidf_rank=tr,
                )
            )

        hits.sort(key=lambda h: (-h.score, -h.bm25_score, -h.tfidf_score))
        return hits[:top_k]

    def ask(self, question: str, top_k: int = 4, video_id: str | None = None) -> AskResponse:
        t0 = time.perf_counter()
        hits = self.search(question, top_k=top_k, mode="hybrid", video_id=video_id)
        if not hits:
            return AskResponse(
                question=question,
                answer="知识库中暂未检索到与该问题直接相关的视频片段。请先入库视频或点击「一键加载示例知识库」。",
                citations=[],
                mode="extractive",
                latency_ms=(time.perf_counter() - t0) * 1000,
            )

        citations = [
            {
                "ref": i,
                "video_id": h.video_id,
                "title": h.title,
                "chunk_index": h.chunk_index,
                "char_span": [h.char_start, h.char_end],
                "snippet": h.text[:160] + ("..." if len(h.text) > 160 else ""),
                "score": round(h.score, 6),
            }
            for i, h in enumerate(hits, start=1)
        ]

        # Optional OpenAI-compatible grounded synthesis
        if self.settings.has_llm:
            context_block = "\n\n".join(
                f"[{i}] 《{h.title}》(chunk #{h.chunk_index}): {h.text}" for i, h in enumerate(hits, start=1)
            )
            try:
                payload = {
                    "model": self.settings.openai_model,
                    "temperature": 0.2,
                    "messages": [
                        {
                            "role": "system",
                            "content": "你是严谨的中文视频知识库问答助手。只能基于给定片段作答，每条结论必须标注来源编号如 [1]。如果片段不足，直接说明。",
                        },
                        {
                            "role": "user",
                            "content": f"问题：{question}\n\n检索片段：\n{context_block}",
                        },
                    ],
                }
                headers = {
                    "Authorization": f"Bearer {self.settings.openai_api_key}",
                    "Content-Type": "application/json",
                }
                with httpx.Client(timeout=self.settings.http_timeout_sec) as client:
                    resp = client.post(
                        f"{self.settings.openai_base_url}/chat/completions",
                        headers=headers,
                        json=payload,
                    )
                    resp.raise_for_status()
                    answer = resp.json()["choices"][0]["message"]["content"].strip()
                    return AskResponse(
                        question=question,
                        answer=answer,
                        citations=citations,
                        mode="llm",
                        latency_ms=(time.perf_counter() - t0) * 1000,
                    )
            except Exception:  # noqa: BLE001
                pass

        # Clean offline citation-grounded extractive synthesis
        q_tokens = set(tokenize_zh_en(question))
        lines = [f"基于知识库中检索到的 {len(hits)} 条高相关视频片段，整理核心结论如下："]
        for i, h in enumerate(hits, start=1):
            sents = [s.strip() for s in re.split(r"[。！？!?\n]+", h.text) if s.strip()]
            best_sent = max(
                sents,
                key=lambda s: len(set(tokenize_zh_en(s)) & q_tokens),
                default=h.text[:140],
            )
            lines.append(f"- {best_sent} [{i}]（来源：《{h.title}》片段 #{h.chunk_index}）")

        return AskResponse(
            question=question,
            answer="\n".join(lines),
            citations=citations,
            mode="extractive",
            latency_ms=(time.perf_counter() - t0) * 1000,
        )
