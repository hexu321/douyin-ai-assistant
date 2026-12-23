"""Structured Note & Key-Point Extractor.

Uses an OpenAI-compatible LLM when configured, with a deterministic offline extractive
fallback so the application works reliably with zero external API keys.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

import httpx

from .config import Settings


SENTENCE_SPLIT_RE = re.compile(r"[。！？!?;\n]+")
ACTION_CUE_RE = re.compile(
    r"(建议|步骤|首先|其次|最后|关键|实践|方法|注意|避免|推荐|核心|可以|需要|一定要|第一步|第二步|第三步|总结)"
)
TECH_TAG_PATTERNS = [
    ("RAG", re.compile(r"RAG|检索增强|召回|重排|切块|向量|BM25|RRF", re.IGNORECASE)),
    ("Agent", re.compile(r"Agent|智能体|Function Calling|工具调用|工作流|Workflow", re.IGNORECASE)),
    ("MCP", re.compile(r"\bMCP\b|Model Context Protocol|FastMCP|Skill", re.IGNORECASE)),
    ("FDE/落地", re.compile(r"FDE|前沿部署|落地|交付|客户|场景|业务闭环|POC", re.IGNORECASE)),
    ("语音转写", re.compile(r"转写|ASR|Whisper|字幕|ffmpeg|音频", re.IGNORECASE)),
    ("Prompt/评测", re.compile(r"Prompt|提示词|评测|Badcase|幻觉|Eval", re.IGNORECASE)),
    ("工程部署", re.compile(r"FastAPI|Docker|SQLite|API|部署|架构|容错|回退", re.IGNORECASE)),
    ("求职/面试", re.compile(r"面试|简历|初创|求职|作品集|STAR|项目", re.IGNORECASE)),
]


@dataclass
class StructuredNote:
    title: str
    one_line_summary: str
    key_points: list[str] = field(default_factory=list)
    action_items: list[str] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)
    mode: str = "extractive"  # "llm" | "extractive"

    def to_dict(self) -> dict[str, Any]:
        return {
            "title": self.title,
            "one_line_summary": self.one_line_summary,
            "key_points": self.key_points,
            "action_items": self.action_items,
            "tags": self.tags,
            "mode": self.mode,
        }


def _split_sentences(text: str) -> list[str]:
    parts = [p.strip() for p in SENTENCE_SPLIT_RE.split(text or "") if p.strip()]
    return [p for p in parts if len(p) >= 6]


def _extract_tags(title: str, text: str) -> list[str]:
    combined = f"{title} {text}"
    tags: list[str] = []
    for label, pat in TECH_TAG_PATTERNS:
        if pat.search(combined):
            tags.append(label)
    if not tags:
        # Fallback: extract frequent English terms or default tag
        en_words = re.findall(r"[A-Za-z][A-Za-z0-9_\-]{2,}", combined)
        for word, _ in Counter(en_words).most_common(3):
            tags.append(word)
    return tags[:5] or ["视频笔记"]


def extractive_summarize(title: str, transcript: str) -> StructuredNote:
    """Deterministic offline structured note extraction."""
    sentences = _split_sentences(transcript)
    tags = _extract_tags(title, transcript)

    if not sentences:
        one_line = (transcript or title).strip()[:120]
        return StructuredNote(
            title=title,
            one_line_summary=one_line,
            key_points=[one_line] if one_line else [],
            action_items=["补充完整语音转写后再提取可执行清单"],
            tags=tags,
            mode="extractive",
        )

    # Score sentences by position + action cues + reasonable length
    scored: list[tuple[float, int, str]] = []
    for idx, sent in enumerate(sentences):
        score = 0.0
        if idx == 0:
            score += 2.0
        elif idx < 3:
            score += 1.0
        if ACTION_CUE_RE.search(sent):
            score += 2.2
        if 16 <= len(sent) <= 95:
            score += 1.2
        if re.search(r"\d+%|\d+倍|\d+秒|\d+个", sent):
            score += 1.0
        scored.append((score, idx, sent))

    top_scored = sorted(scored, key=lambda x: (-x[0], x[1]))[:5]
    # Restore natural reading order
    key_points = [s for _, _, s in sorted(top_scored, key=lambda x: x[1])]

    action_items = [s for s in sentences if ACTION_CUE_RE.search(s)][:3]
    if not action_items:
        action_items = [f"围绕《{title}》的核心方法做一次最小可行闭环验证"]

    one_line = sentences[0]
    if len(one_line) > 100:
        one_line = one_line[:97] + "..."

    return StructuredNote(
        title=title,
        one_line_summary=one_line,
        key_points=key_points,
        action_items=action_items,
        tags=tags,
        mode="extractive",
    )


class NoteSummarizer:
    """Summarizes video transcripts into structured notes with LLM + offline fallback."""

    def __init__(self, settings: Settings, client: httpx.Client | None = None) -> None:
        self.settings = settings
        self._client = client

    def summarize(self, title: str, transcript: str) -> StructuredNote:
        if not self.settings.has_llm or not transcript.strip():
            return extractive_summarize(title, transcript)

        prompt = (
            "请把下面的中文视频文案提炼成严格 JSON，字段为："
            '{"one_line_summary": str, "key_points": [str], "action_items": [str], "tags": [str]}。'
            "要求：忠实原文，不编造数据，key_points 3-5 条，action_items 1-3 条，tags 2-5 个。\n\n"
            f"视频标题：{title}\n视频文案：{transcript[:4000]}"
        )
        try:
            payload = {
                "model": self.settings.openai_model,
                "temperature": 0.2,
                "messages": [
                    {"role": "system", "content": "你是严谨的中文知识提炼助手，只输出合法 JSON。"},
                    {"role": "user", "content": prompt},
                ],
            }
            headers = {
                "Authorization": f"Bearer {self.settings.openai_api_key}",
                "Content-Type": "application/json",
            }
            url = f"{self.settings.openai_base_url}/chat/completions"
            if self._client is not None:
                resp = self._client.post(url, headers=headers, json=payload, timeout=self.settings.http_timeout_sec)
            else:
                with httpx.Client(timeout=self.settings.http_timeout_sec) as client:
                    resp = client.post(url, headers=headers, json=payload)
            resp.raise_for_status()
            content = resp.json()["choices"][0]["message"]["content"]
            match = re.search(r"\{.*\}", content, re.DOTALL)
            data = json.loads(match.group(0) if match else content)
            return StructuredNote(
                title=title,
                one_line_summary=str(data.get("one_line_summary") or "").strip() or title,
                key_points=[str(x).strip() for x in (data.get("key_points") or []) if str(x).strip()][:5],
                action_items=[str(x).strip() for x in (data.get("action_items") or []) if str(x).strip()][:3],
                tags=[str(x).strip() for x in (data.get("tags") or []) if str(x).strip()][:5],
                mode="llm",
            )
        except Exception:  # noqa: BLE001
            return extractive_summarize(title, transcript)
