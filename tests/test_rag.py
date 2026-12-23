from douyin_ai.config import Settings
from douyin_ai.demo_data import DEMO_VIDEOS
from douyin_ai.rag import HybridRAGStore, chunk_text, tokenize_zh_en
from douyin_ai.summarizer import extractive_summarize


def test_tokenizer_handles_chinese_and_english():
    toks = tokenize_zh_en("使用 FastMCP 和 BM25+RRF 提升 RAG 召回率")
    assert "fastmcp" in toks
    assert "bm25+rrf" in toks or "bm25" in toks
    assert "rag" in toks
    assert "召回" in toks


def test_overlapping_chunker_preserves_spans():
    text = "第一句讲述切块原理。" * 35
    chunks = chunk_text("v1", "测试标题", text, chunk_size=120, overlap=30)
    assert len(chunks) >= 3
    for i, c in enumerate(chunks):
        assert c.chunk_index == i
        assert c.char_end > c.char_start
        assert c.text
    assert chunks[1].char_start < chunks[0].char_end


def test_hybrid_rag_search_and_cited_ask(tmp_path):
    store = HybridRAGStore(tmp_path / "test.db", settings=Settings.from_env())
    for item in DEMO_VIDEOS:
        note = extractive_summarize(item["title"], item["transcript"])
        store.upsert_video(
            video_id=item["video_id"],
            title=item["title"],
            author=item["author"],
            source_url=item["source_url"],
            transcript=item["transcript"],
            tier="provided",
            fallback_chain=["provided_transcript"],
            note=note,
        )

    hits = store.search("BM25 RRF 混合检索 切块 overlap", top_k=3, mode="hybrid")
    assert hits
    assert hits[0].video_id == "demo_rag_001"
    assert hits[0].bm25_rank is not None
    assert hits[0].tfidf_rank is not None

    ans = store.ask("抖音批量语音转写怎么设计三级容错？", top_k=3)
    assert ans.citations
    assert ans.citations[0]["video_id"] == "demo_asr_003"
    assert "[1]" in ans.answer
    store.close()
