from fastapi.testclient import TestClient

from douyin_ai.api import create_app
from douyin_ai.config import Settings
from douyin_ai.mcp_server import DouyinMCPTools
from douyin_ai.rag import HybridRAGStore
from douyin_ai.service import DouyinAIService


def _make_service(tmp_path):
    settings = Settings.from_env()
    store = HybridRAGStore(tmp_path / "api_test.db", settings=settings)
    return DouyinAIService(settings=settings, store=store)


def test_fastapi_endpoints_end_to_end(tmp_path):
    svc = _make_service(tmp_path)
    app = create_app(service=svc)
    client = TestClient(app)

    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"

    r_seed = client.post("/api/demo/seed")
    assert r_seed.status_code == 200
    assert r_seed.json()["seeded_count"] == 6

    r_list = client.get("/api/videos")
    assert r_list.status_code == 200
    assert r_list.json()["count"] == 6

    r_search = client.post("/api/search", json={"query": "MCP Server Agent Skill 组合", "top_k": 3, "mode": "hybrid"})
    assert r_search.status_code == 200
    assert r_search.json()["hits"][0]["video_id"] == "demo_mcp_002"

    r_ask = client.post("/api/ask", json={"question": "FDE 前沿部署工程师需要哪些能力？", "top_k": 3})
    assert r_ask.status_code == 200
    body = r_ask.json()
    assert "[1]" in body["answer"]
    assert body["citations"][0]["video_id"] == "demo_fde_004"

    r_ingest = client.post(
        "/api/ingest",
        json={"share_text": "https://v.douyin.com/fallbackTest/", "title": "离线容错测试视频", "author": "测试"},
    )
    assert r_ingest.status_code == 200
    ing = r_ingest.json()
    assert ing["tier"] == "tier3_title_fallback"

    vid = ing["video_id"]
    assert client.get(f"/api/videos/{vid}").status_code == 200
    assert client.delete(f"/api/videos/{vid}").status_code == 200
    assert client.get(f"/api/videos/{vid}").status_code == 404
    svc.store.close()


def test_mcp_tool_handlers(tmp_path):
    svc = _make_service(tmp_path)
    tools = DouyinMCPTools(service=svc)

    ing = tools.ingest_video(
        share_text="https://www.douyin.com/video/7499999999999999999",
        title="BatteryHub 开源 PR 与 HID 驱动实践",
        author="hexu321",
        transcript="针对 WAIZOWL OGM 接收器 1915:0727 接口 3 编写只读 HID 电量查询与模拟回归测试，避免写入设备配置。",
    )
    assert ing["video_id"] == "7499999999999999999"
    assert ing["chunk_count"] >= 1

    listed = tools.list_videos()
    assert listed["count"] == 1

    searched = tools.search_knowledge("WAIZOWL HID 回归测试", top_k=3)
    assert searched["count"] >= 1
    assert searched["hits"][0]["video_id"] == "7499999999999999999"

    asked = tools.ask_knowledge("WAIZOWL 接收器做了什么测试？", top_k=2)
    assert "[1]" in asked["answer"]

    fb = tools.transcribe_with_fallback(share_text="https://v.douyin.com/noMedia/", title="无媒体链接测试")
    assert fb["tier"] == "tier3_title_fallback"
    svc.store.close()
