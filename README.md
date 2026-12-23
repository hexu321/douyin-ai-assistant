# 抖音视频 AI 助手（Douyin Video AI Assistant）

> **三级容错语音转写 + 结构化纪要提炼 + Hybrid RAG（BM25 + TF-IDF + RRF）+ FastAPI Web UI + MCP Server & Agent Skill 组合架构**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](#快速开始)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688?logo=fastapi&logoColor=white)](#rest-api-一览)
[![Tests](https://img.shields.io/badge/pytest-15%2F15%20passed-22c55e)](#测试与离线基准结果)
[![Offline Ready](https://img.shields.io/badge/Offline%20Demo-Zero%20API%20Key-6366f1)](#快速开始)

## 项目背景与演进

本项目源于真实批量处理 **257 条抖音视频文案**时的工程痛点：
1. 抖音播放地址存在新旧 CDN / URI 多种格式，原解析链路容易失效；
2. 强依赖单一云端语音识别 API（如阿里云百炼）时，遇到网络超时、429 限流或异常 JSON 结构会导致整批任务中断；
3. 提取完的散落文案难以沉淀复用，无法按主题跨视频检索或溯源问答。

在原有 `douyin-mcp-server`（三级容错转写与本地回退改造）的基础上，本项目完成了完整的工程化升级，形成一套**既能通过 Web UI 30 秒体验、又能通过 MCP Server + Agent Skill 无缝接入 Claude Code / Cursor / Codex** 的端到端 AI 应用方案。

---

## 系统架构（含 MCP Server + Agent Skill 组合范式）

```mermaid
flowchart LR
    User[用户 / 业务方] --> UI[FastAPI 单页 Web UI]
    User --> IDE[Claude Code / Cursor / Codex]
    IDE --> Skill[Agent Skill 编排层<br/>skills/douyin-video-rag/SKILL.md]
    Skill --> MCP[MCP Server 能力层<br/>5 个标准化 Tool]
    UI --> SVC[DouyinAIService 核心服务]
    MCP --> SVC

    SVC --> Parser[1. 防御性解析器<br/>兼容新旧 CDN / URI]
    Parser --> T1[2. Tier 1: 云端 ASR<br/>百炼防御性解析]
    T1 -- 失败/超时/过短 --> T2[Tier 2: 本地回退<br/>ffmpeg 16k WAV + faster-whisper<br/>CUDA 优先 / CPU int8 兜底]
    T2 -- 失败/无直链 --> T3[Tier 3: 标题元数据兜底<br/>写入 fallback_chain 告警]

    T1 --> Note[3. 结构化纪要提炼<br/>LLM / 离线抽取双模式]
    T2 --> Note
    T3 --> Note

    Note --> DB[(4. SQLite 持久化<br/>videos + 重叠切块 chunks)]
    DB --> RAG[5. Hybrid RAG 检索引擎<br/>BM25 + TF-IDF Cosine -> RRF 融合]
    RAG --> QA[带引用编号 1/2 跨视频问答]
```

### 为什么采用「MCP Server + Agent Skill」组合架构？
- **MCP Server（能力层）**：将视频解析、三级容错转写、SQLite 持久化与 Hybrid RAG 封装成 5 个标准工具（`src/douyin_ai/mcp_server.py`），实现跨客户端复用与工程解耦。
- **Agent Skill（编排与交付层）**：通过 `skills/douyin-video-rag/SKILL.md` 固化领域 SOP 与质量门禁（例如：命中 `tier3_title_fallback` 时严禁脑补正文、跨视频问答必须附带 `[1]/[2]` 片段溯源编号），让 Agent 在交付给客户/创始人时结果稳定可控。

---

## 核心特性

1. **防御性抖音载荷与分享文本解析（`parser.py`）**
   - 自动清洗抖音分享文案噪声、提取 `aweme_id`；
   - 同时兼容老版 `play_addr.uri`、无水印 `/playwm/ -> /play/` 归一化以及新版 `douyinvod.com` 直链 CDN 格式。
2. **三级容错语音转写链路（`transcriber.py`）**
   - **Tier 1（云端 ASR）**：阿里云百炼 / DashScope 兼容适配器，防御性解析多种 JSON 嵌套结构；
   - **Tier 2（本地回退）**：自动调用 `ffmpeg` 转 16kHz 单声道 PCM WAV，再交由 `faster-whisper` 本地转写（优先 CUDA float16，异常自动降级 CPU int8）；
   - **Tier 3（标题兜底）**：全链路不可用时保留视频标题与作者并记录完整 `fallback_chain` 与 `warnings`，保证批处理零中断。
3. **结构化纪要提炼（`summarizer.py`）**
   - 自动输出 `one_line_summary`、`key_points`、`action_items`、`tags`；
   - 配置 `OPENAI_API_KEY` 时走 LLM 增强，未配置时自动切换确定性离线抽取器，**零 API Key 即可完整运行**。
4. **SQLite + Hybrid RAG 引擎（`rag.py`）**
   - 中英文混合分词（英文词元 + 中文去停用词 Unigram/Bigram）；
   - 句边界感知的重叠切块（保留 `video_id`、`chunk_index`、精确 `char_start/char_end`）；
   - **BM25 + Sublinear TF-IDF Cosine → RRF（Reciprocal Rank Fusion）** 混合重排，输出带 `[1]/[2]` 溯源编号的问答结果。
5. **30 秒可验 Web UI（`static/index.html`）**
   - 内置「一键加载示例知识库（6 条真实 AI/工程/FDE 视频文案）」，面试官或创始人无需配 Key 即可直接测试 Hybrid RAG 问答与三级容错降级演示。

---

## 快速开始

### 1. 本地运行（零 API Key 离线体验）

```bash
# 1) 创建虚拟环境并安装核心依赖
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"

# 2) 启动 FastAPI 服务（默认 http://127.0.0.1:8000）
uvicorn douyin_ai.api:app --host 127.0.0.1 --port 8000
```

打开浏览器访问 `http://127.0.0.1:8000`，点击右上角 **「一键加载示例知识库（6 条）」** 即可立刻体验跨视频 Hybrid RAG 问答与引用溯源。

> 可选扩展：
> - 启用本地 Whisper 回退：`pip install -e ".[local-asr]"`（需本机安装 `ffmpeg`）
> - 启用 stdio MCP Server：`pip install -e ".[mcp]"`
> - 启用云端 LLM / 百炼 ASR：复制 `.env.example` 为 `.env` 并填写对应 Key

### 2. Docker 一键运行

```bash
docker build -t douyin-ai-assistant .
docker run -p 8000:8000 -v $(pwd)/data:/app/data douyin-ai-assistant
```

### 3. 接入 Claude Code / Cursor / Codex（MCP + Skill 组合）

1. 将 `skills/douyin-video-rag/mcp-config.example.json` 中的配置添加到客户端的 MCP 配置文件：
```json
{
  "mcpServers": {
    "douyin-ai-assistant": {
      "command": "python3",
      "args": ["-m", "douyin_ai.mcp_server"],
      "env": {
        "DOUYIN_AI_DB_PATH": "./data/knowledge.db",
        "WHISPER_MODEL_SIZE": "small",
        "WHISPER_PREFER_CUDA": "true"
      }
    }
  }
}
```
2. 将 `skills/douyin-video-rag/` 目录放入客户端的 Skills 目录，即可按标准化 SOP 自动编排视频入库、容错告警与带引用跨视频问答。

---

## REST API 与 MCP 工具一览

| REST 端点 | 方法 | 说明 | 对应 MCP Tool |
|---|---|---|---|
| `/health` | GET | 健康检查、环境能力与知识库统计 | — |
| `/api/demo/seed` | POST | 一键加载 6 条内置示例视频知识库 | — |
| `/api/ingest` | POST | 解析 + 三级容错转写 + 结构化纪要 + 入库 | `ingest_video` |
| — | — | 仅执行三级容错转写并返回降级链 | `transcribe_with_fallback` |
| `/api/videos` | GET | 列出所有已入库视频与结构化纪要 | `list_videos` |
| `/api/search` | POST | 混合检索（支持 `hybrid/bm25/tfidf`） | `search_knowledge` |
| `/api/ask` | POST | 跨视频带 `[1]/[2]` 溯源引用问答 | `ask_knowledge` |

---

## 测试与离线基准结果

> 以下数据均在本地离线环境下实测生成，可随时复现（详见 `BENCHMARK_RESULTS.md`）：

```bash
pytest                          # 单元测试（15 项）
python scripts/benchmark.py     # 离线故障注入 + Hybrid RAG 基准测试
```

- **自动化单元测试（`pytest`）**：**15 / 15 全部通过**（耗时 **0.37 s**），覆盖新旧 URL 解析、百炼防御性解析、三级故障注入降级、中文+英文分词与重叠切块、Hybrid RRF 检索、FastAPI 全端点及 MCP 5 个工具处理器。
- **三级容错故障注入测试（Local Offline Benchmark）**：10 个异常场景（云端超时、429 限流、畸形 JSON、返回过短、CUDA/ffmpeg 故障、无媒体直链等）**非中断恢复率 10 / 10（100.0%）**，每条均准确记录 `fallback_chain`。
- **Hybrid RAG 离线检索基准（12 条中文视频 / 18 个切块 / 15 条标准问答）**：

| 检索模式 | Recall@1 | Recall@3 | MRR | P50 延迟 (ms) | P95 延迟 (ms) |
|---|---:|---:|---:|---:|---:|
| BM25（词法） | 93.3% | 100.0% | 0.9667 | 2.54 | 3.01 |
| TF-IDF Cosine | 100.0% | 100.0% | 1.0000 | 2.28 | 2.77 |
| **Hybrid RRF (BM25 + TF-IDF)** | **93.3%** | **100.0%** | **0.9667** | **2.26** | **2.29** |

> 工程说明：在小规模离线基准集（12 条视频）上，TF-IDF 与 BM25/RRF 的 Recall@3 均达到 100%，P50 检索耗时在 2.3 ms 级别；当知识库扩展至数千条视频并接入稠密向量召回时，RRF 融合框架无需改接口即可直接接入第三路向量检索。

---

## 目录结构

```text
douyin-ai-assistant/
├── src/douyin_ai/
│   ├── config.py          # 环境变量配置与工具自动探测
│   ├── parser.py          # 抖音分享文本/新旧 CDN 地址防御性解析
│   ├── transcriber.py     # 三级容错转写链路（Cloud -> Local Whisper -> Title）
│   ├── summarizer.py      # 结构化纪要提炼（LLM + 离线抽取双模式）
│   ├── rag.py             # SQLite + 中英文分词 + BM25/TF-IDF/RRF 混合检索与引用问答
│   ├── service.py         # Web 与 MCP 共享的核心编排层
│   ├── mcp_server.py      # 标准化 MCP Server（5 个 Tool + 可测处理器）
│   ├── demo_data.py       # 6 条内置示例视频文案
│   └── api.py             # FastAPI 服务与静态前端托管
├── static/index.html      # 单页中文 Web UI（支持一键加载示例库）
├── skills/douyin-video-rag/
│   ├── SKILL.md           # Agent Skill 编排规范（SOP + 幻觉/溯源门禁）
│   └── mcp-config.example.json
├── tests/                 # 15 项 pytest 单元测试
├── scripts/benchmark.py   # 离线故障注入 + Hybrid RAG 基准脚本
├── BENCHMARK_RESULTS.md   # 真实运行的离线基准报告
├── Dockerfile
├── pyproject.toml
└── .env.example
```
