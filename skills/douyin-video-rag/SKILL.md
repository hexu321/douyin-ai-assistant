---
name: douyin-video-rag
description: Orchestrates the Douyin Video AI Assistant MCP Server to ingest Douyin share links or transcripts with 3-tier fault-tolerant transcription, extract structured notes, and run citation-grounded cross-video Hybrid RAG Q&A.
---

# Douyin Video RAG Skill (MCP + Skill 组合编排规范)

本 Skill 与本项目自带的 `douyin-ai-assistant` MCP Server 配套使用：**MCP Server 负责底层工程能力（解析、三级容错转写、SQLite + Hybrid RAG 存储与检索）**，**本 Skill 负责上层业务 SOP 与交付质量门禁**，可直接接入 Claude Code、Cursor 或 Codex。

## 适用场景（何时触发）
- 用户发来一条或多条抖音分享文案/链接，要求提取文案、整理结构化笔记并入库；
- 用户要求对已收藏的抖音视频知识库做跨视频检索、专题总结或带溯源引用的问答；
- 批量处理短视频素材时出现云端 ASR 超时、限流或地址格式变更，需要透明记录降级链路而非中断任务。

## 标准工具链（由 `douyin-ai-assistant` MCP Server 提供）
1. `ingest_video(share_text, title?, author?, media_url?, transcript?)` — 解析 + 三级容错转写 + 结构化纪要 + 写入 Hybrid RAG
2. `transcribe_with_fallback(share_text, title?, author?, media_url?)` — 仅执行三级容错转写并输出降级链日志
3. `search_knowledge(query, top_k=5, mode="hybrid", video_id?)` — BM25 + TF-IDF + RRF 混合检索原始片段
4. `ask_knowledge(question, top_k=4, video_id?)` — 跨视频带 `[1]/[2]` 引用编号问答
5. `list_videos()` — 查看知识库总览、标签与转写容错级别

## 执行 SOP（必须遵守）

### 场景 A：单条/批量抖音视频入库与笔记沉淀
1. 调用 `ingest_video` 入库。
2. 检查返回结果中的 `tier` 与 `fallback_chain`：
   - 若 `tier` 为 `tier1_cloud` 或 `provided`：正常输出结构化纪要（一句话总结、3–5 条核心要点、可执行清单、标签）。
   - 若 `tier` 为 `tier2_local_cuda` 或 `tier2_local_cpu_int8`：向用户简短说明已自动触发本地回退转写，结果完整可用。
   - 若 `tier` 为 `tier3_title_fallback`：**严禁脑补视频正文**！明确告知用户云端与本地链路均失败（附上 `fallback_chain` 原因），当前仅保留标题元数据，并提示用户可补充直链或手动粘贴文案重跑。

### 场景 B：跨视频专题调研与引用问答
1. 先调用 `list_videos` 确认知识库非空；若为空，提示用户先入库或通过 Web UI 加载示例知识库。
2. 调用 `ask_knowledge(question, top_k=4)` 获取初步结论与引用片段；若问题涉及多个子维度（例如对比方案、拆解步骤），补充调用 `search_knowledge(query, mode="hybrid")` 校验召回片段。
3. 输出交付物时必须满足 **可溯源门禁**：
   - 每条核心结论必须带 `[1]`、`[2]` 引用编号，对应具体视频标题与 `chunk_index`；
   - 知识库未覆盖的事实直接说明“当前知识库未提及”，绝不编造数据或结论。

## 推荐交付模板（给业务方 / 创始人看）
- **核心结论（3 行内）**：直接给答案，不铺垫。
- **分点依据（带引用）**：每条结论后标 `[1] 《视频标题》片段 #n`。
- **下一步可执行动作**：1–3 条最小可验证动作。
