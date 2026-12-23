"""Realistic Chinese AI/tech/engineering demo video transcripts for instant 5-second onboarding."""

from __future__ import annotations

DEMO_VIDEOS: list[dict[str, str]] = [
    {
        "video_id": "demo_rag_001",
        "title": "RAG 系统线上召回率翻倍的 4 个工程实战技巧",
        "author": "AI工程实战派",
        "source_url": "https://www.douyin.com/video/7401000000000000001",
        "transcript": (
            "很多团队做 RAG 上线后发现回答经常答非所问，其实问题 80% 不在大模型，而在切块和召回阶段。"
            "第一，切块不要按固定字数硬切，建议按段落和句号边界做重叠切块，chunk_size 控制在 200 到 400 字，overlap 留 50 到 80 字，避免把因果句截断。"
            "第二，单一向量检索对专有名词、型号代码和短关键词非常容易漏召回，一定要上混合检索，把 BM25 词法召回和语义向量或 TF-IDF 结合起来，用 RRF 倒数排名融合做重排。"
            "第三，生成阶段必须强制引用编号，比如要求模型每条结论后面标明来源片段编号，并把无法从片段推导的问题直接拒答，这样能把幻觉率大幅压低。"
            "第四，建一个 15 到 50 条的黄金评测集，每次改切块或权重都跑一遍 Recall@3 和 MRR，靠数据决策而不是凭感觉调参。"
        ),
    },
    {
        "video_id": "demo_mcp_002",
        "title": "MCP Server + Agent Skill 组合拳：为什么这才是 AI 应用落地新范式",
        "author": "Agent架构观察",
        "source_url": "https://www.douyin.com/video/7401000000000000002",
        "transcript": (
            "过去大家写 AI 应用，总把工具调用和业务提示词揉在一个大脚本里，换个客户端就要重写一遍。"
            "现在最清晰的架构是把能力层和编排层解耦：底层用 MCP Server 把数据获取、音频转写、知识库检索封装成标准化的 Tool 接口，任何支持 MCP 的客户端比如 Claude Code、Cursor 或自研 Agent 都能直接复用。"
            "上层则用 Agent Skill 把领域 SOP 固化下来，告诉模型什么时候先做视频解析，遇到云端接口超时怎么记录降级原因，什么时候触发跨视频检索并输出带引用的决策简报。"
            "对 AI 初创公司来说，MCP 负责把工程能力做稳，Skill 负责把客户行业 Know-how 快速交付，两者组合能把新客户 POC 周期从两周压缩到两天。"
        ),
    },
    {
        "video_id": "demo_asr_003",
        "title": "批量处理几百个抖音视频文案，语音转写容错链路怎么设计",
        "author": "音视频后端老王",
        "source_url": "https://www.douyin.com/video/7401000000000000003",
        "transcript": (
            "做短视频批量文案提取时，最头疼的不是准确率，而是跑着跑着因为个别视频地址失效或云端 ASR 限流导致整个批处理中断。"
            "最稳妥的做法是设计三级容错链路。第一级走云端语音识别接口，比如阿里云百炼 Paraformer，速度快且不占本地显存，但要对返回 JSON 做防御性解析，兼容不同嵌套结构。"
            "第二级是本地回退：一旦云端超时、限流或者返回文案过短，立刻下载媒体并用 ffmpeg 转成 16kHz 单声道 WAV，再交给 faster-whisper 本地转写，优先用 CUDA float16 加速，显存不足或无 GPU 时自动降级到 CPU int8。"
            "第三级是元数据与标题兜底：如果连媒体流都拉不到，也不要抛异常炸掉整批任务，而是保留视频标题和作者并写入 fallback_chain 告警日志，方便后续精准补跑。"
        ),
    },
    {
        "video_id": "demo_fde_004",
        "title": "AI 时代最吃香的半技术半业务岗：FDE 前沿部署工程师到底做什么",
        "author": "硅谷FDE聊落地",
        "source_url": "https://www.douyin.com/video/7401000000000000004",
        "transcript": (
            "FDE 全称 Forward Deployed Engineer，前沿部署工程师，最早在 Palantir 火起来，现在国内很多 AI 初创都在高薪招这类人。"
            "FDE 的核心价值不是在实验室从零训练千亿参数大模型，而是直接走到客户业务现场，把客户模糊的一句话需求拆解成一周内能跑通的 AI 最小闭环。"
            "你需要同时具备三项能力：第一是快速工程落地能力，会用 Python、FastAPI、MCP 和 RAG 把原型搭出来并部署成可点开的 Demo；第二是强沟通与需求翻译能力，能用客户听得懂的语言讲清 ROI 和边界；第三是发现共性痛点并反哺产品团队。"
            "所以很多工科背景、懂工程又擅长表达和带队的应届生，其实在 FDE 和 AI 解决方案赛道上非常吃香。"
        ),
    },
    {
        "video_id": "demo_eval_005",
        "title": "大模型应用上线前必做：Prompt 评测与 Badcase 排查闭环",
        "author": "大模型质检笔记",
        "source_url": "https://www.douyin.com/video/7401000000000000005",
        "transcript": (
            "为什么你的 AI 助手在自己测试时很聪明，一给客户用就翻车？因为缺少系统性的 Badcase 归因机制。"
            "遇到一个糟糕回答，先别急着往 Prompt 里疯狂加规则，建议按四层排查：先看输入解析有没有脏数据或乱码，再看检索层有没有把正确答案召回进 Top-K，第三看上下文拼装是否超长导致关键信息被截断，最后才看模型生成指令是否含糊。"
            "每修完一类 Badcase，都要把原问题和预期输出沉淀进回归测试集，配合 pytest 自动化跑通，确保修好新问题不会把老场景改坏。"
        ),
    },
    {
        "video_id": "demo_deploy_006",
        "title": "AI 个人作品集怎么部署最加分：FastAPI + SQLite + Docker 极简方案",
        "author": "独立开发者指南",
        "source_url": "https://www.douyin.com/video/7401000000000000006",
        "transcript": (
            "面试官看你 GitHub 项目的时间平均只有 30 秒。如果你的项目需要装十几个重型依赖、手动配五个数据库才能跑起来，基本没人会真去运行。"
            "最推荐的 AI 应用作品集架构是 FastAPI 提供清晰 REST API 和单页 Web UI，SQLite 做零配置持久化存储，再配一个精简 Dockerfile 和一键加载示例数据按钮。"
            "在 README 顶部直接放上 Mermaid 架构图、真实跑出来的 pytest 通过数和离线基准测试表格，最好再提供一个无 API Key 也能体验的离线模式，这样创始人点开就能在 30 秒内验证你的工程品味和落地能力。"
        ),
    },
]
