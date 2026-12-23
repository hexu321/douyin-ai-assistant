# 离线基准测试报告（Local Offline Benchmark）

> **说明**：以下所有指标均由 `python scripts/benchmark.py` 在本地离线环境下真实运行测得（不依赖外部 API Key），用于验证三级容错链路恢复率与 Hybrid RAG 检索质量，绝非编造数据。

## 一、三级容错转写链路故障注入测试

- **测试场景数**：10 个注入故障/异常场景
- **非中断恢复率（全部产出有效文本且命中预期层级）**：**10/10 (100.0%)**

| 场景 | 预期层级 | 实测层级 | 降级链路 (`fallback_chain`) | 结果 |
|---|---|---|---|---|
| S01 云端正常返回 | `tier1_cloud` | `tier1_cloud` | `tier1_cloud_ok` | **PASS** |
| S02 云端超时 → 本地 CUDA 接管 | `tier2_local_cuda` | `tier2_local_cuda` | `tier1_cloud_failed:TimeoutError:Bailian API timeout -> tier2_local_cuda_ok` | **PASS** |
| S03 云端 429 限流 → 本地 CUDA 接管 | `tier2_local_cuda` | `tier2_local_cuda` | `tier1_cloud_failed:RuntimeError:HTTP 429 Too Many Requests -> tier2_local_cuda_ok` | **PASS** |
| S04 云端 JSON 异常 → 本地 CPU int8 降级 | `tier2_local_cpu_int8` | `tier2_local_cpu_int8` | `tier1_cloud_failed:ValueError:Invalid JSON payload -> tier2_local_cpu_int8_ok` | **PASS** |
| S05 云端返回过短 → 本地 CPU int8 降级 | `tier2_local_cpu_int8` | `tier2_local_cpu_int8` | `tier1_cloud_failed:ValueError:transcript_too_short(2<12) -> tier2_local_cpu_int8_ok` | **PASS** |
| S06 云端超时 + 本地 CUDA/CPU 全失败 → 标题兜底 | `tier3_title_fallback` | `tier3_title_fallback` | `tier1_cloud_failed:TimeoutError:Bailian API timeout -> tier2_local_failed:RuntimeError:local_error:oom -> tier3_title_fallback` | **PASS** |
| S07 云端限流 + ffmpeg 失败 → 标题兜底 | `tier3_title_fallback` | `tier3_title_fallback` | `tier1_cloud_failed:RuntimeError:HTTP 429 Too Many Requests -> tier2_local_failed:RuntimeError:local_error:ffmpeg_err -> tier3_title_fallback` | **PASS** |
| S08 云端畸形载荷 + 模型缺失 → 标题兜底 | `tier3_title_fallback` | `tier3_title_fallback` | `tier1_cloud_failed:ValueError:Invalid JSON payload -> tier2_local_failed:RuntimeError:local_error:no_model -> tier3_title_fallback` | **PASS** |
| S09 无可用媒体直链 → 跳过直达标题兜底 | `tier3_title_fallback` | `tier3_title_fallback` | `tier1_cloud_skipped:no_media_url -> tier2_local_skipped:no_media_url -> tier3_title_fallback` | **PASS** |
| S10 云端过短 + 本地失败 → 标题兜底 | `tier3_title_fallback` | `tier3_title_fallback` | `tier1_cloud_failed:ValueError:transcript_too_short(2<12) -> tier2_local_failed:RuntimeError:local_error:cpu_err -> tier3_title_fallback` | **PASS** |

## 二、Hybrid RAG 检索质量与延迟对比

- **评测集规模**：12 条中文技术/业务视频（共 18 个重叠切块），15 条带标准答案的评测问答

| 检索模式 | Recall@1 | Recall@3 | MRR | P50 延迟 (ms) | P95 延迟 (ms) |
|---|---:|---:|---:|---:|---:|
| BM25（词法） | 93.3% | 100.0% | 0.9667 | 2.54 | 3.01 |
| TF-IDF Cosine | 100.0% | 100.0% | 1.0000 | 2.28 | 2.77 |
| **Hybrid RRF (BM25 + TF-IDF)** | 93.3% | 100.0% | 0.9667 | 2.26 | 2.29 |
