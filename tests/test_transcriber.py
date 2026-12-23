from douyin_ai.config import Settings
from douyin_ai.parser import ParsedVideo
from douyin_ai.transcriber import (
    FaultTolerantTranscriber,
    TranscriptSegment,
    parse_bailian_asr_response,
)


class _OkCloud:
    def transcribe(self, media_url, video):
        return (
            "这是云端百炼接口正常返回的完整视频转写文本，包含 RAG 混合检索与容错说明。",
            [TranscriptSegment(0.0, 5.0, "这是云端百炼接口正常返回的完整视频转写文本")],
        )


class _FailCloud:
    def __init__(self, exc):
        self.exc = exc

    def transcribe(self, media_url, video):
        raise self.exc


class _OkLocal:
    def __init__(self, device="cuda"):
        self.device = device

    def transcribe(self, media_url, video):
        return (
            "本地 ffmpeg 转 16k 单声道 WAV 后由 faster-whisper 成功转写的完整文本。",
            [TranscriptSegment(0.0, 4.2, "本地转写成功")],
            self.device,
        )


class _FailLocal:
    def transcribe(self, media_url, video):
        raise RuntimeError("CUDA OOM and ffmpeg failed")


def _sample_video(with_media=True):
    return ParsedVideo(
        video_id="7400000000000000001",
        title="抖音容错转写测试视频",
        author="何旭",
        source_url="https://www.douyin.com/video/7400000000000000001",
        media_url="https://v26-web.douyinvod.com/test.mp4" if with_media else None,
        url_format="direct_cdn_url" if with_media else "missing",
    )


def test_parse_bailian_asr_defensive_shapes():
    text1, _ = parse_bailian_asr_response({"output": {"text": "直接输出文案内容测试"}})
    assert "直接输出文案内容测试" in text1

    text2, segs2 = parse_bailian_asr_response(
        {
            "output": {
                "sentences": [
                    {"begin_time": 0, "end_time": 2500, "text": "第一句。"},
                    {"begin_time": 2500, "end_time": 5000, "text": "第二句。"},
                ]
            }
        }
    )
    assert "第一句" in text2 and "第二句" in text2
    assert len(segs2) == 2 and segs2[0].end == 2.5


def test_tier1_cloud_success():
    tr = FaultTolerantTranscriber(Settings.from_env(), cloud_provider=_OkCloud(), local_provider=_FailLocal())
    res = tr.transcribe(_sample_video())
    assert res.tier == "tier1_cloud"
    assert res.fallback_chain == ["tier1_cloud_ok"]
    assert res.device_used == "cloud"


def test_tier1_fail_fallback_to_tier2_cuda():
    tr = FaultTolerantTranscriber(
        Settings.from_env(),
        cloud_provider=_FailCloud(TimeoutError("cloud timeout")),
        local_provider=_OkLocal(device="cuda"),
    )
    res = tr.transcribe(_sample_video())
    assert res.tier == "tier2_local_cuda"
    assert any("tier1_cloud_failed:TimeoutError" in s for s in res.fallback_chain)
    assert res.fallback_chain[-1] == "tier2_local_cuda_ok"


def test_tier1_fail_fallback_to_tier2_cpu_int8():
    tr = FaultTolerantTranscriber(
        Settings.from_env(),
        cloud_provider=_FailCloud(RuntimeError("HTTP 429 rate limited")),
        local_provider=_OkLocal(device="cpu_int8"),
    )
    res = tr.transcribe(_sample_video())
    assert res.tier == "tier2_local_cpu_int8"
    assert res.device_used == "cpu_int8"


def test_tier1_and_tier2_fail_graceful_tier3_title_fallback():
    tr = FaultTolerantTranscriber(
        Settings.from_env(),
        cloud_provider=_FailCloud(ValueError("malformed json")),
        local_provider=_FailLocal(),
    )
    res = tr.transcribe(_sample_video())
    assert res.tier == "tier3_title_fallback"
    assert "抖音容错转写测试视频" in res.text
    assert len(res.fallback_chain) == 3
    assert "degraded_to_title_fallback" in res.warnings


def test_missing_media_url_skips_to_tier3():
    tr = FaultTolerantTranscriber(Settings.from_env(), cloud_provider=_OkCloud(), local_provider=_OkLocal())
    res = tr.transcribe(_sample_video(with_media=False))
    assert res.tier == "tier3_title_fallback"
    assert "tier1_cloud_skipped:no_media_url" in res.fallback_chain
