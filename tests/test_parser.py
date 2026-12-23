from douyin_ai.parser import (
    extract_share_url,
    extract_video_id,
    normalize_play_url,
    parse_douyin_payload,
    parse_share_text,
)


def test_extract_share_url_and_id():
    text = "4.82 复制打开抖音，看看【AI工程】的作品 https://www.douyin.com/video/7401234567890123456 快来围观！"
    url = extract_share_url(text)
    assert url == "https://www.douyin.com/video/7401234567890123456"
    assert extract_video_id(url) == "7401234567890123456"


def test_normalize_legacy_uri_and_new_direct_cdn():
    legacy_url, legacy_fmt = normalize_play_url("v0200fg10000cabcdef123456")
    assert legacy_url is not None
    assert "video_id=v0200fg10000cabcdef123456" in legacy_url
    assert legacy_fmt == "legacy_uri_template"

    wm_url, wm_fmt = normalize_play_url("https://aweme.snssdk.com/aweme/v1/playwm/?video_id=abc123")
    assert wm_url == "https://aweme.snssdk.com/aweme/v1/play/?video_id=abc123"
    assert wm_fmt == "legacy_playwm_normalized"

    cdn_url, cdn_fmt = normalize_play_url("https://v26-web.douyinvod.com/abc/video.mp4")
    assert cdn_url == "https://v26-web.douyinvod.com/abc/video.mp4"
    assert cdn_fmt == "direct_cdn_url"


def test_parse_douyin_payload_defensive_legacy_and_new():
    new_payload = {
        "aweme_detail": {
            "aweme_id": "7411111111111111111",
            "desc": "RAG 混合检索实战",
            "author": {"nickname": "测试作者"},
            "duration": 65000,
            "video": {
                "play_addr": {
                    "url_list": ["https://v26-web.douyinvod.com/stream/demo.mp4"],
                    "uri": "v0200fg10000legacytoken",
                }
            },
        }
    }
    parsed = parse_douyin_payload(new_payload)
    assert parsed.video_id == "7411111111111111111"
    assert parsed.title == "RAG 混合检索实战"
    assert parsed.author == "测试作者"
    assert parsed.duration_sec == 65.0
    assert parsed.url_format == "direct_cdn_url"

    legacy_payload = {
        "item_list": [
            {
                "aweme_id": "7422222222222222222",
                "desc": "老版本 URI 格式兼容测试",
                "video": {"play_addr": {"uri": "v0300fg10000oldformat999"}},
            }
        ]
    }
    parsed_old = parse_douyin_payload(legacy_payload)
    assert parsed_old.url_format == "legacy_uri_template"
    assert parsed_old.media_url and "v0300fg10000oldformat999" in parsed_old.media_url


def test_parse_share_text_strips_boilerplate():
    parsed = parse_share_text("9.12 复制打开抖音，如何做好 FDE 客户需求拆解 https://v.douyin.com/iRNabcd/")
    assert "FDE" in parsed.title
    assert parsed.source_url == "https://v.douyin.com/iRNabcd/"
