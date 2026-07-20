"""Verify latency timing appears in bridge logs.

TAY-13 acceptance criteria:
- STT, gateway, TTS, and end-to-end latency values appear in bridge logs
- Log format matches the agreed specification (HARDWARE.md)
- Timing values are reasonable (not zero, not negative)
- No regressions in existing log output
"""
import json
import logging
import re

import pytest

from hermes_bridge.pipeline import Pipeline
from hermes_bridge.stt import STTClient
from hermes_bridge.tts import TTSClient
from hermes_bridge.gateway import GatewayClient
from hermes_bridge.config import AudioConfig
from hermes_bridge.audio import pcm_to_wav

from tests.test_pipeline import MockTransport, FakeWriter, _mock_client


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

LATENCY_RE = re.compile(
    r"LATENCY stage=(?P<stage>\w+) elapsed_ms=(?P<elapsed>[\d.]+)"
    r"(?: stt_ms=(?P<stt>[\d.]+) gateway_ms=(?P<gw>[\d.]+) tts_ms=(?P<tts>[\d.]+))?"
)


def _make_pipeline_with_logging(stt_text="hello", gateway_reply="I can help"):
    """Create a pipeline with mocked clients, same as test_pipeline."""
    pcm_response = pcm_to_wav(b"\x00" * 640, sample_rate=16000)

    async def stt_handler(request):
        return __import__("httpx").Response(200, json={"text": stt_text})

    async def tts_handler(request):
        return __import__("httpx").Response(200, content=pcm_response)

    async def gw_handler(request):
        return __import__("httpx").Response(200, json={
            "model": "hermes",
            "choices": [{"message": {"content": gateway_reply}, "finish_reason": "stop"}],
        })

    import httpx

    stt = STTClient("http://test-stt/v1", api_key="test")
    stt._client = _mock_client("http://test-stt/v1", stt_handler)

    tts = TTSClient("http://test-tts/v1", api_key="test")
    tts._client = _mock_client("http://test-tts/v1", tts_handler)

    gw = GatewayClient("http://test-gw", api_key="test")
    gw._client = _mock_client("http://test-gw", gw_handler)

    audio_cfg = AudioConfig()
    return Pipeline(stt, tts, gw, audio_cfg), stt, tts, gw


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_latency_lines_present(caplog):
    """All four LATENCY lines (stt, gateway, tts, e2e) appear in logs."""
    pipeline, stt, tts, gw = _make_pipeline_with_logging()
    writer = FakeWriter()

    with caplog.at_level(logging.INFO, logger="hermes_bridge.pipeline"):
        await pipeline.run_turn(b"\x00" * 3200, "test-session", writer)

    latency_messages = [r.message for r in caplog.records if "LATENCY" in r.message]
    stages_found = set()
    for msg in latency_messages:
        m = LATENCY_RE.search(msg)
        if m:
            stages_found.add(m.group("stage"))

    assert stages_found == {"stt", "gateway", "tts", "e2e"}, (
        f"Expected all 4 LATENCY stages, got: {stages_found}. "
        f"Raw LATENCY lines: {latency_messages}"
    )

    await stt.aclose()
    await tts.aclose()
    await gw.aclose()


@pytest.mark.asyncio
async def test_latency_format_matches_spec(caplog):
    """Log format matches HARDWARE.md spec: LATENCY stage=<name> elapsed_ms=<ms>"""
    pipeline, stt, tts, gw = _make_pipeline_with_logging()
    writer = FakeWriter()

    with caplog.at_level(logging.INFO, logger="hermes_bridge.pipeline"):
        await pipeline.run_turn(b"\x00" * 3200, "test-session", writer)

    latency_messages = [r.message for r in caplog.records if "LATENCY" in r.message]

    for msg in latency_messages:
        # Every LATENCY line must match the base pattern
        assert re.match(
            r"LATENCY stage=\w+ elapsed_ms=[\d.]+", msg
        ), f"Does not match spec format: {msg}"

    # The e2e line must also include the breakdown
    e2e_msgs = [m for m in latency_messages if "stage=e2e" in m]
    assert len(e2e_msgs) == 1, f"Expected exactly 1 e2e LATENCY line, got {len(e2e_msgs)}"
    e2e_msg = e2e_msgs[0]
    assert "stt_ms=" in e2e_msg, f"e2e line missing stt_ms: {e2e_msg}"
    assert "gateway_ms=" in e2e_msg, f"e2e line missing gateway_ms: {e2e_msg}"
    assert "tts_ms=" in e2e_msg, f"e2e line missing tts_ms: {e2e_msg}"

    await stt.aclose()
    await tts.aclose()
    await gw.aclose()


@pytest.mark.asyncio
async def test_latency_values_positive(caplog):
    """Timing values are reasonable: not zero, not negative."""
    pipeline, stt, tts, gw = _make_pipeline_with_logging()
    writer = FakeWriter()

    with caplog.at_level(logging.INFO, logger="hermes_bridge.pipeline"):
        await pipeline.run_turn(b"\x00" * 3200, "test-session", writer)

    latency_messages = [r.message for r in caplog.records if "LATENCY" in r.message]

    for msg in latency_messages:
        m = LATENCY_RE.search(msg)
        assert m, f"Failed to parse LATENCY line: {msg}"

        elapsed = float(m.group("elapsed"))
        assert elapsed > 0, f"elapsed_ms must be >0, got {elapsed} in: {msg}"
        # With mocked clients, values should be small but positive (<10s)
        assert elapsed < 10000, f"elapsed_ms suspiciously large: {elapsed} in: {msg}"

        # If e2e line, check breakdown values too
        if m.group("stt") is not None:
            for field in ("stt", "gw", "tts"):
                val = float(m.group(field))
                assert val > 0, f"{field}_ms must be >0, got {val} in: {msg}"
                assert val < 10000, f"{field}_ms suspiciously large: {val} in: {msg}"

            # Breakdown should roughly sum to e2e (within rounding)
            stt_ms = float(m.group("stt"))
            gw_ms = float(m.group("gw"))
            tts_ms = float(m.group("tts"))
            parts_sum = stt_ms + gw_ms + tts_ms
            # e2e includes overhead (reset, send_text calls), so parts <= e2e
            assert parts_sum <= elapsed + 1.0, (
                f"Stage sum ({parts_sum:.1f}) exceeds e2e ({elapsed:.1f}): {msg}"
            )

    await stt.aclose()
    await tts.aclose()
    await gw.aclose()


@pytest.mark.asyncio
async def test_existing_protocol_messages_unchanged(caplog):
    """No regressions: stt/llm/tts/status protocol messages still emitted."""
    pipeline, stt, tts, gw = _make_pipeline_with_logging(
        stt_text="what time is it", gateway_reply="It's 3 PM"
    )
    writer = FakeWriter()

    with caplog.at_level(logging.INFO, logger="hermes_bridge.pipeline"):
        result = await pipeline.run_turn(b"\x00" * 3200, "test-session", writer)

    assert result == "It's 3 PM"

    types = [json.loads(t)["type"] for t in writer.texts]
    assert "stt" in types
    assert "llm" in types
    assert "tts" in types
    assert "status" in types

    # stt message content intact
    stt_msg = json.loads(writer.texts[0])
    assert stt_msg["text"] == "what time is it"
    assert stt_msg["is_final"] is True

    # llm message content intact
    llm_idx = types.index("llm")
    llm_msg = json.loads(writer.texts[llm_idx])
    assert llm_msg["text"] == "It's 3 PM"

    # TTS audio was streamed
    assert len(writer.bytes_data) > 0

    await stt.aclose()
    await tts.aclose()
    await gw.aclose()


@pytest.mark.asyncio
async def test_empty_transcript_still_logs_stt_latency(caplog):
    """Even with empty transcript, STT latency is logged."""
    pipeline, stt, tts, gw = _make_pipeline_with_logging(stt_text="")
    writer = FakeWriter()

    with caplog.at_level(logging.INFO, logger="hermes_bridge.pipeline"):
        await pipeline.run_turn(b"\x00" * 3200, "test-session", writer)

    latency_messages = [r.message for r in caplog.records if "LATENCY" in r.message]
    stt_latency = [m for m in latency_messages if "stage=stt" in m]
    assert len(stt_latency) == 1, (
        f"Expected 1 STT LATENCY line for empty transcript, got {len(stt_latency)}"
    )

    # No gateway/tts/e2e latency for empty transcript (early return)
    e2e_latency = [m for m in latency_messages if "stage=e2e" in m]
    assert len(e2e_latency) == 0, "e2e should not be logged on empty transcript early return"

    await stt.aclose()
    await tts.aclose()
    await gw.aclose()
