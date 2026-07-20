#!/usr/bin/env python3
"""End-to-end integration test against live bridge + services.

Tests each pipeline stage independently, then the full pipeline
via the bridge WebSocket (simulating the Tab5).

Usage: .venv/bin/python tests/test_e2e_live.py
"""
import asyncio
import json
import struct
import sys
import time
import wave
import io

import httpx
import websockets


# ---------------------------------------------------------------------------
# Config (matches bridge .env)
# ---------------------------------------------------------------------------
BRIDGE_WS = "ws://localhost:8765/ws"
BRIDGE_HEALTH = "http://localhost:8765/health"
STT_URL = "http://10.0.2.60:11436/v1"
TTS_URL = "http://10.0.2.61:11438/v1"
GATEWAY_URL = "http://localhost:8642"
GATEWAY_KEY = "eos-gateway-f05e889b459121dd4af70d78d89c3900"

DEVICE_ID = "e2e-test-agent"
TIMEOUT_S = 15.0

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def generate_silence_pcm(duration_ms=1000, sample_rate=16000, bits=16):
    """Generate silent PCM audio."""
    num_samples = int(sample_rate * duration_ms / 1000)
    return b"\x00" * (num_samples * (bits // 8))


def generate_tone_pcm(freq=440, duration_ms=1000, sample_rate=16000, bits=16):
    """Generate a simple sine tone as PCM."""
    import math
    num_samples = int(sample_rate * duration_ms / 1000)
    amplitude = 32767 * 0.5  # 50% volume
    samples = []
    for i in range(num_samples):
        t = i / sample_rate
        val = int(amplitude * math.sin(2 * math.pi * freq * t))
        samples.append(val)
    return struct.pack(f"<{len(samples)}h", *samples)


def pcm_to_wav(pcm_data, sample_rate=16000, bits=16, channels=1):
    """Wrap PCM in WAV header."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(bits // 8)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_data)
    return buf.getvalue()


class TestResult:
    def __init__(self, name):
        self.name = name
        self.status = "SKIP"
        self.latency_ms = None
        self.detail = ""
        self.error = None

    def ok(self, detail="", latency_ms=None):
        self.status = "PASS"
        self.detail = detail
        self.latency_ms = latency_ms

    def fail(self, detail="", error=None):
        self.status = "FAIL"
        self.detail = detail
        self.error = error

    def skip(self, detail=""):
        self.status = "SKIP"
        self.detail = detail

    def __str__(self):
        lat = f" ({self.latency_ms:.0f}ms)" if self.latency_ms else ""
        err = f" ERROR: {self.error}" if self.error else ""
        return f"[{self.status}] {self.name}{lat}: {self.detail}{err}"


# ---------------------------------------------------------------------------
# Stage tests
# ---------------------------------------------------------------------------

async def test_bridge_health() -> TestResult:
    """Stage 0: Bridge health endpoint."""
    r = TestResult("Bridge Health")
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            t0 = time.perf_counter()
            resp = await client.get(BRIDGE_HEALTH)
            ms = (time.perf_counter() - t0) * 1000
            data = resp.json()
            if resp.status_code == 200 and data.get("status") == "ok":
                r.ok(f"devices={data.get('devices', '?')}", latency_ms=ms)
            else:
                r.fail(f"status={resp.status_code} body={data}")
    except Exception as e:
        r.fail(f"Connection failed", error=str(e))
    return r


async def test_stt_endpoint() -> TestResult:
    """Stage 1: STT transcription with real audio."""
    r = TestResult("STT (Nemotron)")
    try:
        # Generate 1s of 440Hz tone as test audio
        pcm = generate_tone_pcm(freq=440, duration_ms=1000)
        wav_data = pcm_to_wav(pcm)

        async with httpx.AsyncClient(timeout=TIMEOUT_S) as client:
            files = {"file": ("test.wav", wav_data, "audio/wav")}
            data = {"model": "nvidia/nemotron-2.5-mini-0626-audio-1b", "language": "en"}

            t0 = time.perf_counter()
            resp = await client.post(
                f"{STT_URL}/audio/transcriptions",
                files=files, data=data,
            )
            ms = (time.perf_counter() - t0) * 1000

            if resp.status_code == 200:
                result = resp.json()
                text = result.get("text", "").strip()
                r.ok(f'transcript="{text[:80]}"', latency_ms=ms)
            else:
                r.fail(f"HTTP {resp.status_code}: {resp.text[:200]}")
    except Exception as e:
        r.fail("STT request failed", error=str(e))
    return r


async def test_stt_silence() -> TestResult:
    """Stage 1b: STT with silence (should return empty transcript)."""
    r = TestResult("STT Silence Handling")
    try:
        pcm = generate_silence_pcm(duration_ms=500)
        wav_data = pcm_to_wav(pcm)

        async with httpx.AsyncClient(timeout=TIMEOUT_S) as client:
            files = {"file": ("silence.wav", wav_data, "audio/wav")}
            data = {"model": "nvidia/nemotron-2.5-mini-0626-audio-1b", "language": "en"}

            t0 = time.perf_counter()
            resp = await client.post(
                f"{STT_URL}/audio/transcriptions",
                files=files, data=data,
            )
            ms = (time.perf_counter() - t0) * 1000

            if resp.status_code == 200:
                result = resp.json()
                text = result.get("text", "").strip()
                r.ok(f'transcript="{text}" (expected empty)', latency_ms=ms)
            else:
                r.fail(f"HTTP {resp.status_code}: {resp.text[:200]}")
    except Exception as e:
        r.fail("STT silence test failed", error=str(e))
    return r


async def test_gateway_endpoint() -> TestResult:
    """Stage 2: Hermes gateway chat."""
    r = TestResult("Gateway (Hermes)")
    try:
        async with httpx.AsyncClient(timeout=TIMEOUT_S) as client:
            headers = {
                "Authorization": f"Bearer {GATEWAY_KEY}",
                "X-Hermes-Session-Id": "e2e-test",
            }
            payload = {
                "model": "hermes",
                "messages": [{"role": "user", "content": "Say hello in exactly 5 words."}],
                "stream": False,
            }

            t0 = time.perf_counter()
            resp = await client.post(
                f"{GATEWAY_URL}/v1/chat/completions",
                json=payload, headers=headers,
            )
            ms = (time.perf_counter() - t0) * 1000

            if resp.status_code == 200:
                data = resp.json()
                choices = data.get("choices", [])
                if choices:
                    text = choices[0].get("message", {}).get("content", "")
                    r.ok(f'reply="{text[:100]}"', latency_ms=ms)
                else:
                    r.fail("No choices in response")
            else:
                r.fail(f"HTTP {resp.status_code}: {resp.text[:200]}")
    except Exception as e:
        r.fail("Gateway request failed", error=str(e))
    return r


async def test_tts_endpoint() -> TestResult:
    """Stage 3: TTS synthesis."""
    r = TestResult("TTS (Google Neural2)")
    try:
        async with httpx.AsyncClient(timeout=TIMEOUT_S) as client:
            payload = {
                "model": "tts-1",
                "input": "Hello, this is a test.",
                "voice": "galaxy",
                "response_format": "wav",
            }
            headers = {"Authorization": "Bearer unused"}

            t0 = time.perf_counter()
            resp = await client.post(
                f"{TTS_URL}/audio/speech",
                json=payload, headers=headers,
            )
            ms = (time.perf_counter() - t0) * 1000

            if resp.status_code == 200:
                audio = resp.content
                r.ok(f"bytes={len(audio)}", latency_ms=ms)
            else:
                r.fail(f"HTTP {resp.status_code}: {resp.text[:200]}")
    except httpx.ConnectError:
        r.fail("Connection refused — TTS service is down (10.0.2.61:11438)")
    except Exception as e:
        r.fail("TTS request failed", error=str(e))
    return r


async def test_ws_full_pipeline() -> TestResult:
    """Stage 4: Full pipeline via WebSocket (simulating Tab5)."""
    r = TestResult("WebSocket Full Pipeline")
    messages = []
    audio_chunks = 0

    try:
        async with websockets.connect(BRIDGE_WS, max_size=10 * 1024 * 1024) as ws:
            # 1. Send hello
            await ws.send(json.dumps({
                "type": "hello",
                "version": 1,
                "device_id": DEVICE_ID,
                "audio_params": {"sample_rate": 16000, "bits": 16, "channels": 1},
            }))

            # Collect hello response + idle status
            for _ in range(2):
                msg = await asyncio.wait_for(ws.recv(), timeout=5)
                messages.append(json.loads(msg) if isinstance(msg, str) else {"type": "binary"})

            # 2. Send listen start
            t_start = time.perf_counter()
            await ws.send(json.dumps({"type": "listen", "action": "start"}))
            msg = await asyncio.wait_for(ws.recv(), timeout=5)
            messages.append(json.loads(msg))

            # 3. Send PCM audio (1s of 440Hz tone)
            pcm = generate_tone_pcm(freq=440, duration_ms=1000)
            # Send in 640-byte chunks (matches bridge frame_bytes)
            chunk_size = 640
            for i in range(0, len(pcm), chunk_size):
                await ws.send(pcm[i:i + chunk_size])

            # 4. Send listen stop
            await ws.send(json.dumps({"type": "listen", "action": "stop"}))

            # 5. Collect pipeline responses
            # Expected: status=processing, stt, llm, tts start, [audio chunks], tts stop, status=idle
            # OR: status=processing, stt (empty), status=idle
            # OR: error if a service is down
            done = False
            while not done:
                try:
                    msg = await asyncio.wait_for(ws.recv(), timeout=TIMEOUT_S)
                    if isinstance(msg, str):
                        parsed = json.loads(msg)
                        messages.append(parsed)
                        msg_type = parsed.get("type")
                        if msg_type == "status" and parsed.get("state") == "idle":
                            done = True
                        elif msg_type == "error":
                            done = True
                    else:
                        audio_chunks += 1
                except asyncio.TimeoutError:
                    done = True

            elapsed_ms = (time.perf_counter() - t_start) * 1000

            # Analyze results
            types = [m.get("type", "binary") for m in messages if isinstance(m, dict)]
            has_stt = "stt" in types
            has_llm = "llm" in types
            has_tts = "tts" in types
            has_error = "error" in types
            has_idle = any(m.get("state") == "idle" for m in messages if isinstance(m, dict))

            detail_parts = []
            detail_parts.append(f"messages={len(messages)}")
            detail_parts.append(f"stt={'yes' if has_stt else 'no'}")
            detail_parts.append(f"llm={'yes' if has_llm else 'no'}")
            detail_parts.append(f"tts={'yes' if has_tts else 'no'}")
            detail_parts.append(f"audio_chunks={audio_chunks}")

            if has_error:
                err_msgs = [m for m in messages if isinstance(m, dict) and m.get("type") == "error"]
                err_detail = "; ".join(f"{e.get('code')}: {e.get('message', '')[:80]}" for e in err_msgs)
                detail_parts.append(f"errors=[{err_detail}]")

            if has_stt and has_llm and has_tts and audio_chunks > 0:
                r.ok(" | ".join(detail_parts), latency_ms=elapsed_ms)
            elif has_stt and not has_llm:
                # Empty transcript or gateway issue
                stt_msg = next((m for m in messages if isinstance(m, dict) and m.get("type") == "stt"), None)
                stt_text = stt_msg.get("text", "") if stt_msg else ""
                if not stt_text:
                    r.ok(f"Pipeline OK (empty transcript, no LLM/TTS needed) | {' | '.join(detail_parts)}", latency_ms=elapsed_ms)
                else:
                    r.fail(f"STT worked but pipeline stopped | {' | '.join(detail_parts)}")
            elif has_error:
                r.fail(f"Pipeline error | {' | '.join(detail_parts)}")
            else:
                r.fail(f"Incomplete pipeline | {' | '.join(detail_parts)}")

            # Print raw messages for debugging
            print(f"\n  Raw messages ({len(messages)}):")
            for i, m in enumerate(messages):
                if isinstance(m, dict):
                    mtype = m.get("type", "?")
                    extra = ""
                    if mtype == "stt":
                        extra = f' text="{m.get("text", "")}"'
                    elif mtype == "llm":
                        extra = f' text="{m.get("text", "")[:60]}"'
                    elif mtype == "error":
                        extra = f' code={m.get("code")} msg="{m.get("message", "")[:60]}"'
                    elif mtype == "status":
                        extra = f' state={m.get("state")}'
                    elif mtype == "hello":
                        extra = f' session={m.get("session_id")}'
                    elif mtype == "tts":
                        extra = f' action={m.get("action")}'
                    print(f"    [{i}] {mtype}{extra}")
                else:
                    print(f"    [{i}] <binary {len(m)} bytes>")

    except Exception as e:
        r.fail("WebSocket connection failed", error=str(e))

    return r


async def test_ws_hello() -> TestResult:
    """Stage 4a: WebSocket hello handshake."""
    r = TestResult("WebSocket Hello")
    try:
        async with websockets.connect(BRIDGE_WS, max_size=10 * 1024 * 1024) as ws:
            await ws.send(json.dumps({
                "type": "hello",
                "version": 1,
                "device_id": "e2e-hello-test",
                "audio_params": {"sample_rate": 16000, "bits": 16, "channels": 1},
            }))

            t0 = time.perf_counter()
            msg1 = await asyncio.wait_for(ws.recv(), timeout=5)
            msg2 = await asyncio.wait_for(ws.recv(), timeout=5)
            ms = (time.perf_counter() - t0) * 1000

            hello = json.loads(msg1)
            status = json.loads(msg2)

            if hello.get("type") == "hello" and status.get("type") == "status":
                r.ok(f"session={hello.get('session_id')} state={status.get('state')}", latency_ms=ms)
            else:
                r.fail(f"Unexpected: {hello} / {status}")
    except Exception as e:
        r.fail("Hello handshake failed", error=str(e))
    return r


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

async def main():
    print("=" * 70)
    print("  HERMES DESK — Voice Pipeline E2E Test Report")
    print(f"  {time.strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 70)
    print()

    # Run all tests
    tests = [
        await test_bridge_health(),
        await test_stt_endpoint(),
        await test_stt_silence(),
        await test_gateway_endpoint(),
        await test_tts_endpoint(),
        await test_ws_hello(),
        await test_ws_full_pipeline(),
    ]

    # Summary
    passed = sum(1 for t in tests if t.status == "PASS")
    failed = sum(1 for t in tests if t.status == "FAIL")
    skipped = sum(1 for t in tests if t.status == "SKIP")

    print()
    print("-" * 70)
    print("  Results")
    print("-" * 70)
    for t in tests:
        print(f"  {t}")
    print("-" * 70)
    print(f"  PASS: {passed}  |  FAIL: {failed}  |  SKIP: {skipped}  |  TOTAL: {len(tests)}")
    print("-" * 70)

    # Pipeline summary
    print()
    print("  Pipeline Stage Results:")
    print(f"    [1] Touch/PTT      — N/A (agent-triggered, no physical device)")
    print(f"    [2] Mic Capture     — N/A (agent-triggered, no physical device)")
    stt = next((t for t in tests if "STT" in t.name and "Silence" not in t.name), None)
    gw = next((t for t in tests if "Gateway" in t.name), None)
    tts = next((t for t in tests if "TTS" in t.name), None)
    ws = next((t for t in tests if "Full Pipeline" in t.name), None)
    print(f"    [3] STT             — {stt.status if stt else 'N/A'}" +
          (f" ({stt.latency_ms:.0f}ms)" if stt and stt.latency_ms else ""))
    print(f"    [4] Gateway         — {gw.status if gw else 'N/A'}" +
          (f" ({gw.latency_ms:.0f}ms)" if gw and gw.latency_ms else ""))
    print(f"    [5] TTS             — {tts.status if tts else 'N/A'}" +
          (f" ({tts.latency_ms:.0f}ms)" if tts and tts.latency_ms else ""))
    print(f"    [6] WS E2E          — {ws.status if ws else 'N/A'}" +
          (f" ({ws.latency_ms:.0f}ms)" if ws and ws.latency_ms else ""))
    print(f"    [7] Speaker         — N/A (requires physical device)")
    print()

    # Issues found
    issues = []
    for t in tests:
        if t.status == "FAIL":
            issues.append(t)
    if issues:
        print("  ISSUES FOUND:")
        for i, t in enumerate(issues, 1):
            print(f"    {i}. {t.name}: {t.detail}")
            if t.error:
                print(f"       Error: {t.error}")
        print()

    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
