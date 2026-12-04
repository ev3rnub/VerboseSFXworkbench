#!/usr/bin/env python3
"""
test_voice_client.py — OFFLINE test suite for voice_client.py (t_7d051b82).

Tests the Kokoro HTTP client without needing:
- torch, MLX, flet, or any audio engine
- The real Kokoro TTS server running
- Network access (all HTTP faked via http.server on ephemeral ports)

Tests:
1. synthesize success — writes WAV to disk
2. synthesize 400 error parse — server error message extracted
3. synthesize connection-refused — clear "server not running" message
4. voices() parse — list of voice IDs extracted from JSON
5. voice_label decoder — language + gender extraction from voice ID

Runs with: python3 scripts/test_voice_client.py
No external deps beyond stdlib.
"""
import os
import sys
import json
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import urlparse

# add repo root to path
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

import voice_client


class FakeKokoroHandler(BaseHTTPRequestHandler):
    """Fake Kokoro API server for testing."""

    def log_message(self, format, *args):
        """Suppress default logging."""
        pass

    def do_GET(self):
        parsed = urlparse(self.path)

        if parsed.path == "/health":
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            health = {
                "ok": True,
                "loaded": True,
                "error": None,
                "model": "mlx-community/Kokoro-82M-bf16",
                "revision": "a71e4d38b236d968966a2002c4c895dbd12b1c3c",
                "sample_rate": 24000,
            }
            self.wfile.write(json.dumps(health).encode("utf-8"))

        elif parsed.path == "/v1/voices":
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            # Return 54 fake voice IDs matching the real Kokoro pattern
            voices = [
                f"{'abefhijpz'[i // 6]}{'fm'[(i // 3) % 2]}_voice{i:02d}"
                for i in range(54)
            ]
            data = {"voices": voices}
            self.wfile.write(json.dumps(data).encode("utf-8"))

        else:
            self.send_response(404)
            self.end_headers()

    def do_POST(self):
        parsed = urlparse(self.path)

        if parsed.path == "/v1/audio/speech":
            # Read request body
            content_length = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(content_length).decode("utf-8")
            payload = json.loads(body)

            # Validate payload
            if not payload.get("input"):
                self.send_response(400)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                error = {
                    "error": {
                        "message": "Missing 'input' field in request"
                    }
                }
                self.wfile.write(json.dumps(error).encode("utf-8"))
                return

            voice = payload.get("voice", "af_heart")
            # Check if voice is in the fake list
            valid_voices = [
                f"{'abefhijpz'[i // 6]}{'fm'[(i // 3) % 2]}_voice{i:02d}"
                for i in range(54)
            ]
            if voice not in valid_voices:
                self.send_response(400)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                error = {
                    "error": {
                        "message": f"Not a valid voice: '{voice}'"
                    }
                }
                self.wfile.write(json.dumps(error).encode("utf-8"))
                return

            # Simulate successful synthesis: return fake WAV bytes
            # A minimal valid WAV header (44 bytes) + some data
            wav_header = (
                b"RIFF"
                + (36 + 1000).to_bytes(4, "little")  # file size - 8
                + b"WAVE"
                + b"fmt "
                + (16).to_bytes(4, "little")  # fmt chunk size
                + (1).to_bytes(2, "little")  # format (PCM)
                + (1).to_bytes(2, "little")  # channels (mono)
                + (24000).to_bytes(4, "little")  # sample rate
                + (24000 * 2).to_bytes(4, "little")  # byte rate
                + (2).to_bytes(2, "little")  # block align
                + (16).to_bytes(2, "little")  # bits per sample
                + b"data"
                + (1000).to_bytes(4, "little")  # data size
            )
            wav_data = wav_header + b"\x00" * 1000

            self.send_response(200)
            self.send_header("Content-Type", "audio/wav")
            self.send_header("Content-Length", str(len(wav_data)))
            self.end_headers()
            self.wfile.write(wav_data)

        else:
            self.send_response(404)
            self.end_headers()


def start_fake_server():
    """Start a fake Kokoro server on an ephemeral port.
    
    Returns (server, port, thread).
    """
    server = HTTPServer(("127.0.0.1", 0), FakeKokoroHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    # Give server a moment to bind
    time.sleep(0.1)
    return server, port, thread


def test_synthesize_success(tmpdir):
    """Test successful synthesis: POST returns WAV, saved to disk."""
    server, port, thread = start_fake_server()
    original_url = voice_client.KOKORO_BASE_URL

    try:
        # Monkeypatch the base URL
        voice_client.KOKORO_BASE_URL = f"http://127.0.0.1:{port}"

        out_path = os.path.join(tmpdir, "test_voice.wav")
        result = voice_client.synthesize(
            text="Hello, world!",
            voice="af_voice00",
            speed=1.0,
            out_path=out_path,
            timeout=5.0,
        )

        assert result == out_path, f"Expected {out_path}, got {result}"
        assert os.path.isfile(out_path), "WAV file not written"
        assert os.path.getsize(out_path) > 0, "WAV file is empty"

        # Verify WAV header
        with open(out_path, "rb") as f:
            header = f.read(4)
        assert header == b"RIFF", "Not a valid WAV file"

        print(f"  synthesize: wrote {os.path.basename(out_path)} ({os.path.getsize(out_path)} bytes)  ✓")

    finally:
        voice_client.KOKORO_BASE_URL = original_url
        server.shutdown()
        server.server_close()


def test_synthesize_error_400(tmpdir):
    """Test 400 error parse: server returns error message, extracted by client."""
    server, port, thread = start_fake_server()
    original_url = voice_client.KOKORO_BASE_URL

    try:
        voice_client.KOKORO_BASE_URL = f"http://127.0.0.1:{port}"

        out_path = os.path.join(tmpdir, "error_test.wav")

        try:
            voice_client.synthesize(
                text="Hello",
                voice="invalid_voice_not_in_list",
                speed=1.0,
                out_path=out_path,
                timeout=5.0,
            )
            assert False, "Expected VoiceError for invalid voice"
        except voice_client.VoiceError as e:
            error_msg = str(e)
            assert "Not a valid voice" in error_msg, \
                f"Error message should contain server error, got: {error_msg}"
            print(f"  synthesize 400: parsed server error: {error_msg[:60]}...  ✓")

    finally:
        voice_client.KOKORO_BASE_URL = original_url
        server.shutdown()
        server.server_close()


def test_synthesize_connection_refused(tmpdir):
    """Test connection refused: no server running, clear message."""
    # Use a port that's definitely not listening
    unused_port = 59999

    original_url = voice_client.KOKORO_BASE_URL
    voice_client.KOKORO_BASE_URL = f"http://127.0.0.1:{unused_port}"

    try:
        out_path = os.path.join(tmpdir, "refused_test.wav")
        voice_client.synthesize(
            text="Hello",
            voice="af_voice00",
            speed=1.0,
            out_path=out_path,
            timeout=2.0,
        )
        assert False, "Expected VoiceError for connection refused"
    except voice_client.VoiceError as e:
        error_msg = str(e)
        assert "Cannot connect" in error_msg or "Connection refused" in error_msg, \
            f"Error should mention connection issue, got: {error_msg}"
        print(f"  synthesize connection-refused: {error_msg[:60]}...  ✓")
    finally:
        voice_client.KOKORO_BASE_URL = original_url


def test_voices_parse():
    """Test voices() parse: GET /v1/voices returns list of 54 voice IDs."""
    server, port, thread = start_fake_server()
    original_url = voice_client.KOKORO_BASE_URL

    try:
        voice_client.KOKORO_BASE_URL = f"http://127.0.0.1:{port}"

        voices = voice_client.voices()
        assert isinstance(voices, list), f"Expected list, got {type(voices)}"
        assert len(voices) == 54, f"Expected 54 voices, got {len(voices)}"
        assert "af_voice00" in voices, "Expected voice af_voice00 in list"
        print(f"  voices(): parsed {len(voices)} voice IDs  ✓")

    finally:
        voice_client.KOKORO_BASE_URL = original_url
        server.shutdown()
        server.server_close()


def test_voice_label_decoder():
    """Test voice_label decoder: language + gender from voice ID."""
    # Test cases: (voice_id, expected_language, expected_gender)
    test_cases = [
        ("af_heart", "American English", "female"),
        ("am_michael", "American English", "male"),
        ("bf_emma", "British English", "female"),
        ("bm_george", "British English", "male"),
        ("ef_dora", "Spanish", "female"),
        ("ff_siwis", "French", "female"),
        ("jf_nezumi", "Japanese", "female"),
        ("jm_kumo", "Japanese", "male"),
        ("zf_xiaobei", "Mandarin Chinese", "female"),
        ("zm_yunyang", "Mandarin Chinese", "male"),
        ("pf_dora", "Brazilian Portuguese", "female"),
    ]

    for vid, expected_lang, expected_gender in test_cases:
        label = voice_client.voice_label(vid)
        assert expected_lang in label, \
            f"voice_label({vid}) should contain '{expected_lang}', got: {label}"
        assert expected_gender in label, \
            f"voice_label({vid}) should contain '{expected_gender}', got: {label}"
        print(f"  voice_label({vid}): {label}  ✓")


def main():
    tmpdir = tempfile.mkdtemp(prefix="vrsfx_voice_test_")
    print(f"test dir: {tmpdir}")
    print()

    print("test_synthesize_success:")
    test_synthesize_success(tmpdir)

    print()
    print("test_synthesize_error_400:")
    test_synthesize_error_400(tmpdir)

    print()
    print("test_synthesize_connection_refused:")
    test_synthesize_connection_refused(tmpdir)

    print()
    print("test_voices_parse:")
    test_voices_parse()

    print()
    print("test_voice_label_decoder:")
    test_voice_label_decoder()

    print()
    print("ALL TESTS PASS")

    # cleanup
    import shutil
    shutil.rmtree(tmpdir, ignore_errors=True)


if __name__ == "__main__":
    main()