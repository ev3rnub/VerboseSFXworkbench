#!/usr/bin/env python3
"""
voice_client.py — HTTP client for local Kokoro-82M TTS server.

Kokoro runs as a separate MLX server (launchd: dev.hermes.kokoro-tts, port 8770).
This module talks to it via OpenAI-compatible HTTP endpoints:
  GET  /health          -> {"ok": true, "loaded": true, ...}
  GET  /v1/voices       -> {"voices": ["af_heart", "am_michael", ...]}
  POST /v1/audio/speech -> binary WAV payload

No torch/flet/MLX imports — stdlib only.
"""
import json
import os
import urllib.request
import urllib.error
from typing import Optional

from config import (
    KOKORO_BASE_URL,
    KOKORO_DEFAULT_VOICE,
    KOKORO_SAMPLE_RATE,
    SPEED_OPTIONS,
    VOICE_LANG,
)


class VoiceError(Exception):
    """Voice synthesis failed (server error, bad request, or connection refused)."""
    pass


def health(timeout: float = 2.0) -> Optional[dict]:
    """
    Check if the Kokoro server is alive.

    Returns the health dict if the server responds, or None if connection
    fails (server not running / port closed).

    Args:
        timeout: seconds to wait for server response (default 2.0s)

    Returns:
        dict with keys like {"ok": True, "loaded": True, "model": "...", ...}
        or None if server unreachable.
    """
    url = f"{KOKORO_BASE_URL}/health"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            if resp.status == 200:
                return json.loads(resp.read().decode("utf-8"))
            return None
    except (urllib.error.URLError, urllib.error.HTTPError, OSError, json.JSONDecodeError):
        return None


def voices() -> list[str]:
    """
    Fetch the list of 54 Kokoro voice IDs.

    Returns:
        List of voice IDs, e.g. ["af_heart", "am_michael", ...]

    Raises:
        VoiceError: if the server is unreachable or returns an error.
    """
    url = f"{KOKORO_BASE_URL}/v1/voices"
    try:
        with urllib.request.urlopen(url, timeout=5.0) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            voice_list = data.get("voices", [])
            if not isinstance(voice_list, list):
                raise VoiceError(f"Invalid voices response: expected list, got {type(voice_list)}")
            return voice_list
    except urllib.error.URLError as e:
        raise VoiceError(f"Cannot connect to Kokoro server at {KOKORO_BASE_URL}: {e.reason}")
    except urllib.error.HTTPError as e:
        raise VoiceError(f"Kokoro server HTTP error {e.code}: {e.reason}")
    except json.JSONDecodeError as e:
        raise VoiceError(f"Invalid JSON from /v1/voices: {e}")


def voice_label(vid: str) -> str:
    """
    Decode a voice ID into a human-readable language+gender label.

    Kokoro voice IDs follow the pattern: {lang_code}{gender}_{name}
      - lang_code: first letter (a=en-us, b=en-gb, e=es, f=fr, h=hi, i=it, j=ja, p=pt-br, z=zh)
      - gender: second letter (f=female, m=male)
      - name: rest of the ID

    Examples:
        voice_label("af_heart") -> "American English, female (heart)"
        voice_label("am_michael") -> "American English, male (michael)"
        voice_label("jf_nezumi") -> "Japanese, female (nezumi)"
        voice_label("zf_xiaobei") -> "Mandarin Chinese, female (xiaobei)"

    Args:
        vid: voice ID (e.g. "af_heart")

    Returns:
        Human-readable label, or the raw vid if parsing fails.
    """
    if not vid or len(vid) < 3:
        return vid

    # Split at underscore to get the code part (e.g. "af_heart" -> "af", "heart")
    parts = vid.split("_", 1)
    if len(parts) < 2:
        return vid

    code_part, name_part = parts
    if len(code_part) < 2:
        return vid

    lang_code = code_part[0].lower()
    gender_code = code_part[1].lower()

    # Map language code
    lang_name = VOICE_LANG.get(lang_code)
    if not lang_name:
        # Unknown language code, return raw vid
        return vid

    # Map gender
    if gender_code == "f":
        gender = "female"
    elif gender_code == "m":
        gender = "male"
    else:
        # Unknown gender code
        return vid

    # Expand language names
    lang_full = {
        "en-us": "American English",
        "en-gb": "British English",
        "es": "Spanish",
        "fr": "French",
        "hi": "Hindi",
        "it": "Italian",
        "ja": "Japanese",
        "pt-br": "Brazilian Portuguese",
        "zh": "Mandarin Chinese",
    }.get(lang_name, lang_name)

    return f"{lang_full}, {gender} ({name_part})"


def synthesize(
    text: str,
    voice: str = KOKORO_DEFAULT_VOICE,
    speed: float = 1.0,
    out_path: str = ".cache/voice_output.wav",
    timeout: float = 120.0,
) -> str:
    """
    Synthesize speech from text using the Kokoro TTS server.

    Sends a POST request to /v1/audio/speech with the text, voice, and speed
    parameters. The server returns a WAV binary payload, which is saved to
    out_path.

    Args:
        text: the text to synthesize (required)
        voice: voice ID (default from config.KOKORO_DEFAULT_VOICE, e.g. "af_heart")
        speed: speech speed multiplier (0.5–2.0; default 1.0)
        out_path: output WAV file path (default ".cache/voice_output.wav")
        timeout: HTTP request timeout in seconds (default 120s for long text)

    Returns:
        The path to the output WAV file.

    Raises:
        VoiceError: if the server is unreachable, returns an error, or the
                    request fails. The error message includes the server's
                    error details if available.

    Example:
        >>> path = synthesize("Hello world", voice="af_heart", speed=1.0, out_path="output.wav")
        >>> print(f"Saved to {path}")
    """
    if not text or not text.strip():
        raise VoiceError("Text is empty or whitespace-only")

    # Ensure output directory exists
    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    # Build JSON payload
    payload = {
        "input": text,
        "voice": voice,
        "speed": speed,
        "response_format": "wav",
    }
    json_bytes = json.dumps(payload).encode("utf-8")

    url = f"{KOKORO_BASE_URL}/v1/audio/speech"
    req = urllib.request.Request(
        url,
        data=json_bytes,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status != 200:
                raise VoiceError(f"Unexpected HTTP status {resp.status}")

            # Read WAV binary payload
            wav_bytes = resp.read()
            if not wav_bytes:
                raise VoiceError("Server returned empty response")

            # Write to file
            with open(out_path, "wb") as f:
                f.write(wav_bytes)

            return out_path

    except urllib.error.HTTPError as e:
        # Try to parse error body (400 shape: {"error": {"message": ...}})
        error_msg = f"Kokoro server HTTP error {e.code}"
        try:
            error_body = e.read().decode("utf-8")
            error_json = json.loads(error_body)
            if "error" in error_json and "message" in error_json["error"]:
                error_msg += f": {error_json['error']['message']}"
            else:
                error_msg += f": {error_body}"
        except Exception:
            # Fallback to reason if body parse fails
            error_msg += f": {e.reason}"

        raise VoiceError(error_msg)

    except urllib.error.URLError as e:
        # Connection refused, timeout, or other network error
        if "Connection refused" in str(e.reason):
            raise VoiceError(
                f"Cannot connect to Kokoro server at {KOKORO_BASE_URL}. "
                f"Is the server running? (launchd: dev.hermes.kokoro-tts)"
            )
        raise VoiceError(f"Network error connecting to Kokoro server: {e.reason}")

    except OSError as e:
        raise VoiceError(f"Failed to write output file {out_path}: {e}")

    except Exception as e:
        raise VoiceError(f"Unexpected error during synthesis: {e}")