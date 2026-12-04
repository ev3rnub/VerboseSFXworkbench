"""titles — prompt -> short clip title via a small oMLX chat model (t5).

Best effort BY DESIGN: server down, model missing, timeout, or a rambling
answer all return "" and History keeps showing the raw prompt. Never
raises, never blocks the caller — app.py runs this on a page thread
(same pattern as reload_history). The oMLX server STORES the model;
this module only talks to its OpenAI-compatible /v1/chat/completions.
"""
import json
import re
import urllib.request

import config

SYSTEM = ("You name sound-effect clips. Given a text prompt describing a "
          "sound, reply with ONLY a 2-4 word title on ONE line. No quotes, "
          "no alternatives, no 'Or:', no ending punctuation, no "
          "explanation. Example — prompt: 'metallic clang, reverb tail' -> "
          "Metallic Clang Tail")


def title_for(prompt: str, timeout: float | None = None, opener=None) -> str:
    """Return a short title for `prompt`, or "" when anything fails.

    `opener(request, timeout)` -> context manager yielding an HTTP
    response; defaults to urllib.request.urlopen. Injectable so the
    offline test suite never touches the network.
    """
    prompt = (prompt or "").strip()
    if not prompt:
        return ""
    body = json.dumps({
        "model": config.TITLE_MODEL,
        "messages": [{"role": "system", "content": SYSTEM},
                     {"role": "user", "content": prompt[:400]}],
        "max_tokens": 24,
        "temperature": 0.2,
        "stream": False,
    }).encode("utf-8")
    req = urllib.request.Request(
        config.OMLX_BASE_URL.rstrip("/") + "/chat/completions",
        data=body, headers={"Content-Type": "application/json"})
    if opener is None:
        def opener(request, t):
            return urllib.request.urlopen(request, timeout=t)
    try:
        with opener(req, timeout or config.TITLE_TIMEOUT_S) as r:
            data = json.loads(r.read().decode("utf-8"))
        text = data["choices"][0]["message"]["content"] or ""
    except Exception:
        return ""
    # first line only — models sometimes append "Or: <alt>" variants
    text = text.strip().splitlines()[0] if text.strip() else ""
    text = re.sub(r"[\"'`]+", " ", text).strip()
    # refuse anything that smells like alternatives / explanation, not a title
    if not text or re.search(r"\b(or|aka|note:|here|option)\b", text,
                             re.IGNORECASE):
        return ""
    words = text.split()
    if not words or len(words) > 6:
        return ""                      # rambling or empty -> keep prompt
    return " ".join(words)[:48]