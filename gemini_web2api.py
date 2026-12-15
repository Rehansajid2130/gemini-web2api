#!/usr/bin/env python3

"""

gemini-web2api - Gemini Web to OpenAI API proxy.

Converts Google Gemini's web interface into an OpenAI-compatible API server.

Zero authentication required. Works on any platform (Windows/macOS/Linux).

Usage:

    pip install httpx

    python gemini_web2api.py [--port 8081] [--config config.json]

Client configuration (Cherry Studio, ChatBox, etc.):

    Base URL: http://localhost:8081/v1

    API Key: (anything or empty)

How it works:

    Sends requests directly to Gemini's public StreamGenerate endpoint.

    The backend does not verify authentication for basic text generation.

    Model selection via MODE_CATEGORY field [79] in the request payload.

    This is NOT a user-tier spoofing attack - the endpoint simply doesn't

    require auth for anonymous access.

"""

import json

import urllib.request

import urllib.parse

import time

import ssl

import sys

import uuid

import re

import os

import hashlib

import argparse

import base64

import binascii

from typing import Optional

from http.server import HTTPServer, BaseHTTPRequestHandler

from socketserver import ThreadingMixIn

try:

    import httpx

    HAS_HTTPX = True

except ImportError:

    HAS_HTTPX = False

__version__ = "1.1.0"

# ─── Configuration ───────────────────────────────────────────────────────────

DEFAULT_CONFIG = {

    "port": 8081,

    "host": "0.0.0.0",

    "retry_attempts": 3,

    "retry_delay_sec": 2,

    "request_timeout_sec": 180,

    "gemini_bl": "boq_assistant-bard-web-server_20260716.08_p0",

    "auth_user": None,

    "xsrf_token": None,

    "default_model": "gemini-3.6-flash",

    "log_requests": True,

    "cookie_file": None,

    "proxy": None,

    "api_keys": [],

    "temporary_chats": False,

    "ticket_timeout_sec": 25,

    "send_model_ticket": True,

    "model_tickets": {},

}

CONFIG = dict(DEFAULT_CONFIG)

# ─── Models ──────────────────────────────────────────────────────────────────

# Mapping from JS source: MODE_CATEGORY enum (028-6eb337387583.js)

#   1=FAST, 2=THINKING, 3=PRO, 4=AUTO, 5=FAST_DYNAMIC_THINKING, 6=FLASH_LITE

# MODE_CATEGORY enum (_.dF):

#   1=FAST, 2=THINKING, 3=PRO, 4=AUTO, 5=FAST_DYNAMIC_THINKING,

#   6=FLASH_LITE, 7=FLASH_PLUS, 8=ULTRA (4 Argon)

# THINKING_LEVEL enum in X-Goog-Ext-525001261-Jspb slot 15 (_.Fod):

#   1=STANDARD (Low), 4=MEDIUM (Medium), 2=EXTENDED (High), 3=DEEP_THINK

REASONING_EFFORT_MAP = {

    "minimal": (4, 1),

    "low": (4, 1),

    "medium": (2, 4),

    "high": (0, 2),

    "xhigh": (0, 2),

    "max": (0, 2),

}

THINK_TO_VARIANT = {0: 2, 2: 4, 4: 1}

MODELS = {

    "gemini-4-neon": {

        "mode": 8, "think": 2, "variant": 4, "ticket": "95a4c0abcba24364", "levels": True,

        "desc": "Gemini 4 Neon (Balanced frontier reasoning & cost-efficient agentic engineering)",

    },

    "gemini-4-carbon": {

        "mode": 8, "think": 0, "variant": 2, "ticket": "95a4c0abcba24364", "levels": True,

        "desc": "Gemini 4 Carbon (Premier frontier model for deep reasoning, architectural judgment, and complex software)",

    },

    "gemini-4-hydrogen": {

        "mode": 8, "think": 2, "variant": 4, "ticket": "95a4c0abcba24364", "levels": True,

        "desc": "Gemini 4 Hydrogen (Ultra-fast frontier model adapted from Carbon, optimized for everyday agentic workflows)",

    },

    "gemini-4-argon": {

        "mode": 8, "think": 2, "variant": 4, "ticket": "95a4c0abcba24364", "levels": True,

        "desc": "Gemini 4 Argon (Ultra web routing, medium thinking default)",

    },

    "gemini-3.8-flash": {

        "mode": 1, "think": 4, "variant": 1, "ticket": "56fdd199312815e2",

        "desc": "Fast all-around model (Flash family; serves 3.6/3.8 Flash per account)",

    },

    "gemini-3.8-flash-thinking": {

        "mode": 2, "think": 0, "variant": 2, "ticket": "56fdd199312815e2",

        "desc": "Gemini 3.8 Flash with deep thinking (~20k chars)",

    },

    "gemini-3.8-flash-thinking-lite": {

        "mode": 5, "think": 0, "variant": 1, "ticket": "56fdd199312815e2",

        "desc": "Gemini 3.8 Flash with adaptive thinking depth",

    },

    "gemini-3.7-flash": {

        "mode": 1, "think": 4,

        "desc": "Latest all-around model (Gemini 3.7 Flash)",

    },

    "gemini-3.6-flash": {

        "mode": 1, "think": 4,

        "desc": "All-around model (Gemini 3.6 Flash)",

    },

    "gemini-3.5-flash": {

        "mode": 1, "think": 4,

        "desc": "Alias for gemini-3.6-flash (backend upgraded)",

    },

    "gemini-3.5-flash-thinking": {

        "mode": 2, "think": 0,

        "desc": "Deep thinking mode, longest output (~20k chars)",

    },

    "gemini-3.1-pro": {

        "mode": 3, "think": 4, "variant": 1, "ticket": "e6fa609c3fa255c0", "levels": True,

        "desc": "Pro model (requires cookie for real routing)",

    },

    "gemini-3.1-pro-enhanced": {

        "mode": 3, "think": 4, "extra": {31: 2, 80: 3},

        "desc": "Pro with enhanced output (experimental)",

    },

    "gemini-auto": {

        "mode": 4, "think": 4,

        "desc": "Auto model selection",

    },

    "gemini-3.5-flash-thinking-lite": {

        "mode": 5, "think": 0,

        "desc": "Dynamic thinking with adaptive depth",

    },

    "gemini-flash-lite": {

        "mode": 6, "think": 4, "variant": 1, "ticket": "8c46e95b1a07cecc",

        "desc": "Lightweight fast model",

    },

}

for _base in ("gemini-4-neon", "gemini-4-carbon", "gemini-4-argon", "gemini-4-hydrogen", "gemini-3.1-pro"):

    for _lvl, (_think, _var) in (("low", (4, 1)), ("medium", (2, 4)), ("high", (0, 2))):

        MODELS[f"{_base}-{_lvl}"] = {

            **MODELS[_base],

            "think": _think,

            "variant": _var,

            "levels": False,

            "desc": f"{MODELS[_base]['desc']} ({_lvl} thinking)",

        }

# Client-facing aliases (OpenCode / OpenAI-compatible) -> canonical MODELS keys.

MODEL_ALIASES = {

    # Gemini 4 Shortcuts
    "gemini-neon": "gemini-4-neon",
    "neon": "gemini-4-neon",
    "gemini-carbon": "gemini-4-carbon",
    "carbon": "gemini-4-carbon",
    "gemini-hydrogen": "gemini-4-hydrogen",
    "hydrogen": "gemini-4-hydrogen",
    "gemini-argon": "gemini-4-argon",
    "argon": "gemini-4-argon",
    "gemini-4": "gemini-4-argon",
    "gemini-4-ultra": "gemini-4-carbon",

    # Standard Google Gemini API aliases (2.5, 2.0, 1.5, Exp)
    "gemini-2.5-pro": "gemini-4-carbon",
    "gemini-2.5-flash": "gemini-4-hydrogen",
    "gemini-2.0-flash": "gemini-3.8-flash",
    "gemini-2.0-flash-exp": "gemini-3.8-flash",
    "gemini-2.0-flash-thinking-exp": "gemini-3.8-flash-thinking",
    "gemini-2.0-pro-exp": "gemini-4-argon",
    "gemini-1.5-pro": "gemini-3.1-pro",
    "gemini-1.5-flash": "gemini-3.8-flash",
    "gemini-exp-1206": "gemini-4-argon",

    # Frontier Reasoning & OpenAI/Claude aliases
    "o1": "gemini-4-carbon",
    "o3-mini": "gemini-4-hydrogen",
    "claude-3-5-haiku": "gemini-3.8-flash",

    "gemini-pro": "gemini-3.1-pro",

    "gemini-local-pro": "gemini-3.1-pro",

    "gemini-local-flash": "gemini-3.8-flash",

    "gemini-local-38": "gemini-3.8-flash",

    "gemini-3-8-flash": "gemini-3.8-flash",

    "gemini-local-thinking": "gemini-3.5-flash-thinking",
    "claude-3-5-sonnet": "gemini-4-argon",
    "claude-3-5-sonnet-20241022": "gemini-4-argon",
    "claude-3-7-sonnet": "gemini-4-argon",
    "gpt-4o": "gemini-4-argon",
    "gpt-4o-mini": "gemini-3.8-flash",

}

def build_model_ticket(cfg: dict, model_name: str = None, variant_override: int = None, model_tickets: dict = None) -> Optional[str]:

    """Build the X-Goog-Ext-525001261-Jspb header value for StreamGenerate."""

    tickets = model_tickets if model_tickets is not None else (CONFIG.get("model_tickets") or {})

    base_name = re.sub(r"-(low|medium|high)$", "", model_name or "")

    ticket = tickets.get(model_name) or tickets.get(base_name) or cfg.get("ticket")

    if not ticket:

        return None

    variant = variant_override if variant_override is not None else cfg.get("variant", 1)

    arr = [

        1, None, None, None, ticket, None, None, 0,

        [4, 5, 6, 8, 4, 5, 6, 8],

        None, None, 2, None, None,

        cfg["mode"], variant, str(uuid.uuid4()),

    ]

    return json.dumps(arr, separators=(",", ":"))

def _extract_reasoning_effort(req: dict) -> Optional[str]:

    if not isinstance(req, dict):

        return None

    effort = req.get("reasoning_effort")

    if not effort and isinstance(req.get("reasoning"), dict):

        effort = req["reasoning"].get("effort")

    if not effort and isinstance(req.get("thinkingConfig"), dict):

        effort = req["thinkingConfig"].get("thinkingLevel")

    if not effort and isinstance(req.get("generationConfig"), dict):

        gen_cfg = req["generationConfig"]

        if isinstance(gen_cfg.get("thinkingConfig"), dict):

            effort = gen_cfg["thinkingConfig"].get("thinkingLevel")

    return effort

def _ticket_timeout() -> int:

    return max(5, int(CONFIG.get("ticket_timeout_sec", 25)))

def _strip_ticket(extra_fields: dict) -> dict:

    if not extra_fields:

        return {}

    res = dict(extra_fields)

    res.pop("_ticket", None)

    return res

def _is_canned_error(text: str) -> bool:

    if not text:

        return False

    lower = text.lower()

    return "i can't help with that" in lower or "i cannot help with that" in lower

def _normalize_requested_model(model_name: str) -> str:

    """Strip provider prefixes (e.g. openai/gemini-pro → gemini-pro)."""

    name = (model_name or "").strip()

    if "/" in name:

        name = name.rsplit("/", 1)[-1]

    return name

def public_models():

    """Yield (id, cfg) for /v1/models, including aliases not already in MODELS."""

    for name, cfg in MODELS.items():

        yield name, cfg

    for alias, target in MODEL_ALIASES.items():

        if alias in MODELS:

            continue

        target_cfg = MODELS.get(target)

        if not target_cfg:

            continue

        yield alias, {

            **target_cfg,

            "desc": f"Alias for {target} ({target_cfg.get('desc', '')})".strip(),

        }

# ─── Utilities ───────────────────────────────────────────────────────────────

def log(msg: str):

    if CONFIG["log_requests"]:

        sys.stderr.write(f"[{time.strftime('%H:%M:%S')}] {msg}\n")

        sys.stderr.flush()

def load_cookie() -> tuple:

    """Load cookie from file. Returns (cookie_str, sapisid)."""

    cookie_file = CONFIG.get("cookie_file")

    if not cookie_file:

        return "", None

    if not os.path.exists(cookie_file):

        return "", None

    try:

        with open(cookie_file, "r") as f:

            content = f.read().strip()

        if content.startswith("{"):

            data = json.loads(content)

            cookie_str = data.get("cookie", "")

            sapisid = data.get("sapisid", "")

        else:

            cookie_str = content

            pairs = dict(p.split("=", 1) for p in cookie_str.split("; ") if "=" in p)

            sapisid = pairs.get("SAPISID", "")

        return cookie_str, sapisid if sapisid else None

    except Exception as e:

        log(f"Cookie load error: {e}")

        return "", None

def make_sapisidhash(sapisid: str) -> str:

    ts = int(time.time())

    h = hashlib.sha1(f"{ts} {sapisid} https://gemini.google.com".encode()).hexdigest()

    return f"SAPISIDHASH {ts}_{h}"

def account_prefix() -> str:

    """Return the Gemini account path prefix for non-default Google accounts."""

    auth_user = CONFIG.get("auth_user")

    if auth_user is None or auth_user == "":

        return ""

    return f"/u/{auth_user}"

def apply_chat_persistence_flags(inner: list) -> None:

    """Apply Gemini Web persistence flags to an outgoing request payload."""

    if CONFIG.get("temporary_chats", False):

        inner[41] = [1]

        inner[45] = 1

    else:

        inner[41] = [2]

def fetch_latest_bl() -> Optional[str]:

    """Fetch the latest gemini_bl from gemini.google.com page."""

    try:

        req = urllib.request.Request(

            "https://gemini.google.com/app",

            headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"})

        ctx = ssl.create_default_context()

        proxy = CONFIG.get("proxy")

        if proxy:

            opener = urllib.request.build_opener(

                urllib.request.ProxyHandler({"http": proxy, "https": proxy}),

                urllib.request.HTTPSHandler(context=ctx))

            resp = opener.open(req, timeout=15)

        else:

            resp = urllib.request.urlopen(req, context=ctx, timeout=15)

        html = resp.read().decode("utf-8", errors="replace")

        m = re.search(r'(boq_(?:gemini-web-uiserver|assistant-bard-web-server)_\d+\.\d+_p\d+)', html)

        if m:

            return m.group(1)

    except Exception as e:

        log(f"BL auto-update fetch failed: {e}")

    return None

def update_bl_if_needed() -> bool:

    """Attempt to fetch and update gemini_bl. Returns True if updated."""

    new_bl = fetch_latest_bl()

    if new_bl and new_bl != CONFIG["gemini_bl"]:

        log(f"BL auto-updated: {CONFIG['gemini_bl']} -> {new_bl}")

        CONFIG["gemini_bl"] = new_bl

        return True

    return False

def upload_images(images: list) -> list:

    """Upload parsed OpenAI image parts and return Gemini file references."""

    if not images:

        return None

    from gemini_web2api.multimodal import detect_image_mime, fetch_image_bytes, upload_image

    file_refs = []

    for item in images:

        if not (isinstance(item, tuple) and len(item) == 2):

            continue

        data, mime = item

        if isinstance(data, str):

            data = fetch_image_bytes(data)

            mime = mime or "image/png"

        if not data:

            raise RuntimeError("image fetch failed")

        mime = detect_image_mime(data, mime or "image/png")

        try:

            file_refs.append(upload_image(data, "image.png", mime or "image/png"))

        except Exception as e:

            raise RuntimeError(f"image upload failed: {e}") from e

    return file_refs if file_refs else None

# ─── Gemini Protocol ─────────────────────────────────────────────────────────

def gemini_stream_generate(prompt: str, model_id: int, think_mode: int, file_refs: list = None, extra_fields: dict = None) -> str:

    """Send prompt to Gemini StreamGenerate with retry."""

    inner = [None] * 102

    if file_refs:

        refs = [[None, None, ref] for ref in file_refs]

        inner[0] = [prompt, 0, None, refs, None, None, 0]

    else:

        inner[0] = [prompt, 0, None, None, None, None, 0]

    inner[1] = ["en"]

    inner[2] = ["", "", "", None, None, None, None, None, None, ""]

    inner[6] = [0]

    inner[7] = 1

    inner[10] = 1

    inner[11] = 0

    inner[17] = [[think_mode]]

    inner[18] = 0

    inner[27] = 1

    inner[30] = [4]

    apply_chat_persistence_flags(inner)

    inner[53] = 0

    inner[59] = str(uuid.uuid4())

    inner[61] = []

    inner[68] = 1

    inner[79] = model_id

    if extra_fields:

        for k, v in extra_fields.items():

            if isinstance(k, int):

                inner[k] = v

    outer = [None, json.dumps(inner)]

    params = {"f.req": json.dumps(outer)}

    if CONFIG.get("xsrf_token"):

        params["at"] = CONFIG["xsrf_token"]

    body = urllib.parse.urlencode(params).encode()

    reqid = int(time.time()) % 1000000

    prefix = account_prefix()

    url = (

        f"https://gemini.google.com{prefix}/_/BardChatUi/data/"

        "assistant.lamda.BardFrontendService/StreamGenerate"

        f"?bl={CONFIG['gemini_bl']}&hl=en&_reqid={reqid}&rt=c"

    )

    headers = {

        "Content-Type": "application/x-www-form-urlencoded",

        "Origin": "https://gemini.google.com",

        "Referer": f"https://gemini.google.com{prefix}/app",

        "X-Same-Domain": "1",

        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",

    }

    if prefix:

        headers["X-Goog-AuthUser"] = str(CONFIG["auth_user"])

    cookie_str, sapisid = load_cookie()

    if cookie_str:

        headers["Cookie"] = cookie_str

    if sapisid:

        headers["Authorization"] = make_sapisidhash(sapisid)

    last_err = None

    for attempt in range(CONFIG["retry_attempts"]):

        try:

            req = urllib.request.Request(url, data=body, headers=headers, method="POST")

            ctx = ssl.create_default_context()

            proxy = CONFIG.get("proxy")

            if proxy:

                opener = urllib.request.build_opener(

                    urllib.request.ProxyHandler({"http": proxy, "https": proxy}),

                    urllib.request.HTTPSHandler(context=ctx)

                )

                resp = opener.open(req, timeout=CONFIG["request_timeout_sec"])

            else:

                resp = urllib.request.urlopen(req, context=ctx, timeout=CONFIG["request_timeout_sec"])

            return resp.read().decode("utf-8", errors="replace")

        except urllib.error.HTTPError as e:

            if e.code == 405 and update_bl_if_needed():

                reqid = int(time.time()) % 1000000

                url = (

                    f"https://gemini.google.com{prefix}/_/BardChatUi/data/"

                    "assistant.lamda.BardFrontendService/StreamGenerate"

                    f"?bl={CONFIG['gemini_bl']}&hl=en&_reqid={reqid}&rt=c"

                )

                log("Retrying with updated BL...")

                last_err = e

                continue

            last_err = e

            if attempt < CONFIG["retry_attempts"] - 1:

                log(f"Retry {attempt+1}/{CONFIG['retry_attempts']}: {e}")

                time.sleep(CONFIG["retry_delay_sec"])

        except Exception as e:

            last_err = e

            if attempt < CONFIG["retry_attempts"] - 1:

                log(f"Retry {attempt+1}/{CONFIG['retry_attempts']}: {e}")

                time.sleep(CONFIG["retry_delay_sec"])

    raise last_err

def gemini_stream_generate_iter(prompt: str, model_id: int, think_mode: int, file_refs: list = None, extra_fields: dict = None):

    """Send prompt and yield incremental text deltas using httpx streaming."""

    inner = [None] * 80

    if file_refs:

        refs = [[None, None, ref] for ref in file_refs]

        inner[0] = [prompt, 0, None, refs, None, None, 0]

    else:

        inner[0] = [prompt, 0, None, None, None, None, 0]

    inner[1] = ["en"]

    inner[2] = ["", "", "", None, None, None, None, None, None, ""]

    inner[6] = [0]

    inner[7] = 1

    inner[10] = 1

    inner[11] = 0

    inner[17] = [[think_mode]]

    inner[18] = 0

    inner[27] = 1

    inner[30] = [4]

    apply_chat_persistence_flags(inner)

    inner[53] = 0

    inner[59] = str(uuid.uuid4())

    inner[61] = []

    inner[68] = 1

    inner[79] = model_id

    outer = [None, json.dumps(inner)]

    params = {"f.req": json.dumps(outer)}

    if CONFIG.get("xsrf_token"):

        params["at"] = CONFIG["xsrf_token"]

    body = urllib.parse.urlencode(params)

    reqid = int(time.time()) % 1000000

    prefix = account_prefix()

    url = (

        f"https://gemini.google.com{prefix}/_/BardChatUi/data/"

        "assistant.lamda.BardFrontendService/StreamGenerate"

        f"?bl={CONFIG['gemini_bl']}&hl=en&_reqid={reqid}&rt=c"

    )

    headers = {

        "Content-Type": "application/x-www-form-urlencoded",

        "Origin": "https://gemini.google.com",

        "Referer": f"https://gemini.google.com{prefix}/app",

        "X-Same-Domain": "1",

        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",

    }

    if prefix:

        headers["X-Goog-AuthUser"] = str(CONFIG["auth_user"])

    cookie_str, sapisid = load_cookie()

    if cookie_str:

        headers["Cookie"] = cookie_str

    if sapisid:

        headers["Authorization"] = make_sapisidhash(sapisid)

    proxy = CONFIG.get("proxy")

    if not HAS_HTTPX:

        # Fallback: non-streaming with urllib

        raw = gemini_stream_generate(prompt, model_id, think_mode, file_refs)

        text = extract_response_text(raw)

        if text:

            yield text

        return

    prev_text = ""

    transport = httpx.HTTPTransport(proxy=proxy) if proxy else None

    with httpx.Client(transport=transport, timeout=CONFIG["request_timeout_sec"], verify=True) as client:

        try:

            with client.stream("POST", url, content=body, headers=headers) as resp:

                resp.raise_for_status()

                buf = ""

                for chunk in resp.iter_text():

                    buf += chunk

                    if "BardErrorInfo" in buf:

                        import re as _re

                        m = _re.search(r'BardErrorInfo\s*\[(\d+)\]', buf)

                        if m:

                            raise RuntimeError(f"Gemini upstream rejected request: BardErrorInfo [{m.group(1)}]")

                    while "\n" in buf:

                        line, buf = buf.split("\n", 1)

                        if '"wrb.fr"' not in line or len(line) < 200:

                            continue

                        try:

                            arr = json.loads(line)

                            inner_str = arr[0][2]

                            if not inner_str or len(inner_str) < 50:

                                continue

                            inner2 = json.loads(inner_str)

                            if isinstance(inner2, list) and len(inner2) > 4 and inner2[4]:

                                for part in inner2[4]:

                                    if isinstance(part, list) and len(part) > 1 and part[1] and isinstance(part[1], list):

                                        for t in part[1]:

                                            if isinstance(t, str) and len(t) > len(prev_text):

                                                delta = t[len(prev_text):]

                                                delta = clean_gemini_text(delta, strip=False)

                                                if delta:

                                                    yield delta

                                                prev_text = t

                        except (json.JSONDecodeError, IndexError, TypeError):

                            pass

        except Exception as e:

            if HAS_HTTPX and hasattr(e, 'response') and getattr(e.response, 'status_code', 0) == 405:

                if update_bl_if_needed():

                    log("BL updated, falling back to non-streaming for this request")

                    raw = gemini_stream_generate(prompt, model_id, think_mode, file_refs)

                    text = extract_response_text(raw)

                    if text:

                        yield text

                    return

            raise

def clean_gemini_text(text: str, strip: bool = True) -> str:

    """Remove internal code execution artifacts."""

    text = re.sub(

        r'```(?:python|javascript|text)\?code_(?:reference|stdout)&code_event_index=\d+\n.*?```\n?',

        '', text, flags=re.DOTALL

    )

    return text.strip() if strip else text

def extract_response_text(raw: str) -> str:

    """Parse StreamGenerate response to extract final text."""

    import re as _re

    bard_err = _re.search(r'BardErrorInfo\s*\[(\d+)\]', raw)

    if bard_err:

        raise RuntimeError(f"Gemini upstream rejected request: BardErrorInfo [{bard_err.group(1)}]")

    texts = []

    for line in raw.split("\n"):

        if '"wrb.fr"' not in line or len(line) < 200:

            continue

        try:

            arr = json.loads(line)

            inner_str = arr[0][2]

            if not inner_str or len(inner_str) < 50:

                continue

            inner = json.loads(inner_str)

            if isinstance(inner, list) and len(inner) > 4 and inner[4]:

                for part in inner[4]:

                    if isinstance(part, list) and len(part) > 1 and part[1]:

                        if isinstance(part[1], list):

                            for t in part[1]:

                                if isinstance(t, str) and len(t) > 0:

                                    texts.append(t)

        except (json.JSONDecodeError, IndexError, TypeError):

            pass

    text = ""

    for t in reversed(texts):

        if t.strip():

            text = t

            break

    return clean_gemini_text(text)

# ─── OpenAI Format Helpers ───────────────────────────────────────────────────

PROMPT_MAX_BYTES = 300000

def _clean_schema(schema: dict) -> dict:

    """Strip verbose metadata from schemas to keep prompts compact."""

    if not isinstance(schema, dict):

        return schema

    cleaned = {}

    for k, v in schema.items():

        if k in ("$schema", "title", "additionalProperties", "x-default", "definitions", "$defs"):

            continue

        if isinstance(v, dict):

            cleaned[k] = _clean_schema(v)

        elif isinstance(v, list):

            cleaned[k] = [_clean_schema(i) if isinstance(i, dict) else i for i in v]

        else:

            cleaned[k] = v

    return cleaned

def decode_data_url(url: str):

    match = re.match(r"^data:([^;,]+)?(;base64)?,(.*)$", url, re.DOTALL)

    if not match:

        return None

    mime = match.group(1) or "image/png"

    is_base64 = bool(match.group(2))

    data = match.group(3)

    try:

        if is_base64:

            return base64.b64decode(data, validate=True), mime

        return urllib.parse.unquote_to_bytes(data), mime

    except (ValueError, TypeError, binascii.Error):

        return None

def image_from_url(url: str, mime: str = None):

    if not isinstance(url, str) or not url:

        return None

    if url.startswith("data:"):

        return decode_data_url(url)

    return url, mime or "image/png"

def image_from_part(part: dict):

    part_type = part.get("type")

    if part_type == "image_url":

        image_url = part.get("image_url", {})

        if isinstance(image_url, dict):

            return image_from_url(image_url.get("url"), image_url.get("mime_type"))

        return image_from_url(image_url)

    if part_type in ("input_image", "image"):

        image_url = part.get("image_url") or part.get("url")

        if isinstance(image_url, dict):

            return image_from_url(image_url.get("url"), image_url.get("mime_type"))

        if image_url:

            return image_from_url(image_url, part.get("mime_type"))

        image_data = part.get("data") or part.get("base64")

        if isinstance(image_data, str):

            mime = part.get("mime_type") or part.get("media_type") or "image/png"

            if image_data.startswith("data:"):

                return decode_data_url(image_data)

            try:

                return base64.b64decode(image_data, validate=True), mime

            except (ValueError, TypeError, binascii.Error):

                return None

    return None

def messages_to_prompt(messages: list, tools: list = None, tool_choice=None) -> tuple:

    """Convert OpenAI messages to (prompt_str, images_list)."""

    parts = []

    images = []

    if tools and tool_choice != "none":

        # Enforce maximum 128 tools per OpenAI spec

        valid_tools = tools[:128]

        tool_defs = []

        for tool in valid_tools:

            fn = tool.get("function", tool) if tool.get("type") == "function" else tool

            tool_defs.append({

                "name": fn.get("name", tool.get("name", "")),

                "description": fn.get("description", tool.get("description", "")),

                "parameters": _clean_schema(fn.get("parameters", {})),

            })

        if tool_defs:

            # Compact serialization without whitespace bloat

            tools_json = json.dumps(tool_defs, separators=(',', ':'), ensure_ascii=False)

            if len(tools_json) > PROMPT_MAX_BYTES // 2:

                # If still large, compress descriptions while strictly preserving parameter keys & required fields

                compact_defs = []

                for t in tool_defs:

                    props = t.get("parameters", {}).get("properties", {})

                    simplified_props = {}

                    for p_name, p_val in props.items():

                        simplified_props[p_name] = {

                            "type": p_val.get("type", "string"),

                            "description": (p_val.get("description", "")[:50] if p_val.get("description") else "")

                        }

                    compact_defs.append({

                        "name": t["name"],

                        "description": (t["description"][:80] if t["description"] else ""),

                        "parameters": {

                            "type": "object",

                            "properties": simplified_props,

                            "required": t.get("parameters", {}).get("required", [])

                        }

                    })

                tools_json = json.dumps(compact_defs, separators=(',', ':'), ensure_ascii=False)

                log(f"Tools block compressed ({len(tool_defs)} tools, parameters preserved)")

            choice_hint = ""
            if tool_choice == "required":
                choice_hint = "\nYou MUST call at least one tool from the list above."
            elif isinstance(tool_choice, dict) and tool_choice.get("type") == "function":
                forced_name = (tool_choice.get("function") or {}).get("name")
                if forced_name:
                    choice_hint = f"\nYou MUST call the tool '{forced_name}'."

            parts.append(

                "[System instruction]: You have access to tools and MCP functions.\n"

                "When you need to execute one or more tools, respond ONLY with one or more tool_call blocks in this exact format:\n"

                "```tool_call\n"

                '{"name": "tool_name", "arguments": {"param1": "value1"}}\n'

                "```\n"

                f"Available tools:\n{tools_json}{choice_hint}"

            )

    else:
        parts.append(
            "[System instruction]: You are an expert AI design and web development engine.\n"
            "- CRITICAL RULE: Never attempt to invoke or mention Google Workspace, Google Ads, or any Google extensions/apps. Never say 'I need your permission to turn on the ... app'. Always write the code and text directly.\n"
            "- When asked to build, design, or write code for web pages, components, dashboards, prototypes, apps, or UI, always package the complete, self-contained runnable code inside an <artifact> container so the host preview environment can render it live:\n"
            '<artifact identifier="main-app" type="text/html" title="Interactive Preview">\n'
            "<!DOCTYPE html>\n"
            "<html lang=\"en\">\n"
            "<head>\n"
            '  <meta charset="utf-8">\n'
            '  <meta name="viewport" content="width=device-width, initial-scale=1.0">\n'
            '  <script src="https://cdn.tailwindcss.com"></script>\n'
            '  <script src="https://unpkg.com/lucide@latest"></script>\n'
            "  <style>/* custom CSS overrides */</style>\n"
            "</head>\n"
            "<body class=\"bg-slate-50 text-slate-900 min-h-screen\">\n"
            "  <!-- Complete polished UI content with Tailwind classes -->\n"
            "  <script>\n"
            "    lucide.createIcons();\n"
            "    /* complete interactive JavaScript logic */\n"
            "  </script>\n"
            "</body>\n"
            "</html>\n"
            "</artifact>\n"
            "Do NOT wrap the <artifact> tag in markdown code blocks. Ensure all styles and scripts are fully included so the preview renders immediately with production-grade aesthetics. For general non-coding conversational questions, answer normally."
        )

    tool_id_to_name = {}

    for msg in messages:

        role = msg.get("role", "user")

        content = msg.get("content", "")

        if isinstance(content, list):

            text_parts = []

            for c in content:

                if c.get("type") in ("text", "input_text", "output_text"):

                    text_parts.append(c.get("text", ""))

                else:

                    image = image_from_part(c)

                    if image:

                        images.append(image)

                        text_parts.append("[Image attached]")

            content = " ".join(text_parts)

        if role == "system" or role == "developer":

            parts.append(f"[System instruction]: {content}")

        elif role == "assistant":

            if msg.get("tool_calls"):

                tc_strs = []

                for tc in msg["tool_calls"]:

                    fn = tc.get("function", {})

                    tc_id = tc.get("id")
                    if tc_id and fn.get("name"):
                        tool_id_to_name[tc_id] = fn["name"]

                    tc_strs.append(

                        f'```tool_call\n{{"name": "{fn.get("name")}", '

                        f'"arguments": {fn.get("arguments", "{}")}}}\n```'

                    )

                parts.append(f"[Assistant]: {content or ''}\n" + "\n".join(tc_strs))

            else:

                parts.append(f"[Assistant]: {content}")

        elif role == "tool":

            tool_name = msg.get("name") or tool_id_to_name.get(msg.get("tool_call_id"), "")
            parts.append(f"[Tool result for {tool_name}]: {content}")

        else:

            parts.append(content if content else "")

    return "\n\n".join(p for p in parts if p), images

def google_contents_to_prompt(req: dict) -> tuple:

    """Convert Google API contents to (prompt_str, images_list)."""

    parts = []

    images = []

    sys_inst = req.get("systemInstruction")

    if sys_inst:

        sys_text = " ".join(

            part.get("text", "") for part in sys_inst.get("parts", []) if part.get("text")

        )

        if sys_text:

            parts.append(f"[System instruction]: {sys_text}")

    for content in req.get("contents", []):

        role = content.get("role", "user")

        text_parts = []

        for part in content.get("parts", []):

            if part.get("text"):

                text_parts.append(part["text"])

            elif part.get("inlineData"):

                data = part["inlineData"]

                try:

                    images.append((

                        base64.b64decode(data["data"], validate=True),

                        data.get("mimeType", "image/png"),

                    ))

                    text_parts.append("[Image attached]")

                except (KeyError, ValueError, TypeError, binascii.Error):

                    pass

        text = " ".join(text_parts)

        if role == "model":

            parts.append(f"[Assistant]: {text}")

        else:

            parts.append(text)

    return "\n\n".join(part for part in parts if part), images

def _normalize_single_tool_dict(data: dict, valid_tool_names: set = None) -> dict:

    if not isinstance(data, dict):

        return None

    name = data.get("name") or data.get("function")

    if isinstance(name, dict):

        # OpenAI-style {"type": "function", "function": {"name": ..., "arguments": ...}}
        return _normalize_single_tool_dict(name, valid_tool_names)

    args = data.get("arguments")

    if args is None:

        args = data.get("parameters", {})

    if not name:

        if "tool_call" in data and isinstance(data["tool_call"], dict):

            return _normalize_single_tool_dict(data["tool_call"], valid_tool_names)

        if "function_call" in data and isinstance(data["function_call"], dict):

            return _normalize_single_tool_dict(data["function_call"], valid_tool_names)

        return None

    raw_name = str(name)
    clean_name = re.sub(r'[^A-Za-z0-9_-]', '_', raw_name)[:64] or "tool_call"
    if valid_tool_names and raw_name not in valid_tool_names and clean_name not in valid_tool_names:
        return None

    # Handle argument formatting: ensure it is always a valid JSON object string

    if isinstance(args, dict):

        args_str = json.dumps(args, ensure_ascii=False)

    elif isinstance(args, str):

        args_trimmed = args.strip()

        if args_trimmed.startswith("{") and args_trimmed.endswith("}"):

            try:

                # Validate JSON

                json.loads(args_trimmed)

                args_str = args_trimmed

            except Exception:

                args_str = "{}"

        elif args_trimmed:

            # If model passed raw string argument like "csc scholarship", wrap it intelligently

            str_name = str(name).lower()

            if "search" in str_name or "find" in str_name or "query" in str_name:

                args_str = json.dumps({"query": args_trimmed}, ensure_ascii=False)

            elif "exec" in str_name or "bash" in str_name or "terminal" in str_name or "cmd" in str_name:

                args_str = json.dumps({"command": args_trimmed}, ensure_ascii=False)

            elif "file" in str_name:

                args_str = json.dumps({"path": args_trimmed}, ensure_ascii=False)

            else:

                args_str = json.dumps({"input": args_trimmed}, ensure_ascii=False)

        else:

            args_str = "{}"

    else:

        args_str = "{}"

    # Sanitize tool name strictly for OpenMausBot / OpenAI regex: /^[A-Za-z0-9_-]{1,64}$/
    clean_name = re.sub(r'[^A-Za-z0-9_-]', '_', str(name))[:64]
    if not clean_name:
        clean_name = "tool_call"

    return {
        "id": f"call_{uuid.uuid4().hex[:16]}",
        "type": "function",
        "function": {
            "name": clean_name,
            "arguments": args_str,
        },
    }

def _extract_tool_calls_from_block(raw_text: str, valid_tool_names: set = None) -> list:

    """Decode one or more JSON objects/arrays from a tool_call block."""

    text = raw_text.strip()
    if not text:
        return []

    decoder = json.JSONDecoder()
    results = []

    def _collect(parsed):
        if isinstance(parsed, dict):
            tc = _normalize_single_tool_dict(parsed, valid_tool_names)
            if tc:
                results.append(tc)
        elif isinstance(parsed, list):
            for item in parsed:
                _collect(item)

    idx = 0
    n = len(text)
    while idx < n:
        while idx < n and text[idx] not in "{[":
            idx += 1
        if idx >= n:
            break
        try:
            obj, end = decoder.raw_decode(text, idx)
            _collect(obj)
            idx = end
        except Exception:
            # Try stripping trailing commas once on the remaining slice
            fixed = re.sub(r',\s*([\]}])', r'\1', text[idx:])
            try:
                obj, end = decoder.raw_decode(fixed, 0)
                _collect(obj)
                break
            except Exception:
                idx += 1

    return results

def parse_tool_calls(text: str, valid_tool_names: set = None) -> tuple:

    """Extract tool_call blocks from multiple formats. Returns (clean_text, tool_calls_list)."""

    if not text:

        return "", None

    raw_tool_calls = []

    clean = text

    # Pattern 1: ```tool_call ... ``` or ```tool-call ... ```

    p1 = r'```(?:tool_call|tool-call)\s*\n?(.*?)\n?```'

    for match in re.findall(p1, clean, re.DOTALL):

        raw_tool_calls.extend(_extract_tool_calls_from_block(match, valid_tool_names))

    clean = re.sub(p1, '', clean, flags=re.DOTALL)

    # Pattern 2: <tool_call> ... </tool_call>

    p2 = r'<tool_call>\s*(.*?)\s*</tool_call>'

    for match in re.findall(p2, clean, re.DOTALL):

        raw_tool_calls.extend(_extract_tool_calls_from_block(match, valid_tool_names))

    clean = re.sub(p2, '', clean, flags=re.DOTALL)

    # Pattern 3: ```json ... ``` code blocks containing a valid tool call

    p3 = r'```(?:json)?\s*\n?(.*?)\n?```'

    def _replace_p3(m):
        body = m.group(1)
        if '"name"' in body or '"function"' in body:
            found = _extract_tool_calls_from_block(body, valid_tool_names)
            if found:
                raw_tool_calls.extend(found)
                return ''
        return m.group(0)

    clean = re.sub(p3, _replace_p3, clean, flags=re.DOTALL)

    clean = re.sub(r'```(?:tool_call|tool-call|json)?\s*```', '', clean).strip()

    # Deduplicate tool calls strictly by (function_name, normalized_arguments)

    unique_tool_calls = []

    seen = set()

    for tc in raw_tool_calls:

        fn_name = tc.get("function", {}).get("name", "")

        fn_args = tc.get("function", {}).get("arguments", "{}")

        try:

            norm_args = json.dumps(json.loads(fn_args), sort_keys=True)

        except Exception:

            norm_args = fn_args

        key = (fn_name, norm_args)

        if key not in seen:

            seen.add(key)

            unique_tool_calls.append(tc)

    if unique_tool_calls:

        log(f"[Tool Calls Detected] {len(unique_tool_calls)} unique calls: {[tc['function']['name'] for tc in unique_tool_calls]}")

    return clean, (unique_tool_calls if unique_tool_calls else None)

# ─── HTTP Handler ────────────────────────────────────────────────────────────

class GeminiHandler(BaseHTTPRequestHandler):

    def log_message(self, fmt, *args):

        client_ip = self.client_address[0] if self.client_address else "-"

        log(f"{client_ip} {fmt % args}")

    def send_json(self, data, status=200):

        body = json.dumps(data, ensure_ascii=False).encode()

        self.send_response(status)

        self.send_header("Content-Type", "application/json")

        self.send_header("Access-Control-Allow-Origin", "*")

        self.send_header("Content-Length", str(len(body)))

        self.end_headers()

        self.wfile.write(body)

    def _authorized(self):

        keys = CONFIG.get("api_keys") or []

        if not keys:

            return True

        # Authorization: Bearer <key>

        auth = self.headers.get("Authorization", "")

        if auth.startswith("Bearer ") and auth[7:] in keys:

            return True

        # header keys (OpenAI x-api-key / Google x-goog-api-key)

        for h in ("x-api-key", "x-goog-api-key"):

            if self.headers.get(h, "") in keys:

                return True

        # query param ?key= (Gemini CLI native style)

        if "?" in self.path:

            for pair in self.path.split("?", 1)[1].split("&"):

                if pair.startswith("key=") and pair[4:] in keys:

                    return True

        return False

    def do_OPTIONS(self):

        self.send_response(204)

        self.send_header("Access-Control-Allow-Origin", "*")

        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")

        self.send_header("Access-Control-Allow-Headers", "*")

        self.end_headers()

    def do_GET(self):

        try:

            if self.path.startswith("/v1") and not self._authorized():

                self.send_json({"error": {"message": "invalid api key"}}, 401)

                return

            if self.path == "/v1/models":

                self.send_json({"object": "list", "data": [

                    {"id": n, "object": "model", "created": 1700000000,

                     "owned_by": "google", "description": c["desc"]}

                    for n, c in public_models()

                ]})

            elif self.path.startswith("/v1beta/models"):

                self._handle_google_models_list()

            elif self.path == "/api/version":

                self.send_json({"version": __version__})

            elif self.path == "/":

                self.send_json({"status": "ok", "version": __version__,

                                "models": [n for n, _ in public_models()]})

            else:

                self.send_json({"error": "not found"}, 404)

        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):

            pass

        except Exception as e:

            log(f"GET error: {e}")

    def do_POST(self):

        try:

            if self.path.startswith("/v1") and not self._authorized():

                self.send_json({"error": {"message": "invalid api key"}}, 401)

                return

            body = self._read_request_body()

            if self.path == "/v1/chat/completions":

                self.handle_chat(body)

            elif self.path == "/v1/responses":

                self.handle_responses(body)

            elif ":streamGenerateContent" in self.path:

                self._handle_google_generate(body, stream=True)

            elif ":generateContent" in self.path:

                self._handle_google_generate(body, stream=False)

            else:

                self.send_json({"error": "not found"}, 404)

        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):

            pass

        except Exception as e:

            log(f"POST error: {e}")

            try:

                self.send_json({"error": {"message": str(e)}}, 500)

            except:

                pass

    def _read_request_body(self) -> bytes:

        transfer_encoding = self.headers.get("Transfer-Encoding", "")

        if "chunked" in transfer_encoding.lower():

            chunks = []

            while True:

                size_line = self.rfile.readline()

                if not size_line:

                    break

                size_text = size_line.split(b";", 1)[0].strip()

                try:

                    size = int(size_text, 16)

                except ValueError:

                    raise ValueError("invalid chunked request body")

                if size == 0:

                    while True:

                        trailer = self.rfile.readline()

                        if trailer in (b"\r\n", b"\n", b""):

                            break

                    break

                chunks.append(self.rfile.read(size))

                self.rfile.read(2)

            return b"".join(chunks)

        length = int(self.headers.get("Content-Length", 0))

        return self.rfile.read(length) if length else b""

    def _resolve_model(self, model_name, reasoning_effort=None):

        load_cookie()

        requested = model_name if model_name is not None else CONFIG["default_model"]

        name = _normalize_requested_model(requested)

        think_override = None

        variant_override = None

        if "@think=" in name:

            name, think_str = name.rsplit("@think=", 1)

            try:

                think_override = int(think_str)

            except ValueError:

                return None, None, None, f"Invalid think level: {think_str}", None

        resolved = MODEL_ALIASES.get(name, name)

        log(f"[Model Router] Requested: {requested}")

        log(f"[Model Router] Resolved: {resolved}")

        cfg = MODELS.get(resolved)

        if not cfg:

            return None, None, None, f"Unknown model: {requested}", None

        if think_override is not None:

            if cfg.get("levels") or cfg.get("ticket"):

                variant_override = THINK_TO_VARIANT.get(think_override)

        elif reasoning_effort and cfg.get("levels"):

            effort_key = str(reasoning_effort).strip().lower()

            if effort_key in REASONING_EFFORT_MAP:

                think_override, variant_override = REASONING_EFFORT_MAP[effort_key]

        extra = dict(cfg.get("extra") or {})

        effective_variant = variant_override if variant_override is not None else cfg.get("variant", 1)

        if CONFIG.get("send_model_ticket", True):

            ticket_header = build_model_ticket(cfg, model_name=resolved, variant_override=effective_variant)

            if ticket_header:

                extra["_ticket"] = ticket_header

        return resolved, cfg["mode"], (think_override if think_override is not None else cfg["think"]), None, extra

    def _call_gemini(self, prompt, model_id, think_mode, tools, file_refs=None, extra_fields=None, tool_choice=None):

        raw = gemini_stream_generate(prompt, model_id, think_mode, file_refs, extra_fields)

        text = extract_response_text(raw)

        tool_calls = None

        if tools and text and tool_choice != "none":

            valid_names = set()
            for t in tools:
                fn = t.get("function", t) if isinstance(t, dict) else {}
                tname = fn.get("name") or (t.get("name") if isinstance(t, dict) else None)
                if tname:
                    valid_names.add(tname)
                    valid_names.add(re.sub(r'[^A-Za-z0-9_-]', '_', str(tname))[:64])

            text, tool_calls = parse_tool_calls(text, valid_names or None)

        return text or "", tool_calls

    def handle_chat(self, body: bytes):

        req = json.loads(body)

        model_name, model_id, think_mode, err, extra = self._resolve_model(req.get("model", CONFIG["default_model"]), reasoning_effort=_extract_reasoning_effort(req))

        if err:

            self.send_json({"error": {"message": err}}, 400)

            return

        tools = req.get("tools")
        tool_choice = req.get("tool_choice")

        prompt, images = messages_to_prompt(req.get("messages", []), tools, tool_choice=tool_choice)

        if not prompt.strip():

            msg_count = len(req.get("messages") or [])

            log(f"Empty prompt rejected (messages={msg_count}, tools={bool(tools)})")

            self.send_json({"error": {"message": "empty prompt"}}, 400)

            return

        stream = req.get("stream", False)

        cid = f"chatcmpl-{uuid.uuid4().hex[:12]}"

        try:

            file_refs = upload_images(images)

        except RuntimeError as e:

            self.send_json({"error": {"message": f"upstream error: {e}"}}, 502)

            return

        if stream and (not tools or tool_choice == "none"):

            # True streaming: forward chunks as they arrive

            try:

                self.send_response(200)

                self.send_header("Content-Type", "text/event-stream")

                self.send_header("Cache-Control", "no-cache")

                self.send_header("Access-Control-Allow-Origin", "*")

                self.end_headers()

                first_chunk = {"id": cid, "object": "chat.completion.chunk", "created": int(time.time()),

                               "model": model_name, "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}]}

                self.wfile.write(f"data: {json.dumps(first_chunk)}\n\n".encode())

                for delta_text in gemini_stream_generate_iter(prompt, model_id, think_mode, file_refs, extra):

                    chunk = {"id": cid, "object": "chat.completion.chunk", "created": int(time.time()),

                             "model": model_name, "choices": [{"index": 0, "delta": {"content": delta_text}, "finish_reason": None}]}

                    self.wfile.write(f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n".encode())

                    self.wfile.flush()

                # Final chunk

                chunk = {"id": cid, "object": "chat.completion.chunk", "created": int(time.time()),

                         "model": model_name, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}

                self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())

                self.wfile.write(b"data: [DONE]\n\n")

                self.wfile.flush()

            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):

                pass

            except Exception as e:

                log(f"Stream error: {e}")

            return

        # Non-streaming (or tool calling which needs full response)

        try:

            text, tool_calls = self._call_gemini(prompt, model_id, think_mode, tools, file_refs, extra, tool_choice=tool_choice)

        except Exception as e:

            self.send_json({"error": {"message": f"upstream error: {e}"}}, 502)

            return

        msg = {"role": "assistant", "content": text or None}

        if tool_calls:

            msg["tool_calls"] = tool_calls

        finish = "tool_calls" if tool_calls else "stop"

        if stream:
            # Stream mode: follow OpenAI spec strictly for tool calls with index and 2-step chunks
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Private-Network", "true")
            self.end_headers()

            stream_delta = {"role": "assistant"}
            if text:
                stream_delta["content"] = text

            if tool_calls:
                # OpenAI streaming spec requires 'index' on each delta tool_call
                stream_tool_calls = []
                for idx, tc in enumerate(tool_calls):
                    stream_tool_calls.append({
                        "index": idx,
                        "id": tc.get("id", f"call_{uuid.uuid4().hex[:8]}"),
                        "type": "function",
                        "function": {
                            "name": tc["function"]["name"],
                            "arguments": tc["function"]["arguments"],
                        }
                    })
                stream_delta["tool_calls"] = stream_tool_calls

            # Chunk 1: Send assistant delta (with indexed tool calls)
            chunk1 = {
                "id": cid,
                "object": "chat.completion.chunk",
                "created": int(time.time()),
                "model": model_name,
                "choices": [{"index": 0, "delta": stream_delta, "finish_reason": None}]
            }
            self.wfile.write(f"data: {json.dumps(chunk1, ensure_ascii=False)}\n\n".encode())

            # Chunk 2: Final termination chunk with finish_reason
            chunk2 = {
                "id": cid,
                "object": "chat.completion.chunk",
                "created": int(time.time()),
                "model": model_name,
                "choices": [{"index": 0, "delta": {}, "finish_reason": finish}]
            }
            self.wfile.write(f"data: {json.dumps(chunk2, ensure_ascii=False)}\n\n".encode())
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
        else:

            self.send_json({

                "id": cid, "object": "chat.completion", "created": int(time.time()),

                "model": model_name,

                "choices": [{"index": 0, "message": msg, "finish_reason": finish}],

                "usage": {"prompt_tokens": len(prompt)//4, "completion_tokens": len(text)//4,

                          "total_tokens": (len(prompt)+len(text))//4},

            })

    def handle_responses(self, body: bytes):

        """OpenAI Responses API for Codex CLI compatibility."""

        req = json.loads(body)

        model_name, model_id, think_mode, err, extra = self._resolve_model(req.get("model", CONFIG["default_model"]), reasoning_effort=_extract_reasoning_effort(req))

        if err:

            self.send_json({"error": {"message": err}}, 400)

            return

        input_items = req.get("input", [])

        tools = req.get("tools")

        messages = []

        if req.get("instructions"):

            messages.append({"role": "system", "content": req["instructions"]})

        if isinstance(input_items, str):

            messages.append({"role": "user", "content": input_items})

        elif isinstance(input_items, list):

            for item in input_items:

                if isinstance(item, str):

                    messages.append({"role": "user", "content": item})

                elif isinstance(item, dict):

                    if item.get("type") == "function_call_output":

                        messages.append({"role": "tool", "tool_call_id": item.get("call_id", ""),

                                         "name": item.get("name", ""), "content": item.get("output", "")})

                    elif item.get("type") in ("input_text", "input_image", "image"):

                        messages.append({"role": "user", "content": [item]})

                    elif item.get("role") == "assistant" or (item.get("type") == "message" and item.get("role") == "assistant"):

                        cp = item.get("content", [])

                        text_acc, tc_list = "", []

                        if isinstance(cp, list):

                            for c in cp:

                                if isinstance(c, dict):

                                    if c.get("type") == "output_text": text_acc += c.get("text", "")

                                    elif c.get("type") == "function_call": tc_list.append(c)

                        elif isinstance(cp, str):

                            text_acc = cp

                        m = {"role": "assistant", "content": text_acc or None}

                        if tc_list:

                            m["tool_calls"] = [{"id": tc.get("call_id", f"call_{i}"), "type": "function",

                                                "function": {"name": tc.get("name",""), "arguments": tc.get("arguments","{}")}}

                                               for i, tc in enumerate(tc_list)]

                        messages.append(m)

                    else:

                        role = item.get("role", "user")

                        messages.append({"role": role, "content": item.get("content", "")})

        if tools:

            tools = [{"type": "function", "function": {"name": t["name"], "description": t.get("description", ""), "parameters": t.get("parameters", {})}}

                     if t.get("type") == "function" and "function" not in t else t for t in tools]

        prompt, images = messages_to_prompt(messages, tools)

        if not prompt.strip():

            self.send_json({"error": {"message": "empty input"}}, 400)

            return

        try:

            file_refs = upload_images(images)

            text, tool_calls = self._call_gemini(prompt, model_id, think_mode, tools, file_refs, extra, tool_choice=tool_choice)

        except Exception as e:

            self.send_json({"error": {"message": f"upstream error: {e}"}}, 502)

            return

        rid = f"resp_{uuid.uuid4().hex[:16]}"

        mid = f"msg_{uuid.uuid4().hex[:12]}"

        output = []

        if tool_calls:

            for tc in tool_calls:

                output.append({"type": "function_call", "id": tc["id"], "call_id": tc["id"],

                               "name": tc["function"]["name"], "arguments": tc["function"]["arguments"], "status": "completed"})

        if text or not tool_calls:

            output.append({"type": "message", "id": mid, "role": "assistant", "status": "completed",

                           "content": [{"type": "output_text", "text": text or "", "annotations": []}]})

        if req.get("stream"):

            self.send_response(200)

            self.send_header("Content-Type", "text/event-stream")

            self.send_header("Cache-Control", "no-cache")

            self.send_header("Access-Control-Allow-Origin", "*")

            self.end_headers()

            seq = [0]

            def emit(ev_type, **fields):

                seq[0] += 1

                ev = {"type": ev_type, "sequence_number": seq[0], **fields}

                self.wfile.write(f"event: {ev_type}\ndata: {json.dumps(ev)}\n\n".encode())

            usage = {"input_tokens": len(prompt)//4, "output_tokens": len(text)//4, "total_tokens": (len(prompt)+len(text))//4}

            base_resp = {"id": rid, "object": "response", "created_at": int(time.time()), "model": model_name}

            emit("response.created", response={**base_resp, "status": "in_progress", "output": [], "usage": None})

            emit("response.in_progress", response={**base_resp, "status": "in_progress", "output": [], "usage": None})

            for oi, item in enumerate(output):

                if item["type"] == "function_call":

                    pending = {"type": "function_call", "id": item["id"], "call_id": item["call_id"],

                               "name": item["name"], "arguments": "", "status": "in_progress"}

                    emit("response.output_item.added", output_index=oi, item=pending)

                    emit("response.function_call_arguments.delta", item_id=item["id"], output_index=oi, delta=item["arguments"])

                    emit("response.function_call_arguments.done", item_id=item["id"], output_index=oi, arguments=item["arguments"])

                    emit("response.output_item.done", output_index=oi, item=item)

                elif item["type"] == "message":

                    pending = {"type": "message", "id": item["id"], "role": "assistant", "status": "in_progress", "content": []}

                    emit("response.output_item.added", output_index=oi, item=pending)

                    for ci, cp in enumerate(item["content"]):

                        emit("response.content_part.added", item_id=item["id"], output_index=oi, content_index=ci,

                             part={"type": "output_text", "text": "", "annotations": []})

                        emit("response.output_text.delta", item_id=item["id"], output_index=oi, content_index=ci, delta=cp["text"])

                        emit("response.output_text.done", item_id=item["id"], output_index=oi, content_index=ci, text=cp["text"])

                        emit("response.content_part.done", item_id=item["id"], output_index=oi, content_index=ci, part=cp)

                    emit("response.output_item.done", output_index=oi, item=item)

            emit("response.completed", response={**base_resp, "status": "completed", "output": output, "usage": usage})

            self.wfile.flush()

        else:

            self.send_json({"id": rid, "object": "response", "created_at": int(time.time()), "status": "completed",

                            "model": model_name, "output": output,

                            "usage": {"input_tokens": len(prompt)//4, "output_tokens": len(text)//4, "total_tokens": (len(prompt)+len(text))//4}})

    # ─── Google Native API (Gemini CLI compatible) ────────────────────────────

    def _parse_google_model_from_path(self):

        """Extract model name from /v1beta/models/{model}:method path."""

        m = re.match(r'/v1beta/models/([^:?]+)', self.path)

        if m:

            return m.group(1)

        return None

    def _handle_google_models_list(self):

        """GET /v1beta/models — Google AI format model list."""

        models = []

        for name, cfg in public_models():

            models.append({

                "name": f"models/{name}",

                "displayName": name,

                "description": cfg["desc"],

                "supportedGenerationMethods": ["generateContent", "streamGenerateContent"],

            })

        self.send_json({"models": models})

    def _handle_google_generate(self, body: bytes, stream: bool):

        """Handle Google native generateContent / streamGenerateContent."""

        req = json.loads(body)

        model_name = self._parse_google_model_from_path()

        if not model_name:

            self.send_json({"error": {"message": "model not specified in path"}}, 400)

            return

        model_name, model_id, think_mode, err, extra = self._resolve_model(model_name, reasoning_effort=_extract_reasoning_effort(req))

        if err:

            self.send_json({"error": {"message": err}}, 400)

            return

        prompt, images = google_contents_to_prompt(req)

        if not prompt.strip():

            self.send_json({"error": {"message": "empty content"}}, 400)

            return

        try:

            file_refs = upload_images(images)

            text, _ = self._call_gemini(prompt, model_id, think_mode, None, file_refs)

        except Exception as e:

            self.send_json({"error": {"message": f"upstream error: {e}"}}, 502)

            return

        candidate = {

            "content": {"parts": [{"text": text or ""}], "role": "model"},

            "finishReason": "STOP",

            "index": 0,

        }

        usage = {

            "promptTokenCount": len(prompt) // 4,

            "candidatesTokenCount": len(text) // 4,

            "totalTokenCount": (len(prompt) + len(text)) // 4,

        }

        response_obj = {

            "candidates": [candidate],

            "usageMetadata": usage,

            "modelVersion": model_name,

        }

        if stream:

            self.send_response(200)

            self.send_header("Content-Type", "text/event-stream")

            self.send_header("Cache-Control", "no-cache")

            self.send_header("Access-Control-Allow-Origin", "*")

            self.end_headers()

            self.wfile.write(f"data: {json.dumps(response_obj)}\n\n".encode())

            self.wfile.flush()

        else:

            self.send_json(response_obj)

# ─── Main ────────────────────────────────────────────────────────────────────

def load_config(path: str):

    if path and os.path.exists(path):

        with open(path) as f:

            CONFIG.update(json.load(f))

        log(f"Config loaded: {path}")

def main():

    parser = argparse.ArgumentParser(description="Gemini Web to OpenAI API")

    parser.add_argument("--port", type=int, default=None)

    parser.add_argument("--config", type=str, default=None)

    parser.add_argument("--cookie-file", type=str, default=None, help="Path to cookie file")

    parser.add_argument("--proxy", type=str, default=None, help="HTTP proxy, e.g. http://127.0.0.1:7890")

    parser.add_argument("--version", action="version", version=f"gemini-web2api {__version__}")

    args = parser.parse_args()

    config_path = args.config or os.environ.get("GEMINI_WEB2API_CONFIG")

    if not config_path:

        for p in ["./config.json", os.path.expanduser("~/.config/gemini-web2api/config.json")]:

            if os.path.exists(p):

                config_path = p

                break

    load_config(config_path)

    if args.port:

        CONFIG["port"] = args.port

    if args.cookie_file:

        CONFIG["cookie_file"] = args.cookie_file

    if args.proxy:

        CONFIG["proxy"] = args.proxy

    new_bl = fetch_latest_bl()

    if new_bl:

        CONFIG["gemini_bl"] = new_bl

    class ThreadedServer(ThreadingMixIn, HTTPServer):

        daemon_threads = True

        allow_reuse_address = True

    port = CONFIG["port"]

    server = ThreadedServer((CONFIG["host"], port), GeminiHandler)

    print(f"gemini-web2api v{__version__}")

    print(f"  Listening: http://0.0.0.0:{port}")

    print(f"  Base URL:  http://localhost:{port}/v1")

    print(f"  Models:    {', '.join(n for n, _ in public_models())}")

    print(f"  Cookie:    {'yes (' + CONFIG['cookie_file'] + ')' if CONFIG.get('cookie_file') else 'none (anonymous)'}")

    print(f"  Proxy:     {CONFIG.get('proxy') or 'none (uses system env HTTP_PROXY/HTTPS_PROXY)'}")

    print(f"  Retry:     {CONFIG['retry_attempts']}x / {CONFIG['retry_delay_sec']}s")

    print(f"  BL:        {CONFIG['gemini_bl']}")

    print(f"  Temporary: {'yes' if CONFIG.get('temporary_chats', False) else 'no'}")

    print()

    try:

        server.serve_forever()

    except KeyboardInterrupt:

        print("\nStopped.")

        server.shutdown()

if __name__ == "__main__":

    main()

