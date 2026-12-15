"""Tool calling and multimodal message parsing."""
import json
import re
import uuid
import base64
import binascii
import io
from urllib.parse import unquote_to_bytes

MAX_IMAGE_B64_SIZE = 50000  # ~37KB raw image


def _compress_b64_if_needed(b64: str) -> str:
    """Compress image if base64 is too large for text embedding."""
    if len(b64) <= MAX_IMAGE_B64_SIZE:
        return b64
    try:
        from PIL import Image
        img_data = base64.b64decode(b64)
        img = Image.open(io.BytesIO(img_data))
        max_dim = 256
        ratio = min(max_dim / img.width, max_dim / img.height)
        if ratio < 1:
            img = img.resize((int(img.width * ratio), int(img.height * ratio)), Image.LANCZOS)
        buf = io.BytesIO()
        img.convert("RGB").save(buf, format="JPEG", quality=60)
        compressed = base64.b64encode(buf.getvalue()).decode()
        return compressed
    except Exception:
        return b64[:MAX_IMAGE_B64_SIZE]


def _build_tool_choice_instruction(tool_choice, tool_defs: list) -> str:
    if tool_choice == "none":
        return "\n\nIMPORTANT: Do NOT call any tools. Respond with text only."
    if tool_choice == "required":
        return "\n\nIMPORTANT: You MUST call at least one tool. Do not respond with text only."
    if isinstance(tool_choice, dict):
        fn_name = tool_choice.get("function", {}).get("name", "")
        if fn_name:
            return f'\n\nIMPORTANT: You MUST call the tool "{fn_name}". Do not call other tools.'
    return ""


def _decode_data_url(url: str):
    match = re.match(r"^data:([^;,]+)?(;base64)?,(.*)$", url, re.DOTALL)
    if not match:
        return None
    mime = match.group(1) or "image/png"
    is_base64 = bool(match.group(2))
    data = match.group(3)
    try:
        if is_base64:
            return base64.b64decode(data, validate=True), mime
        return unquote_to_bytes(data), mime
    except (ValueError, TypeError, binascii.Error):
        return None


def _image_from_url(url: str, mime: str = None):
    if not isinstance(url, str) or not url:
        return None
    if url.startswith("data:"):
        return _decode_data_url(url)
    return url, mime or "image/png"


def _image_from_part(part: dict):
    part_type = part.get("type")
    if part_type == "image_url":
        image_url = part.get("image_url", {})
        if isinstance(image_url, dict):
            return _image_from_url(image_url.get("url"), image_url.get("mime_type"))
        return _image_from_url(image_url)
    if part_type in ("input_image", "image"):
        image_url = part.get("image_url") or part.get("url")
        if isinstance(image_url, dict):
            return _image_from_url(image_url.get("url"), image_url.get("mime_type"))
        if image_url:
            return _image_from_url(image_url, part.get("mime_type"))
        image_data = part.get("data") or part.get("base64")
        if isinstance(image_data, str):
            mime = part.get("mime_type") or part.get("media_type") or "image/png"
            if image_data.startswith("data:"):
                return _decode_data_url(image_data)
            try:
                return base64.b64decode(image_data, validate=True), mime
            except (ValueError, TypeError, binascii.Error):
                return None
    return None


def _normalize_arguments_obj(raw_args) -> dict:
    if isinstance(raw_args, dict):
        return raw_args
    if isinstance(raw_args, str):
        s = raw_args.strip()
        if not s:
            return {}
        parsed = _loads_lenient(s)
        if isinstance(parsed, dict):
            return parsed
    return {}


def _loads_lenient(text: str):
    if not text or not text.strip():
        return None
    s = text.strip()
    s = "".join(ch for ch in s if ord(ch) >= 32 or ch in "\t\n\r")
    for candidate in (s, re.sub(r',(\s*[}\]])', r'\1', s)):
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            pass
        try:
            return json.loads(candidate, strict=False)
        except json.JSONDecodeError:
            pass
    return None


def _coerce_tool_call_obj(data) -> list:
    if isinstance(data, list):
        results = []
        for item in data:
            results.extend(_coerce_tool_call_obj(item))
        return results
    if not isinstance(data, dict):
        return []
    name = data.get("name")
    if not isinstance(name, str) or not name.strip():
        fn = data.get("function")
        if isinstance(fn, dict) and isinstance(fn.get("name"), str):
            name = fn["name"]
            raw_args = fn.get("arguments", fn.get("args", {}))
            return [{"name": name.strip(), "args": _normalize_arguments_obj(raw_args)}]
        return []
    has_args_key = any(k in data for k in ("arguments", "args", "parameters", "input"))
    if not has_args_key and set(data.keys()) != {"name"}:
        return []
    raw_args = data.get("arguments", data.get("args", data.get("parameters", data.get("input", {}))))
    return [{"name": name.strip(), "args": _normalize_arguments_obj(raw_args)}]


def _extract_balanced_json_objects(text: str) -> list:
    objects = []
    depth = 0
    start_idx = None
    in_string = False
    escape_next = False
    for i, ch in enumerate(text):
        if escape_next:
            escape_next = False
            continue
        if ch == "\\" and in_string:
            escape_next = True
            continue
        if ch == '"':
            in_string = not in_string
            continue
        if in_string:
            continue
        if ch == "{":
            if depth == 0:
                start_idx = i
            depth += 1
        elif ch == "}" and depth > 0:
            depth -= 1
            if depth == 0 and start_idx is not None:
                objects.append((start_idx, i + 1, text[start_idx:i + 1]))
                start_idx = None
    return objects


def _extract_raw_calls(text: str, valid_tool_names: set = None) -> tuple:
    if not text:
        return "", []

    extracted = []
    working = text
    fence = "`" * 3

    open_fence_re = re.compile(
        r'(?:^|\n)[ \t]*' + fence + r'[ \t]*(tool_call|function_call|json|tool|call)?[ \t]*\r?\n',
        re.IGNORECASE,
    )
    close_fence_re = re.compile(r'\r?\n[ \t]*' + fence + r'[ \t]*(?=\r?\n|$)')
    removals = []
    pos = 0
    while pos < len(working):
        m = open_fence_re.search(working, pos)
        if not m:
            break
        content_start = m.end()
        search_from = content_start
        matched_block = False
        while search_from <= len(working):
            cm = close_fence_re.search(working, search_from)
            if not cm:
                break
            inner = working[content_start:cm.start()]
            parsed = _loads_lenient(inner)
            calls = _coerce_tool_call_obj(parsed) if parsed is not None else []
            if calls and (not valid_tool_names or any(c["name"] in valid_tool_names for c in calls)):
                if valid_tool_names:
                    calls = [c for c in calls if c["name"] in valid_tool_names]
                extracted.extend(calls)
                removals.append((m.start(), cm.end()))
                pos = cm.end()
                matched_block = True
                break
            search_from = cm.end()
        if not matched_block:
            pos = content_start

    if removals:
        chunks = []
        last = 0
        for s, e in removals:
            chunks.append(working[last:s])
            last = e
        chunks.append(working[last:])
        working = "".join(chunks)

    if not extracted:
        prefix_re = re.compile(
            r'(?:^|\n)[ \t]*(?:tool_call|function_call)[ \t*:]*\r?\n?[ \t]*(?=\{)',
            re.IGNORECASE,
        )
        prefix_removals = []
        for pm in prefix_re.finditer(working):
            sub = working[pm.end():]
            spans = _extract_balanced_json_objects(sub)
            if spans and spans[0][0] == 0:
                _, end_rel, json_str = spans[0]
                parsed = _loads_lenient(json_str)
                calls = _coerce_tool_call_obj(parsed) if parsed is not None else []
                if valid_tool_names:
                    calls = [c for c in calls if c["name"] in valid_tool_names]
                if calls:
                    extracted.extend(calls)
                    prefix_removals.append((pm.start(), pm.end() + end_rel))
        if prefix_removals:
            chunks = []
            last = 0
            for s, e in prefix_removals:
                chunks.append(working[last:s])
                last = e
            chunks.append(working[last:])
            working = "".join(chunks)

    if not extracted:
        bare_removals = []
        for s, e, json_str in _extract_balanced_json_objects(working):
            parsed = _loads_lenient(json_str)
            calls = _coerce_tool_call_obj(parsed) if parsed is not None else []
            if valid_tool_names:
                calls = [c for c in calls if c["name"] in valid_tool_names]
            if calls:
                extracted.extend(calls)
                bare_removals.append((s, e))
        if bare_removals:
            chunks = []
            last = 0
            for s, e in bare_removals:
                chunks.append(working[last:s])
                last = e
            chunks.append(working[last:])
            working = "".join(chunks)

    return working.strip(), extracted


def _build_universal_tool_prompt(
    tool_defs: list,
    block_tag: str = "tool_call",
    args_key: str = "arguments",
    constraint: str = "",
) -> str:
    """Build a hardened, injection-safe tool-use instruction block for any agentic client."""
    fence = "`" * 3
    tool_spec = json.dumps(tool_defs, indent=2, ensure_ascii=False)
    return (
        "# Tool Use\n\n"
        "You have access to the following local environment tools to inspect files, run commands, edit code, and complete tasks. "
        "These tools are authorized by the user and execute directly in their workspace when invoked.\n\n"
        "Call format (use this exact fenced JSON format):\n"
        f"{fence}{block_tag}\n"
        f'{{"name": "<tool_name>", "{args_key}": {{<valid_json_arguments>}}}}\n'
        f"{fence}\n\n"
        "Strict rules when calling tools:\n"
        f"- Output ONLY the {fence}{block_tag}{fence} block(s) with no conversational filler before or after.\n"
        "- You may emit multiple blocks in one response to run independent tools in parallel.\n"
        "- Arguments MUST be valid JSON objects matching the tool's parameter schema.\n"
        "- Escape all newlines (\\n), tabs (\\t), and double quotes (\\\") inside JSON string values (especially file contents and code edits).\n"
        "- Never simulate or fabricate [Tool result for ...] blocks; wait for the environment to execute the tool and return results.\n\n"
        f"Available tools:\n{tool_spec}"
        f"{constraint}"
    )


def messages_to_prompt(messages: list, tools: list = None, tool_choice=None) -> tuple:
    """Convert OpenAI messages to (prompt_str, images_list)."""
    parts = []
    images = []
    call_id_to_name = {}
    fence = "`" * 3

    if tools and tool_choice != "none":
        tool_defs = []
        for tool in tools:
            fn = tool.get("function", tool) if tool.get("type") == "function" else tool
            tool_defs.append({
                "name": fn.get("name", tool.get("name", "")),
                "description": fn.get("description", tool.get("description", "")),
                "parameters": fn.get("parameters", tool.get("parameters", {})),
            })
        if tool_defs:
            constraint = _build_tool_choice_instruction(tool_choice, tool_defs)
            parts.append(
                _build_universal_tool_prompt(
                    tool_defs, block_tag="tool_call", args_key="arguments", constraint=constraint
                )
            )

    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content", "")

        if isinstance(content, list):
            text_parts = []
            for c in content:
                if isinstance(c, dict):
                    if c.get("type") in ("text", "input_text", "output_text"):
                        text_parts.append(c.get("text", ""))
                    else:
                        image = _image_from_part(c)
                        if image:
                            images.append(image)
                            text_parts.append("[Image attached]")
                elif isinstance(c, str):
                    text_parts.append(c)
            content = " ".join(text_parts)

        if role == "system" or role == "developer":
            parts.append(f"[System instruction]: {content}")
        elif role == "assistant":
            if msg.get("tool_calls"):
                tc_strs = []
                for tc in msg["tool_calls"]:
                    fn = tc.get("function", {})
                    tc_id = tc.get("id", "")
                    tc_name = fn.get("name", "")
                    if tc_id and tc_name:
                        call_id_to_name[tc_id] = tc_name
                    norm_args = _normalize_arguments_obj(fn.get("arguments", {}))
                    payload = json.dumps({"name": tc_name, "arguments": norm_args}, ensure_ascii=False)
                    tc_strs.append(f"{fence}tool_call\n{payload}\n{fence}")
                prefix = f"[Assistant]: {content}\n" if content else "[Assistant]:\n"
                parts.append(prefix + "\n".join(tc_strs))
            else:
                parts.append(f"[Assistant]: {content}")
        elif role == "tool":
            tc_id = msg.get("tool_call_id", "")
            tool_name = msg.get("name") or call_id_to_name.get(tc_id, "")
            label = f"{tool_name} ({tc_id})" if (tool_name and tc_id) else (tool_name or tc_id or "tool")
            parts.append(f"[Tool result for {label}]: {content}")
        else:
            parts.append(content if content else "")

    prompt = "\n\n".join(p for p in parts if p)
    return prompt, images


def parse_tool_calls(text: str, valid_tool_names: set = None) -> tuple:
    """Extract tool_call blocks into OpenAI tool_calls format. Returns (clean_text, tool_calls_list)."""
    clean, raw_calls = _extract_raw_calls(text, valid_tool_names=valid_tool_names)
    tool_calls = []
    for call in raw_calls:
        tool_calls.append({
            "id": f"call_{uuid.uuid4().hex[:12]}",
            "type": "function",
            "function": {
                "name": call["name"],
                "arguments": json.dumps(call["args"], ensure_ascii=False),
            },
        })
    return clean, tool_calls


# ─── Google Native API helpers ─────────────────────────────────────────────────


def build_tool_prompt(tool_defs: list) -> str:
    """Build natural tool-use prompt for Gemini Web that avoids prompt-injection detection."""
    return _build_universal_tool_prompt(tool_defs, block_tag="function_call", args_key="args")


def _google_tool_choice_instruction(req: dict) -> str:
    """Extract tool_choice constraint from Google API toolConfig."""
    tool_config = req.get("toolConfig", {})
    fc_config = tool_config.get("functionCallingConfig", {})
    mode = fc_config.get("mode", "AUTO")
    allowed = fc_config.get("allowedFunctionNames", [])

    if mode == "NONE":
        return "\n\nIMPORTANT: Do NOT call any tools. Respond with text only."
    if mode == "ANY":
        if allowed:
            names = ", ".join(f'"{n}"' for n in allowed)
            return f"\n\nIMPORTANT: You MUST call one of these tools: {names}. Do not respond with text only."
        return "\n\nIMPORTANT: You MUST call at least one tool. Do not respond with text only."
    return ""


def google_contents_to_prompt(req: dict) -> tuple:
    """Convert Google API contents/tools/systemInstruction to (prompt_str, images_list)."""
    parts = []
    images = []
    fence = "`" * 3

    tool_config = req.get("toolConfig", {})
    fc_mode = tool_config.get("functionCallingConfig", {}).get("mode", "AUTO")

    tools = req.get("tools")
    tool_defs = []
    if tools and fc_mode != "NONE":
        for tool_group in tools:
            for fn in tool_group.get("functionDeclarations", []):
                td = {"name": fn.get("name", ""), "description": fn.get("description", "")}
                params = fn.get("parameters") or fn.get("parametersJsonSchema")
                if params:
                    td["parameters"] = params
                tool_defs.append(td)

    sys_inst = req.get("systemInstruction")
    if sys_inst:
        sys_parts = sys_inst.get("parts", [])
        sys_text = " ".join(p.get("text", "") for p in sys_parts if p.get("text"))
        if sys_text:
            if tool_defs:
                constraint = _google_tool_choice_instruction(req)
                parts.append(sys_text + "\n\n" + build_tool_prompt(tool_defs) + constraint)
            else:
                parts.append(sys_text)
    elif tool_defs:
        constraint = _google_tool_choice_instruction(req)
        parts.append(build_tool_prompt(tool_defs) + constraint)

    for content in req.get("contents", []):
        role = content.get("role", "user")
        msg_parts = []
        for p in content.get("parts", []):
            if p.get("text"):
                msg_parts.append(p["text"])
            elif p.get("inlineData"):
                data = p["inlineData"]
                try:
                    images.append((
                        base64.b64decode(data["data"], validate=True),
                        data.get("mimeType", "image/png"),
                    ))
                    msg_parts.append("[Image attached]")
                except (KeyError, ValueError, TypeError, binascii.Error):
                    pass
            elif p.get("functionCall"):
                fc = p["functionCall"]
                msg_parts.append(
                    f'{fence}function_call\n{json.dumps({"name": fc["name"], "args": fc.get("args", {})}, ensure_ascii=False)}\n{fence}'
                )
            elif p.get("functionResponse"):
                fr = p["functionResponse"]
                msg_parts.append(
                    f'[Tool result for {fr.get("name", "")}]: {json.dumps(fr.get("response", {}), ensure_ascii=False)}'
                )
        text = "\n".join(msg_parts)
        if role == "model":
            parts.append(f"[Assistant]: {text}")
        else:
            parts.append(text)

    return "\n\n".join(p for p in parts if p), images


def parse_google_function_calls(text: str, valid_tool_names: set = None) -> tuple:
    """Extract function_call blocks from model output into Google functionCall format."""
    return _extract_raw_calls(text, valid_tool_names=valid_tool_names)
