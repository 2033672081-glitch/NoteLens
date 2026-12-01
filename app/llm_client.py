"""OpenAI-compatible multimodal API client using httpx (already in portable runtime).

Supports text chat, multi-image vision calls, pure-text follow-ups, system prompts,
sliding-window conversation history, 429/5xx exponential backoff retries, optional
image size protection, and reasoning/truncation diagnostics.
"""

from __future__ import annotations

import base64
import io
import time
from typing import Any

import httpx
from PIL import Image, ImageDraw

from app.llm_config import (
    load_config,
    parse_extra_headers,
    resolved_base_url,
    resolved_model,
    resolved_temperature,
)

RETRYABLE_STATUS_CODES = {408, 429, 500, 502, 503, 504}
MAX_RAW_IMAGE_BYTES = 4_500_000  # ~4.5 MB safe threshold for domestic & foreign gateways


class LLMError(RuntimeError):
    """Raised for configuration or API failures with a human-readable message."""


def _build_client(cfg: dict[str, Any], *, min_timeout: float | None = None) -> httpx.Client:
    base = resolved_base_url(cfg)
    if not base:
        raise LLMError("未填写 API 地址（Base URL），请在设置里选预设或填完整地址")
    key = str(cfg.get("api_key") or "").strip()
    if not key or set(key) == {"*"}:
        raise LLMError("未填写 API Key，请在配置区填入并保存")
    headers = {
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
    }
    headers.update(parse_extra_headers(cfg))
    eff_timeout = float(cfg.get("timeout", 120))
    if min_timeout is not None:
        eff_timeout = max(eff_timeout, float(min_timeout))
    return httpx.Client(
        base_url=base,
        headers=headers,
        timeout=eff_timeout,
    )


def _extract_choice_info(data: dict[str, Any]) -> tuple[str, str, str]:
    """Return (text, reasoning, finish_reason) robustly across OpenAI-compatible providers."""
    try:
        choice = data["choices"][0]
        msg = choice.get("message") or {}
    except (KeyError, IndexError, TypeError):
        raise LLMError(f"返回结构无法解析: {str(data)[:300]}")

    raw_content = msg.get("content")
    if isinstance(raw_content, list):
        parts: list[str] = []
        for item in raw_content:
            if isinstance(item, dict):
                if item.get("type") in ("text", "output_text") and item.get("text"):
                    parts.append(str(item["text"]))
            elif isinstance(item, str):
                parts.append(item)
        text = "\n".join(parts)
    else:
        text = str(raw_content or "")

    reasoning = str(msg.get("reasoning_content") or msg.get("reasoning") or "")
    finish_reason = str(choice.get("finish_reason") or "")
    return text, reasoning, finish_reason


def _parse_retry_after(resp: httpx.Response) -> float | None:
    ra = resp.headers.get("retry-after")
    if not ra:
        return None
    try:
        return max(0.5, min(30.0, float(ra.strip())))
    except ValueError:
        return None


def _post_with_retry(client: httpx.Client, payload: dict[str, Any], retries: int) -> dict[str, Any]:
    last_err: Exception | None = None
    for attempt in range(retries + 1):
        try:
            resp = client.post("/chat/completions", json=payload)
            if resp.status_code in RETRYABLE_STATUS_CODES and attempt < retries:
                wait_sec = _parse_retry_after(resp) or min(16.0, 1.5 * (2 ** attempt))
                time.sleep(wait_sec)
                continue
            resp.raise_for_status()
            return resp.json()
        except httpx.HTTPStatusError as exc:
            detail = exc.response.text[:500]
            raise LLMError(f"HTTP {exc.response.status_code}: {detail}")
        except (httpx.RequestError, ValueError) as exc:
            last_err = exc
            if attempt < retries:
                time.sleep(min(10.0, 1.5 * (attempt + 1)))
    raise LLMError(f"请求失败（重试 {retries} 次）: {last_err}")


def prepare_image_for_api(
    image_bytes: bytes,
    mime: str = "image/png",
    max_bytes: int = MAX_RAW_IMAGE_BYTES,
    max_side: int = 2600,
) -> tuple[bytes, str, bool]:
    """Keep images crisp and fast: cap oversized pixel dimensions (even when PNG bytes are small)
    and compress oversized payloads to high-quality JPEG."""
    try:
        with Image.open(io.BytesIO(image_bytes)) as im:
            w, h = im.size
            too_wide = max_side > 0 and max(w, h) > max_side
            too_big = len(image_bytes) > max_bytes
            if not too_wide and not too_big:
                return image_bytes, mime, False
            rgb = im.convert("RGB")
            if too_wide:
                scale = float(max_side) / float(max(w, h))
                rgb = rgb.resize(
                    (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
                    Image.Resampling.LANCZOS,
                )
            if mime == "image/png":
                pbuf = io.BytesIO()
                rgb.save(pbuf, format="PNG", optimize=True)
                pout = pbuf.getvalue()
                if len(pout) <= max_bytes:
                    return pout, "image/png", True
            for q in (92, 85, 78):
                buf = io.BytesIO()
                rgb.save(buf, format="JPEG", quality=q, optimize=True)
                out = buf.getvalue()
                if len(out) <= max_bytes or q == 78:
                    return out, "image/jpeg", True
    except Exception:
        pass
    return image_bytes, mime, False


def make_vision_probe_png() -> bytes:
    """Create a tiny valid PNG with a red square on white background for vision health-check."""
    im = Image.new("RGB", (96, 96), (255, 255, 255))
    draw = ImageDraw.Draw(im)
    draw.rectangle([20, 20, 76, 76], fill=(220, 38, 38))
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def _trim_history(
    history: list[dict[str, str]] | None,
    max_history_turns: int | None,
) -> tuple[list[dict[str, str]], int]:
    """Clean and apply sliding window (last N user/assistant pairs). Return (kept, dropped_msgs)."""
    cleaned: list[dict[str, str]] = []
    for item in (history or []):
        role = str(item.get("role") or "")
        if role not in ("user", "assistant"):
            continue
        content = str(item.get("content") or "").strip()
        if content:
            cleaned.append({"role": role, "content": content})

    if max_history_turns is None:
        return cleaned, 0
    if max_history_turns <= 0:
        return [], len(cleaned)

    max_msgs = max_history_turns * 2
    if len(cleaned) <= max_msgs:
        return cleaned, 0

    kept = cleaned[-max_msgs:]
    # Ensure window starts on a user message so strict providers (Anthropic/Gemini) accept it
    while kept and kept[0]["role"] != "user":
        kept = kept[1:]
    dropped = len(cleaned) - len(kept)
    return kept, dropped


def _apply_thinking_control(
    payload: dict[str, Any],
    base_url: str,
    model: str,
    *,
    enable_thinking: bool = False,
) -> str | None:
    """Apply user's thinking toggle cleanly across OpenAI-compatible providers.
    Default (`enable_thinking=False`) turns off or minimizes hidden chain-of-thought so
    vision/JSON calls stay fast and never exhaust max_tokens on reasoning_content."""
    if enable_thinking:
        return None
    base_low = (base_url or "").lower()
    model_low = (model or "").lower()

    # OpenRouter unified reasoning toggle (must check before model-name branches)
    if "openrouter.ai" in base_low:
        payload["reasoning"] = {"enabled": False}
        return "reasoning"

    # DeepSeek (V3.2 hybrid chat; deepseek-reasoner cannot disable)
    if "api.deepseek.com" in base_low or model_low.startswith("deepseek-"):
        if "reasoner" not in model_low:
            payload["thinking"] = {"type": "disabled"}
            return "thinking"
        return None

    # Google Gemini (OpenAI-compat layer):
    # - Gemini 2.5 Flash supports 'none' (true 0 budget)
    # - Gemini 3.x Flash (e.g. gemini-3.8-flash) rejects 'none' with HTTP 400; lowest tier is 'minimal'
    # - Gemini 3 Pro / Gemini 4 / Pro variants require at least 'low'
    if "generativelanguage.googleapis.com" in base_low or "gemini" in model_low:
        if any(x in model_low for x in ("gemini-4", "-pro", "pro-")):
            payload["reasoning_effort"] = "low"
        elif "gemini-3" in model_low:
            payload["reasoning_effort"] = "minimal"
        else:
            payload["reasoning_effort"] = "none"
        return "reasoning_effort"

    # OpenAI reasoning / hybrid models (GPT-5.x, o1/o3/o4)
    if "api.openai.com" in base_low or any(x in model_low for x in ("gpt-5", "o1-", "o3-", "o4-")) or model_low in ("o1", "o3", "o4-mini"):
        if any(x in model_low for x in ("o1", "o3", "o4")):
            payload["reasoning_effort"] = "low"
            return "reasoning_effort"
        if "gpt-5" in model_low:
            # GPT-5.1+ supports 'none'; base GPT-5 supports 'minimal' (400 fallback steps none -> minimal -> low)
            payload["reasoning_effort"] = "minimal" if model_low.startswith("gpt-5") and not any(v in model_low for v in ("gpt-5.1", "gpt-5.2", "gpt-5.3", "gpt-5.4")) else "none"
            return "reasoning_effort"
        return None

    # Qwen / Aliyun DashScope (Qwen3 / Qwen3.5 / Qwen3-VL / QvQ)
    if ("dashscope.aliyuncs.com" in base_low or "qwen3" in model_low or "qvq" in model_low) and ("qwen3" in model_low or "qvq" in model_low):
        payload["enable_thinking"] = False
        return "enable_thinking"

    # Zhipu GLM (4.5 / 4.6 / 4.7 / 5)
    if "open.bigmodel.cn" in base_low or any(x in model_low for x in ("glm-4.5", "glm-4.6", "glm-4.7", "glm-5")):
        if any(x in model_low for x in ("glm-4.5", "glm-4.6", "glm-4.7", "glm-5")):
            payload["thinking"] = {"type": "disabled"}
            return "thinking"

    # ByteDance Doubao / Volcengine Ark
    if "volces.com" in base_low or "ark." in base_low or "doubao" in model_low:
        payload["thinking"] = {"type": "disabled"}
        return "thinking"

    # Moonshot Kimi (Kimi K2.5 hybrid thinking)
    if "api.moonshot.cn" in base_low or "kimi-k2" in model_low:
        payload["thinking"] = {"type": "disabled"}
        return "thinking"

    # Anthropic Claude OpenAI-compat: thinking is OFF by default when omitted
    return None


def _step_down_thinking_param(payload: dict[str, Any], fast_key: str | None) -> bool:
    """Step down a rejected thinking-off parameter gracefully on HTTP 400 (none -> minimal -> low -> remove)."""
    if not fast_key or fast_key not in payload:
        return False
    if fast_key == "reasoning_effort":
        cur = str(payload.get("reasoning_effort") or "").lower()
        if cur == "none":
            payload["reasoning_effort"] = "minimal"
            return True
        if cur == "minimal":
            payload["reasoning_effort"] = "low"
            return True
        payload.pop(fast_key, None)
        return True
    if fast_key == "reasoning" and isinstance(payload.get("reasoning"), dict):
        if payload["reasoning"].get("enabled") is False:
            payload["reasoning"] = {"effort": "minimal"}
            return True
        payload.pop(fast_key, None)
        return True
    payload.pop(fast_key, None)
    return True


def chat(
    messages: list[dict[str, Any]],
    temperature: float | str | None = None,
    max_tokens: int | None = None,
    json_mode: bool = False,
    *,
    min_timeout: float | None = None,
    fast_reasoning: bool = False,
) -> dict[str, Any]:
    """Send a text chat request."""
    cfg = load_config(mask_key=False)
    model = resolved_model(cfg, vision=False)
    if not model:
        raise LLMError("未填写文本模型名")

    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
    }
    temp = resolved_temperature(cfg, override=temperature)
    if temp is not None:
        payload["temperature"] = temp
    mt = int(cfg.get("max_tokens", 4096)) if max_tokens is None else int(max_tokens)
    if mt > 0:
        payload["max_tokens"] = mt
    if json_mode:
        payload["response_format"] = {"type": "json_object"}
    enable_thinking = bool(cfg.get("enable_thinking", False))
    fast_key = _apply_thinking_control(payload, resolved_base_url(cfg), model, enable_thinking=enable_thinking)
    eff_min_timeout = max(float(min_timeout), 180.0) if (min_timeout is not None and enable_thinking) else min_timeout

    with _build_client(cfg, min_timeout=eff_min_timeout) as client:
        for _fb in range(3):
            try:
                data = _post_with_retry(client, payload, int(cfg.get("max_retries", 2)))
                break
            except LLMError as exc:
                if "400" in str(exc) and _step_down_thinking_param(payload, fast_key):
                    continue
                raise

    text, reasoning, finish_reason = _extract_choice_info(data)
    return {
        "text": text,
        "reasoning": reasoning,
        "finish_reason": finish_reason,
        "truncated": finish_reason == "length",
        "model": data.get("model", model),
        "usage": data.get("usage", {}),
    }


def vision(
    image_bytes: bytes | None = None,
    prompt: str = "",
    mime: str = "image/png",
    *,
    images: list[tuple[bytes, str]] | None = None,
    system_prompt: str | None = None,
    temperature: float | str | None = None,
    max_tokens: int | None = None,
    image_detail: str | None = None,
    json_mode: bool = False,
    history: list[dict[str, str]] | None = None,
    max_history_turns: int | None = None,
    require_enabled: bool = False,
    min_timeout: float | None = None,
    fast_reasoning: bool = False,
) -> dict[str, Any]:
    """Send 0, 1, or multiple images plus a prompt, with system prompt and sliding-window history.

    Only text is carried in history; images are attached only to the current user turn.
    """
    cfg = load_config(mask_key=False)
    if require_enabled and not cfg.get("enabled"):
        raise LLMError("外部 API 当前处于关闭状态，请先在「1. 导入与配置」勾选启用并填写 API Key")

    model = resolved_model(cfg, vision=True)
    if not model:
        raise LLMError("未填写视觉模型名")

    img_list: list[tuple[bytes, str]] = []
    if images:
        img_list.extend(images)
    elif image_bytes is not None:
        img_list.append((image_bytes, mime))

    sys_text = str(cfg.get("system_prompt") or "").strip() if system_prompt is None else str(system_prompt).strip()
    win_turns = int(cfg.get("max_history_turns", 12)) if max_history_turns is None else int(max_history_turns)
    kept_history, dropped_msgs = _trim_history(history, win_turns)

    messages: list[dict[str, Any]] = []
    if sys_text:
        messages.append({"role": "system", "content": sys_text})
    messages.extend(kept_history)

    detail = str(cfg.get("image_detail") or "high").strip().lower() if image_detail is None else image_detail.strip().lower()
    compressed_count = 0
    sent_bytes_total = 0

    if img_list:
        content_blocks: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
        for raw_b, raw_mime in img_list:
            prep_b, prep_mime, was_comp = prepare_image_for_api(raw_b, raw_mime)
            if was_comp:
                compressed_count += 1
            sent_bytes_total += len(prep_b)
            b64 = base64.b64encode(prep_b).decode("ascii")
            img_obj: dict[str, Any] = {"url": f"data:{prep_mime};base64,{b64}"}
            if detail in ("high", "auto", "low"):
                img_obj["detail"] = detail
            content_blocks.append({"type": "image_url", "image_url": img_obj})
        messages.append({"role": "user", "content": content_blocks})
    else:
        messages.append({"role": "user", "content": prompt})

    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
    }
    temp = resolved_temperature(cfg, override=temperature)
    if temp is not None:
        payload["temperature"] = temp
    mt = int(cfg.get("max_tokens", 4096)) if max_tokens is None else int(max_tokens)
    if mt > 0:
        payload["max_tokens"] = mt
    if json_mode:
        payload["response_format"] = {"type": "json_object"}
    enable_thinking = bool(cfg.get("enable_thinking", False))
    fast_key = _apply_thinking_control(payload, resolved_base_url(cfg), model, enable_thinking=enable_thinking)
    eff_min_timeout = max(float(min_timeout), 180.0) if (min_timeout is not None and enable_thinking) else min_timeout

    with _build_client(cfg, min_timeout=eff_min_timeout) as client:
        for _fb in range(3):
            try:
                data = _post_with_retry(client, payload, int(cfg.get("max_retries", 2)))
                break
            except LLMError as exc:
                if "400" in str(exc) and _step_down_thinking_param(payload, fast_key):
                    continue
                raise

    text, reasoning, finish_reason = _extract_choice_info(data)
    return {
        "text": text,
        "reasoning": reasoning,
        "finish_reason": finish_reason,
        "truncated": finish_reason == "length",
        "model": data.get("model", model),
        "usage": data.get("usage", {}),
        "history_turns": len(kept_history),
        "history_dropped": dropped_msgs,
        "images_sent": len(img_list),
        "images_compressed": compressed_count,
        "sent_bytes": sent_bytes_total,
    }
