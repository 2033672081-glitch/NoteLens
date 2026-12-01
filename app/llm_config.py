"""External LLM/API configuration for NoteLens workbench.

Config lives in outputs/llm_config.json which is git-ignored, so API keys
never enter the repository. All providers are reached through an
OpenAI-compatible /chat/completions endpoint; only base_url/key/model differ.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "outputs" / "llm_config.json"

# Built-in provider presets. `base_url` is the OpenAI-compatible endpoint root
# (the client appends /chat/completions). `vision_model` is a starting hint;
# users can type any model their account has access to.
LLM_PRESETS: dict[str, dict[str, str]] = {
    "qwen": {
        "label": "通义千问（阿里云百炼）",
        "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "model": "",
        "vision_model": "",
        "note": "填好 API Key 后点「同步云端模型」自动列出当前账号可用模型",
    },
    "glm": {
        "label": "智谱 GLM（开放平台）",
        "base_url": "https://open.bigmodel.cn/api/paas/v4",
        "model": "",
        "vision_model": "",
        "note": "填好 API Key 后点「同步云端模型」自动列出当前账号可用模型",
    },
    "doubao": {
        "label": "豆包（火山方舟）",
        "base_url": "https://ark.cn-beijing.volces.com/api/v3",
        "model": "",
        "vision_model": "",
        "note": "方舟支持同步云端模型或在下拉框底部选「手动输入」填推理接入点（ep-...）",
    },
    "deepseek": {
        "label": "DeepSeek 深度求索",
        "base_url": "https://api.deepseek.com/v1",
        "model": "",
        "vision_model": "",
        "note": "填好 API Key 后自动拉取账号实时可用模型",
    },
    "kimi": {
        "label": "Kimi（月之暗面）",
        "base_url": "https://api.moonshot.cn/v1",
        "model": "",
        "vision_model": "",
        "note": "填好 API Key 后自动拉取账号实时可用模型",
    },
    "gemini": {
        "label": "Google Gemini（OpenAI 兼容层）",
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
        "model": "",
        "vision_model": "",
        "note": "填好 API Key 后自动拉取账号实时可用模型",
    },
    "openai": {
        "label": "OpenAI",
        "base_url": "https://api.openai.com/v1",
        "model": "",
        "vision_model": "",
        "note": "部分推理模型若提示不支持 temperature，请把下方 temperature 留空",
    },
    "claude": {
        "label": "Anthropic Claude（OpenAI 兼容层）",
        "base_url": "https://api.anthropic.com/v1",
        "model": "",
        "vision_model": "",
        "note": "填好 API Key 后自动拉取账号实时可用模型",
    },
    "openrouter": {
        "label": "OpenRouter（聚合中转）",
        "base_url": "https://openrouter.ai/api/v1",
        "model": "",
        "vision_model": "",
        "note": "填好 API Key 后点「同步云端模型」自动列出全部可用模型",
    },
    "custom": {
        "label": "自定义（自建/中转网关）",
        "base_url": "",
        "model": "",
        "vision_model": "",
        "note": "填完整 Base URL（通常以 /v1 结尾）与 Key 后点「同步云端模型」自动列出可用模型",
    },
}

DEFAULT_CONFIG: dict[str, Any] = {
    "enabled": False,
    "preset": "qwen",
    "base_url": "",
    "api_key": "",
    "model": "",
    "vision_model": "",
    "timeout": 120,
    "max_retries": 2,
    "max_tokens": 4096,
    "temperature": "0.2",
    "image_detail": "high",
    "enable_thinking": False,
    "max_history_turns": 12,
    "system_prompt": "",
    "extra_headers": "",
    # Step 4 quality preset ('eco' | 'high' | 'max') & dual-slot model routing
    "step4_quality_preset": "high",
    "step4_density_routing_enabled": False,
    "step4_dense_model": "",
    "step4_dense_thinking": True,
    "step4_dense_trust_mode": "vlm_first",
    "step4_simple_model": "",
    "step4_simple_thinking": False,
    "step4_simple_trust_mode": "balanced",
    # UI & external output language (10-language i18n)
    "ui_lang": "zh-CN",
}


def mask_api_key(key: str) -> str:
    """Create a display-only masked preview of an API key."""
    s = str(key or "").strip()
    if not s:
        return ""
    if len(s) <= 8:
        return "****"
    return s[:4] + "*" * max(4, min(8, len(s) - 8)) + s[-4:]


def _looks_like_masked_key(candidate: str, stored_key: str) -> bool:
    """Detect whether candidate is an echoed masked key so we never overwrite real keys."""
    c = candidate.strip()
    if not c:
        return False
    if set(c) == {"*"}:
        return True
    if stored_key and c == mask_api_key(stored_key):
        return True
    return False


def load_config(mask_key: bool = False) -> dict[str, Any]:
    """Read config. When mask_key=True, hide api_key and return api_key_masked + has_api_key."""
    cfg = dict(DEFAULT_CONFIG)
    if CONFIG_PATH.exists():
        try:
            data = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                for k in DEFAULT_CONFIG:
                    if k in data:
                        cfg[k] = data[k]
        except (OSError, ValueError):
            pass

    raw_key = str(cfg.get("api_key") or "").strip()
    if mask_key:
        cfg["has_api_key"] = bool(raw_key)
        cfg["api_key_masked"] = mask_api_key(raw_key)
        cfg["api_key"] = ""
    return cfg


def save_config(payload: dict[str, Any]) -> dict[str, Any]:
    """Merge and persist config safely without clobbering stored API keys."""
    cfg = load_config(mask_key=False)
    old_key = str(cfg.get("api_key") or "").strip()
    clear_key = bool(payload.get("clear_api_key"))

    for k in DEFAULT_CONFIG:
        if k == "api_key":
            continue
        if k in payload:
            cfg[k] = payload[k]

    if clear_key:
        cfg["api_key"] = ""
    elif "api_key" in payload:
        new_key = str(payload.get("api_key") or "").strip()
        if not new_key or _looks_like_masked_key(new_key, old_key):
            cfg["api_key"] = old_key
        else:
            cfg["api_key"] = new_key
    else:
        cfg["api_key"] = old_key

    cfg["enabled"] = bool(cfg.get("enabled"))
    raw_th = cfg.get("enable_thinking", False)
    if isinstance(raw_th, str):
        cfg["enable_thinking"] = raw_th.strip().lower() in ("1", "true", "yes", "on")
    else:
        cfg["enable_thinking"] = bool(raw_th)

    try:
        cfg["timeout"] = max(5, min(600, int(cfg.get("timeout", 120))))
    except (TypeError, ValueError):
        cfg["timeout"] = 120

    try:
        cfg["max_retries"] = max(0, min(5, int(cfg.get("max_retries", 2))))
    except (TypeError, ValueError):
        cfg["max_retries"] = 2

    try:
        cfg["max_tokens"] = max(0, min(65536, int(cfg.get("max_tokens", 4096))))
    except (TypeError, ValueError):
        cfg["max_tokens"] = 4096

    try:
        cfg["max_history_turns"] = max(0, min(100, int(cfg.get("max_history_turns", 12))))
    except (TypeError, ValueError):
        cfg["max_history_turns"] = 12

    raw_temp = cfg.get("temperature")
    if raw_temp is None or str(raw_temp).strip() == "":
        cfg["temperature"] = ""
    else:
        try:
            t_val = max(0.0, min(2.0, float(raw_temp)))
            cfg["temperature"] = str(round(t_val, 3))
        except (TypeError, ValueError):
            cfg["temperature"] = "0.2"

    detail = str(cfg.get("image_detail") or "high").strip().lower()
    if detail not in ("high", "auto", "low", "omit"):
        detail = "high"
    cfg["image_detail"] = detail

    cfg["system_prompt"] = str(cfg.get("system_prompt") or "")
    cfg["extra_headers"] = str(cfg.get("extra_headers") or "")

    def _to_bool(v: Any, default: bool = False) -> bool:
        if isinstance(v, str):
            return v.strip().lower() in ("1", "true", "yes", "on")
        return bool(v) if v is not None else default

    qp = str(cfg.get("step4_quality_preset") or "high").strip().lower()
    if qp == "eco":
        qp = "low"
    cfg["step4_quality_preset"] = qp if qp in ("local", "low", "high", "max") else "high"
    cfg["step4_density_routing_enabled"] = _to_bool(cfg.get("step4_density_routing_enabled"), False)
    cfg["step4_dense_model"] = str(cfg.get("step4_dense_model") or "").strip()
    cfg["step4_dense_thinking"] = _to_bool(cfg.get("step4_dense_thinking"), True)
    dense_tm = str(cfg.get("step4_dense_trust_mode") or "vlm_first").strip().lower()
    cfg["step4_dense_trust_mode"] = dense_tm if dense_tm in ("vlm_first", "balanced") else "vlm_first"

    cfg["step4_simple_model"] = str(cfg.get("step4_simple_model") or "").strip()
    cfg["step4_simple_thinking"] = _to_bool(cfg.get("step4_simple_thinking"), False)
    simple_tm = str(cfg.get("step4_simple_trust_mode") or "balanced").strip().lower()
    cfg["step4_simple_trust_mode"] = simple_tm if simple_tm in ("vlm_first", "balanced") else "balanced"

    CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    CONFIG_PATH.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    return cfg


def is_llm_configured(cfg: dict[str, Any]) -> bool:
    """True when external API is enabled and an API key is configured."""
    return bool(cfg.get("enabled")) and bool(str(cfg.get("api_key") or "").strip())


def resolved_base_url(cfg: dict[str, Any]) -> str:
    """Use explicit base_url, else derive from preset."""
    explicit = str(cfg.get("base_url") or "").strip()
    if explicit:
        return explicit.rstrip("/")
    preset = LLM_PRESETS.get(str(cfg.get("preset") or ""), {})
    return str(preset.get("base_url") or "").rstrip("/")


def resolved_model(cfg: dict[str, Any], vision: bool = False) -> str:
    """Use explicit model (or vision_model), else preset hint."""
    field = "vision_model" if vision else "model"
    explicit = str(cfg.get(field) or "").strip()
    if explicit:
        return explicit
    if vision:
        explicit = str(cfg.get("model") or "").strip()
        if explicit:
            return explicit
    preset = LLM_PRESETS.get(str(cfg.get("preset") or ""), {})
    return str(preset.get(field) or preset.get("model") or "")


def resolved_temperature(cfg: dict[str, Any], override: float | str | None = None) -> float | None:
    """Resolve optional temperature. Empty string / None means omit from payload."""
    val = override if override is not None else cfg.get("temperature")
    if val is None or str(val).strip() == "":
        return None
    try:
        return max(0.0, min(2.0, float(val)))
    except (TypeError, ValueError):
        return None


def parse_extra_headers(cfg: dict[str, Any]) -> dict[str, str]:
    """Parse 'Key: value' lines, one per line."""
    headers: dict[str, str] = {}
    raw = str(cfg.get("extra_headers") or "")
    for line in raw.splitlines():
        if ":" not in line:
            continue
        k, _, v = line.partition(":")
        k, v = k.strip(), v.strip()
        if k and v:
            headers[k] = v
    return headers


def resolved_step4_slot(cfg: dict[str, Any], tier: str = "dense") -> dict[str, Any]:
    """Resolve user-selected Step 4 model, thinking toggle, and trust weight for 'dense' or 'simple' passages."""
    t = "simple" if str(tier or "").strip().lower() == "simple" else "dense"
    fallback_vision = resolved_model(cfg, vision=True)
    dense_m = str(cfg.get("step4_dense_model") or "").strip() or fallback_vision
    if t == "simple":
        m = str(cfg.get("step4_simple_model") or "").strip() or dense_m
        th = bool(cfg.get("step4_simple_thinking", False))
        tm = str(cfg.get("step4_simple_trust_mode") or "balanced").strip().lower()
        if tm not in ("vlm_first", "balanced"):
            tm = "balanced"
    else:
        m = dense_m
        th = bool(cfg.get("step4_dense_thinking", True))
        tm = str(cfg.get("step4_dense_trust_mode") or "vlm_first").strip().lower()
        if tm not in ("vlm_first", "balanced"):
            tm = "vlm_first"
    return {
        "tier": t,
        "model": m,
        "enable_thinking": th,
        "trust_mode": tm,
        "density_routing_enabled": bool(cfg.get("step4_density_routing_enabled", False)),
    }


def resolved_step4_preset(cfg: dict[str, Any], preset_override: str | None = None) -> dict[str, Any]:
    """Resolve Step 4 quality preset ('local' | 'low' | 'high' | 'max') into concrete routing, thinking, and Ghost parameters."""
    p = str(preset_override or cfg.get("step4_quality_preset") or "high").strip().lower()
    if p == "eco":
        p = "low"
    if p not in ("local", "low", "high", "max"):
        p = "high"

    dense_slot = resolved_step4_slot(cfg, "dense")
    simple_slot = resolved_step4_slot(cfg, "simple")

    if p == "local":
        loc_slot = {"tier": "local", "model": "local-copista-28m", "enable_thinking": False, "trust_mode": "balanced"}
        return {
            "preset": "local",
            "local_only": True,
            "density_routing": False,
            "relaxed_density_tier": False,
            "batch_simple_strips": False,
            "all_fast_model": False,
            "dual_image": False,
            "eco_local_fastpath": True,
            "max_two_pass": False,
            "dense_slot": dict(loc_slot),
            "simple_slot": dict(loc_slot),
            "dense_1staff_effort": "low",
            "dense_multistaff_effort": "low",
            "ghost_model": "local-copista-28m",
            "ghost_thinking_effort": "low",
            "ghost_max_rounds": 0,
            "ghost_hard_errors_only": True,
            "ghost_bar_only": True,
        }

    if p == "max":
        return {
            "preset": "max",
            "density_routing": False,
            "relaxed_density_tier": False,
            "batch_simple_strips": False,
            "all_fast_model": False,
            "dual_image": True,
            "eco_local_fastpath": False,
            "max_two_pass": True,
            "dense_slot": {**dense_slot, "enable_thinking": True, "trust_mode": "vlm_first"},
            "simple_slot": {**dense_slot, "enable_thinking": True, "trust_mode": "vlm_first"},
            "dense_1staff_effort": "medium",
            "dense_multistaff_effort": "medium",
            "ghost_model": dense_slot["model"],
            "ghost_thinking_effort": "medium",
            "ghost_max_rounds": 3,
            "ghost_hard_errors_only": False,
            "ghost_bar_only": False,
        }
    if p == "low":
        fast_m = simple_slot["model"] or dense_slot["model"]
        fast_slot = {"tier": "simple", "model": fast_m, "enable_thinking": False, "trust_mode": "balanced"}
        return {
            "preset": "low",
            "density_routing": True,
            "relaxed_density_tier": True,
            "batch_simple_strips": True,
            "all_fast_model": True,
            "dual_image": False,
            "eco_local_fastpath": True,
            "max_two_pass": False,
            "dense_slot": dict(fast_slot),
            "simple_slot": dict(fast_slot),
            "dense_1staff_effort": "low",
            "dense_multistaff_effort": "low",
            "ghost_model": fast_m,
            "ghost_thinking_effort": "low",
            "ghost_max_rounds": 0,
            "ghost_hard_errors_only": True,
            "ghost_bar_only": True,
        }
    # Default: 'high'
    return {
        "preset": "high",
        "density_routing": True,
        "relaxed_density_tier": False,
        "batch_simple_strips": False,
        "all_fast_model": False,
        "dual_image": True,
        "eco_local_fastpath": False,
        "max_two_pass": False,
        "dense_slot": {**dense_slot, "enable_thinking": True, "trust_mode": "vlm_first"},
        "simple_slot": {**simple_slot, "enable_thinking": False, "trust_mode": "balanced"},
        "dense_1staff_effort": "low",
        "dense_multistaff_effort": "medium",
        "ghost_model": dense_slot["model"],
        "ghost_thinking_effort": "low",
        "ghost_max_rounds": 1,
        "ghost_hard_errors_only": False,
        "ghost_bar_only": False,
    }
