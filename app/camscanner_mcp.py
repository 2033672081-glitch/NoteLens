"""Official CamScanner Remote MCP + OAuth 2.1 (PKCE + DCR) client for Step 1 Smart-HD PDF Enhancement.

Connects ONLY through CamScanner's documented, sanctioned remote MCP server:
  - MCP Endpoint : https://ai-tools.camscanner.com/mcp (Streamable HTTP, header X-IS-AGENT: general)
  - OAuth Server : https://ai-tools.camscanner.com/.well-known/oauth-authorization-server
  - Scope        : mcp:tools (standard Browser OAuth 2.1 + PKCE S256 + RFC 7591 Dynamic Client Registration)
"""

from __future__ import annotations

import base64
import hashlib
import json
import re
import secrets
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

from app.paths import get_hd_export_dir

PROJECT_ROOT = Path(__file__).resolve().parent.parent
_OAUTH_STORE_PATH = PROJECT_ROOT / "outputs" / "camscanner_oauth.json"
_TOOLS_CACHE_PATH = PROJECT_ROOT / "outputs" / "camscanner_tools_cache.json"
_HD_EXPORT_DIR = get_hd_export_dir()

MCP_ENDPOINT = "https://ai-tools.camscanner.com/mcp"
OAUTH_ISSUER = "https://ai-tools.camscanner.com"
OAUTH_AUTHORIZE_URL = "https://ai-tools.camscanner.com/oauth/authorize"
OAUTH_TOKEN_URL = "https://ai-tools.camscanner.com/oauth/token"
OAUTH_REGISTER_URL = "https://ai-tools.camscanner.com/oauth/register"
OAUTH_SCOPE = "mcp:tools"

_LOCK = threading.Lock()
_PENDING_STATES: dict[str, dict[str, Any]] = {}
_ENHANCED_FILES: dict[str, dict[str, Any]] = {}


class CamScannerError(RuntimeError):
    """User-facing CamScanner OAuth or MCP error."""


def _load_store() -> dict[str, Any]:
    if not _OAUTH_STORE_PATH.is_file():
        return {}
    try:
        data = json.loads(_OAUTH_STORE_PATH.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _save_store(data: dict[str, Any]) -> None:
    _OAUTH_STORE_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = _OAUTH_STORE_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(_OAUTH_STORE_PATH)


def _load_tools_cache() -> list[dict[str, Any]]:
    if not _TOOLS_CACHE_PATH.is_file():
        return []
    try:
        data = json.loads(_TOOLS_CACHE_PATH.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except Exception:
        return []


def _save_tools_cache(tools: list[dict[str, Any]]) -> None:
    _TOOLS_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = _TOOLS_CACHE_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(tools, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(_TOOLS_CACHE_PATH)


def _http_request(
    url: str,
    *,
    method: str = "GET",
    headers: dict[str, str] | None = None,
    data: bytes | None = None,
    timeout: int = 60,
) -> tuple[int, dict[str, str], bytes]:
    req = urllib.request.Request(url, method=method, headers=headers or {}, data=data)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return int(resp.status), {k.lower(): v for k, v in resp.headers.items()}, resp.read()
    except urllib.error.HTTPError as e:
        return int(e.code), {k.lower(): v for k, v in e.headers.items()}, e.read()
    except urllib.error.URLError as e:
        raise CamScannerError(f"无法连接扫描全能王官方服务（网络异常）：{e.reason}") from e


def _ensure_registered_client(callback_url: str) -> str:
    """RFC 7591 Dynamic Client Registration (cached per callback_url)."""
    with _LOCK:
        store = _load_store()
        if store.get("client_id") and store.get("redirect_uri") == callback_url:
            return str(store["client_id"])

    payload = json.dumps({
        "client_name": "NoteLens",
        "redirect_uris": [callback_url],
        "grant_types": ["authorization_code", "refresh_token"],
        "response_types": ["code"],
        "token_endpoint_auth_method": "none",
        "scope": OAUTH_SCOPE,
    }).encode("utf-8")
    st, _, body = _http_request(
        OAUTH_REGISTER_URL,
        method="POST",
        headers={"Content-Type": "application/json", "Accept": "application/json"},
        data=payload,
        timeout=20,
    )
    if st not in (200, 201):
        raise CamScannerError(f"扫描全能王 OAuth 客户端注册失败（HTTP {st}）：{body.decode('utf-8', 'replace')[:300]}")
    try:
        reg = json.loads(body.decode("utf-8"))
    except Exception as e:
        raise CamScannerError(f"扫描全能王 OAuth 注册返回非 JSON：{e}") from e
    cid = str(reg.get("client_id") or "").strip()
    if not cid:
        raise CamScannerError("扫描全能王 OAuth 注册未返回 client_id")
    with _LOCK:
        store = _load_store()
        store["client_id"] = cid
        store["redirect_uri"] = callback_url
        _save_store(store)
    return cid


def start_oauth_login(callback_url: str) -> dict[str, Any]:
    """Create PKCE S256 challenge & return official CamScanner OAuth authorization URL."""
    client_id = _ensure_registered_client(callback_url)
    code_verifier = secrets.token_urlsafe(48)
    digest = hashlib.sha256(code_verifier.encode("ascii")).digest()
    code_challenge = base64.urlsafe_b64encode(digest).decode("ascii").rstrip("=")
    state = secrets.token_urlsafe(24)

    with _LOCK:
        # Prune stale pending states older than 15 minutes
        now = time.time()
        for k in list(_PENDING_STATES.keys()):
            if now - float(_PENDING_STATES[k].get("created_at", 0)) > 900:
                _PENDING_STATES.pop(k, None)
        _PENDING_STATES[state] = {
            "code_verifier": code_verifier,
            "client_id": client_id,
            "redirect_uri": callback_url,
            "created_at": now,
        }

    params = {
        "response_type": "code",
        "client_id": client_id,
        "redirect_uri": callback_url,
        "scope": OAUTH_SCOPE,
        "state": state,
        "code_challenge": code_challenge,
        "code_challenge_method": "S256",
        "resource": MCP_ENDPOINT,
    }
    auth_url = f"{OAUTH_AUTHORIZE_URL}?{urllib.parse.urlencode(params)}"
    return {"auth_url": auth_url, "state": state, "client_id": client_id}


def finish_oauth_callback(code: str, state: str) -> dict[str, Any]:
    """Exchange OAuth authorization code + PKCE verifier for access_token & refresh_token."""
    with _LOCK:
        pend = _PENDING_STATES.pop(state, None)
    if not pend:
        raise CamScannerError("授权会话已过期或无效，请回到软件重新点击「登录扫描全能王」。")

    form_base = {
        "grant_type": "authorization_code",
        "code": code,
        "redirect_uri": pend["redirect_uri"],
        "client_id": pend["client_id"],
        "code_verifier": pend["code_verifier"],
    }
    # Try with RFC 8707 `resource` parameter first, then fallback without it
    tok_obj = None
    last_err = ""
    for include_res in (True, False):
        form = dict(form_base)
        if include_res:
            form["resource"] = MCP_ENDPOINT
        st, _, body = _http_request(
            OAUTH_TOKEN_URL,
            method="POST",
            headers={
                "Content-Type": "application/x-www-form-urlencoded",
                "Accept": "application/json",
            },
            data=urllib.parse.urlencode(form).encode("utf-8"),
            timeout=25,
        )
        if st == 200:
            try:
                tok_obj = json.loads(body.decode("utf-8"))
                break
            except Exception as e:
                last_err = str(e)
        else:
            last_err = f"HTTP {st}: {body.decode('utf-8', 'replace')[:300]}"
    if not tok_obj or not tok_obj.get("access_token"):
        raise CamScannerError(f"换取扫描全能王访问令牌失败：{last_err}")

    now = time.time()
    expires_in = int(tok_obj.get("expires_in") or 3600)
    with _LOCK:
        store = _load_store()
        store["client_id"] = pend["client_id"]
        store["redirect_uri"] = pend["redirect_uri"]
        store["access_token"] = str(tok_obj["access_token"])
        if tok_obj.get("refresh_token"):
            store["refresh_token"] = str(tok_obj["refresh_token"])
        store["token_type"] = str(tok_obj.get("token_type") or "Bearer")
        store["scope"] = str(tok_obj.get("scope") or OAUTH_SCOPE)
        store["expires_at"] = now + max(60, expires_in - 60)
        store["connected_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        _save_store(store)

    # Immediately discover official CamScanner MCP tools and cache them
    tools: list[dict[str, Any]] = []
    tools_err = ""
    try:
        tools = mcp_list_tools(force_refresh=True)
    except Exception as e:
        tools_err = str(e)

    return {
        "connected": True,
        "tools_count": len(tools),
        "tool_names": [str(t.get("name") or "") for t in tools],
        "tools_err": tools_err,
    }


def _refresh_access_token(store: dict[str, Any]) -> str:
    rt = str(store.get("refresh_token") or "").strip()
    cid = str(store.get("client_id") or "").strip()
    if not rt or not cid:
        raise CamScannerError("扫描全能王授权已过期，请点击「登录扫描全能王」重新授权。")
    form = {
        "grant_type": "refresh_token",
        "refresh_token": rt,
        "client_id": cid,
        "resource": MCP_ENDPOINT,
    }
    st, _, body = _http_request(
        OAUTH_TOKEN_URL,
        method="POST",
        headers={
            "Content-Type": "application/x-www-form-urlencoded",
            "Accept": "application/json",
        },
        data=urllib.parse.urlencode(form).encode("utf-8"),
        timeout=25,
    )
    if st != 200:
        raise CamScannerError(f"扫描全能王自动续期失败（HTTP {st}），请重新授权登录。")
    tok_obj = json.loads(body.decode("utf-8"))
    if not tok_obj.get("access_token"):
        raise CamScannerError("扫描全能王续期未返回有效令牌，请重新授权登录。")
    expires_in = int(tok_obj.get("expires_in") or 3600)
    with _LOCK:
        cur = _load_store()
        cur["access_token"] = str(tok_obj["access_token"])
        if tok_obj.get("refresh_token"):
            cur["refresh_token"] = str(tok_obj["refresh_token"])
        cur["expires_at"] = time.time() + max(60, expires_in - 60)
        _save_store(cur)
        return cur["access_token"]


def ensure_valid_token() -> str:
    store = _load_store()
    tok = str(store.get("access_token") or "").strip()
    if not tok:
        raise CamScannerError("尚未连接扫描全能王账号，请先点击「登录扫描全能王（官方授权）」。")
    if time.time() >= float(store.get("expires_at") or 0):
        return _refresh_access_token(store)
    return tok


def logout() -> None:
    with _LOCK:
        store = _load_store()
        for k in ("access_token", "refresh_token", "expires_at", "connected_at"):
            store.pop(k, None)
        _save_store(store)
        if _TOOLS_CACHE_PATH.is_file():
            try:
                _TOOLS_CACHE_PATH.unlink()
            except Exception:
                pass


def get_status() -> dict[str, Any]:
    store = _load_store()
    has_tok = bool(store.get("access_token"))
    has_rt = bool(store.get("refresh_token"))
    exp = float(store.get("expires_at") or 0)
    expired = bool(has_tok and time.time() >= exp)
    tools = _load_tools_cache()
    return {
        "connected": bool(has_tok and (not expired or has_rt)),
        "has_refresh_token": has_rt,
        "expired": expired,
        "connected_at": store.get("connected_at") or "",
        "tools_count": len(tools),
        "tool_names": [str(t.get("name") or "") for t in tools],
    }


def _parse_mcp_response(content_type: str, raw_body: bytes) -> dict[str, Any]:
    """Parse Streamable HTTP MCP response (either plain JSON or text/event-stream SSE)."""
    text = raw_body.decode("utf-8", "replace").strip()
    if not text:
        return {}
    if "text/event-stream" in content_type.lower() or text.startswith("event:") or text.startswith("data:"):
        last_obj: dict[str, Any] = {}
        for line in text.splitlines():
            s = line.strip()
            if not s.startswith("data:"):
                continue
            chunk = s[5:].strip()
            if not chunk or chunk == "[DONE]":
                continue
            try:
                obj = json.loads(chunk)
                if isinstance(obj, dict):
                    last_obj = obj
                    if "result" in obj or "error" in obj:
                        return obj
            except Exception:
                continue
        return last_obj
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else {"raw": text}
    except Exception as e:
        raise CamScannerError(f"扫描全能王 MCP 返回了无法解析的内容：{text[:300]}") from e


class _McpSession:
    """Short-lived Streamable HTTP MCP session against https://ai-tools.camscanner.com/mcp."""

    def __init__(self, token: str):
        self.token = token
        self.session_id: str | None = None
        self._rpc_id = 0

    def _headers(self) -> dict[str, str]:
        h = {
            "Authorization": f"Bearer {self.token}",
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
            "X-IS-AGENT": "general",
        }
        if self.session_id:
            h["Mcp-Session-Id"] = self.session_id
        return h

    def rpc(self, method: str, params: dict[str, Any] | None = None, *, notify: bool = False, timeout: int = 120) -> dict[str, Any]:
        payload: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if not notify:
            self._rpc_id += 1
            payload["id"] = self._rpc_id
        if params is not None:
            payload["params"] = params

        st, hdrs, body = _http_request(
            MCP_ENDPOINT,
            method="POST",
            headers=self._headers(),
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            timeout=timeout,
        )
        sid = hdrs.get("mcp-session-id")
        if sid:
            self.session_id = sid
        if st == 401:
            raise CamScannerError("扫描全能王授权失效（401），请重新登录授权。")
        if notify and st in (200, 202, 204):
            return {}
        if st not in (200, 201, 202):
            raise CamScannerError(f"扫描全能王 MCP 请求 {method} 失败（HTTP {st}）：{body.decode('utf-8', 'replace')[:400]}")
        parsed = _parse_mcp_response(hdrs.get("content-type", ""), body)
        if "error" in parsed and parsed["error"]:
            err = parsed["error"]
            msg = err.get("message") if isinstance(err, dict) else str(err)
            raise CamScannerError(f"扫描全能王工具返回错误：{msg}")
        return parsed.get("result") if isinstance(parsed.get("result"), dict) else parsed

    def open(self) -> None:
        self.rpc(
            "initialize",
            {
                "protocolVersion": "2025-03-26",
                "capabilities": {},
                "clientInfo": {"name": "notelens", "version": "1.0.0"},
            },
            timeout=30,
        )
        self.rpc("notifications/initialized", notify=True, timeout=15)


def mcp_list_tools(*, force_refresh: bool = False) -> list[dict[str, Any]]:
    if not force_refresh:
        cached = _load_tools_cache()
        if cached:
            return cached
    token = ensure_valid_token()
    sess = _McpSession(token)
    sess.open()
    res = sess.rpc("tools/list", {}, timeout=30)
    tools = res.get("tools") if isinstance(res, dict) else []
    if not isinstance(tools, list):
        tools = []
    _save_tools_cache(tools)
    return tools


def _extract_urls_and_b64_from_mcp_result(res: dict[str, Any]) -> tuple[list[str], list[tuple[str, bytes]]]:
    """Extract downloadable URLs and inline base64 blobs from any MCP `tools/call` result."""
    urls: list[str] = []
    blobs: list[tuple[str, bytes]] = []
    seen_u: set[str] = set()

    def _scan_text(txt: str) -> None:
        for m in re.findall(r"https?://[^\s\"'<>)\]]+", txt):
            u = m.rstrip(".,;:")
            if u not in seen_u:
                seen_u.add(u)
                urls.append(u)

    def _walk(obj: Any) -> None:
        if isinstance(obj, str):
            _scan_text(obj)
        elif isinstance(obj, list):
            for it in obj:
                _walk(it)
        elif isinstance(obj, dict):
            if obj.get("type") == "image" and obj.get("data"):
                try:
                    blobs.append((str(obj.get("mimeType") or "image/png"), base64.b64decode(obj["data"])))
                except Exception:
                    pass
            elif obj.get("type") == "resource" and isinstance(obj.get("resource"), dict):
                r = obj["resource"]
                if r.get("blob"):
                    try:
                        blobs.append((str(r.get("mimeType") or "application/pdf"), base64.b64decode(r["blob"])))
                    except Exception:
                        pass
                if r.get("uri"):
                    _scan_text(str(r["uri"]))
            for v in obj.values():
                _walk(v)

    _walk(res)
    return urls, blobs


def _pick_tool_by_keywords(tools: list[dict[str, Any]], keywords: tuple[str, ...]) -> dict[str, Any] | None:
    best: tuple[int, dict[str, Any]] | None = None
    for t in tools:
        name = str(t.get("name") or "").lower()
        desc = str(t.get("description") or "").lower()
        score = 0
        for kw in keywords:
            if kw in name:
                score += 5
            elif kw in desc:
                score += 2
        if score > 0 and (best is None or score > best[0]):
            best = (score, t)
    return best[1] if best else None


def _fill_tool_args_for_file(
    tool: dict[str, Any],
    *,
    file_b64: str,
    filename: str,
    mime: str,
    file_url: str = "",
    file_id: str = "",
    instruction: str = "请将此乐谱按智能高清模式处理（去阴影、白底黑字高清增强），输出高清 PDF",
) -> dict[str, Any]:
    """Dynamically populate an MCP tool's JSON inputSchema arguments for smart-HD enhancement."""
    schema = tool.get("inputSchema") or {}
    props = schema.get("properties") if isinstance(schema, dict) else {}
    if not isinstance(props, dict):
        props = {}
    args: dict[str, Any] = {}
    for pname, pdef in props.items():
        pl = pname.lower()
        pdesc = str((pdef or {}).get("description") or "").lower()
        enum_vals = (pdef or {}).get("enum") if isinstance(pdef, dict) else None
        if any(k in pl for k in ("base64", "content", "file_data", "image_data", "data")):
            args[pname] = file_b64
        elif "url" in pl and file_url:
            args[pname] = file_url
        elif ("file_id" in pl or "doc_id" in pl or pl == "id") and file_id:
            args[pname] = file_id
        elif any(k in pl for k in ("filename", "file_name", "name", "title")):
            args[pname] = filename
        elif "mime" in pl or "content_type" in pl:
            args[pname] = mime
        elif any(k in pl for k in ("format", "output_type", "export")):
            if enum_vals and "pdf" in [str(v).lower() for v in enum_vals]:
                args[pname] = next(v for v in enum_vals if str(v).lower() == "pdf")
            else:
                args[pname] = "pdf"
        elif any(k in pl for k in ("mode", "filter", "enhance", "style", "effect")):
            if isinstance(enum_vals, list) and enum_vals:
                picked = None
                for pref in ("smart_hd", "hd", "magic", "enhance", "shadow", "智能高清", "高清", "增强"):
                    for v in enum_vals:
                        if pref in str(v).lower():
                            picked = v
                            break
                    if picked is not None:
                        break
                args[pname] = picked if picked is not None else enum_vals[0]
            else:
                args[pname] = "smart_hd"
        elif any(k in pl for k in ("prompt", "instruction", "query", "message", "task")):
            args[pname] = instruction
        elif "crop" in pl or "dewarp" in pl or "shadow" in pl or "hd" in pl:
            if isinstance(pdef, dict) and pdef.get("type") == "boolean":
                args[pname] = True
            elif isinstance(pdef, dict) and pdef.get("type") == "integer":
                args[pname] = 1
        elif "file" in pl and "base64" in pdesc:
            args[pname] = file_b64
    return args


def _images_to_pdf_bytes(img_blobs: list[bytes]) -> bytes:
    """Losslessly wrap enhanced page images back into a clean multi-page PDF via PyMuPDF."""
    import pymupdf

    doc = pymupdf.open()
    for raw in img_blobs:
        pix = pymupdf.Pixmap(raw)
        page = doc.new_page(width=pix.width, height=pix.height)
        page.insert_image(page.rect, stream=raw)
    out = doc.tobytes(deflate=True)
    doc.close()
    return out


def _slice_pdf_by_pages_spec(pdf_bytes: bytes, pages_spec: str) -> tuple[bytes, list[int], int]:
    """Extract ONLY the requested 1-based page numbers (e.g. '1-10', '2,4-6') into a clean sub-PDF.
    Returns (sub_pdf_bytes, selected_1based_pages, original_total_pages)."""
    import pymupdf
    from app.score_roster import parse_page_spec

    doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    total = len(doc)
    spec = str(pages_spec or "").strip()
    if not spec:
        doc.close()
        return pdf_bytes, list(range(1, total + 1)), total
    wanted = parse_page_spec(spec, total)
    if not wanted:
        doc.close()
        raise CamScannerError(f"页码范围「{spec}」在当前 {total} 页 PDF 中无有效页码。")
    if wanted == list(range(1, total + 1)):
        doc.close()
        return pdf_bytes, wanted, total
    doc.select([p - 1 for p in wanted])
    sub_bytes = doc.tobytes(deflate=True)
    doc.close()
    return sub_bytes, wanted, total


def _extract_mcp_json(res: dict[str, Any], tool_name: str) -> dict[str, Any]:
    """Extract structured JSON object from an MCP `tools/call` response and raise on `isError`."""
    if not isinstance(res, dict):
        raise CamScannerError(f"工具 {tool_name} 返回异常格式：{res!r}")
    if res.get("isError"):
        texts = [
            str(c.get("text") or "")
            for c in (res.get("content") or [])
            if isinstance(c, dict) and c.get("text")
        ]
        err_msg = " ".join(texts).strip() or json.dumps(res, ensure_ascii=False)[:300]
        raise CamScannerError(f"扫描全能王 {tool_name} 返回错误：{err_msg}")
    sc = res.get("structuredContent")
    if isinstance(sc, dict) and sc:
        return sc
    for c in (res.get("content") or []):
        if isinstance(c, dict) and c.get("type") == "text" and c.get("text"):
            txt = str(c["text"]).strip()
            try:
                obj = json.loads(txt)
                if isinstance(obj, dict):
                    return obj
            except Exception:
                pass
    return res


def _mcp_upload_bytes(sess: _McpSession, data: bytes, filename: str, content_type: str) -> str:
    """Official CamScanner MCP 3-step direct upload: create_upload -> HTTP PUT -> complete_upload."""
    sha = hashlib.sha256(data).hexdigest()
    cu_res = sess.rpc(
        "tools/call",
        {
            "name": "create_upload",
            "arguments": {
                "content_length": len(data),
                "content_type": content_type,
                "filename": filename,
                "sha256": sha,
                "timeout_sec": 60,
            },
        },
        timeout=60,
    )
    cu = _extract_mcp_json(cu_res, "create_upload")
    upload_id = str(cu.get("upload_id") or "").strip()
    upload_url = str(cu.get("upload_url") or "").strip()
    put_headers = dict(cu.get("headers") or {}) if isinstance(cu.get("headers"), dict) else {}
    if not upload_id or not upload_url:
        raise CamScannerError(f"create_upload 未返回有效的 upload_id/upload_url：{json.dumps(cu, ensure_ascii=False)[:300]}")
    if not any(k.lower() == "content-type" for k in put_headers):
        put_headers["Content-Type"] = content_type
    put_headers["Content-Length"] = str(len(data))

    st_put, _, put_body = _http_request(
        upload_url,
        method="PUT",
        headers=put_headers,
        data=data,
        timeout=180,
    )
    if st_put not in (200, 201, 204):
        raise CamScannerError(
            f"文件直传扫描全能王失败（HTTP {st_put}）：{put_body.decode('utf-8', 'replace')[:300]}"
        )

    comp_res = sess.rpc(
        "tools/call",
        {
            "name": "complete_upload",
            "arguments": {"upload_id": upload_id, "timeout_sec": 60},
        },
        timeout=60,
    )
    comp = _extract_mcp_json(comp_res, "complete_upload")
    fid = str(comp.get("file_id") or "").strip()
    if not fid:
        raise CamScannerError(f"complete_upload 未返回 file_id：{json.dumps(comp, ensure_ascii=False)[:300]}")
    return fid


def _download_from_mcp_result(sess: _McpSession, obj: dict[str, Any], label: str) -> bytes:
    """Download binary result from `download_url` or via `download_file(file_id)`."""
    dl_url = str(obj.get("download_url") or "").strip()
    if not dl_url and obj.get("file_id"):
        df_res = sess.rpc(
            "tools/call",
            {
                "name": "download_file",
                "arguments": {"file_id": str(obj["file_id"]), "output_mode": "file_id", "timeout_sec": 120},
            },
            timeout=120,
        )
        df = _extract_mcp_json(df_res, "download_file")
        dl_url = str(df.get("download_url") or "").strip()
    if not dl_url:
        raise CamScannerError(f"{label} 未返回可下载链接：{json.dumps(obj, ensure_ascii=False)[:300]}")
    st_d, _, dl_bytes = _http_request(dl_url, timeout=180)
    if st_d != 200 or not dl_bytes:
        raise CamScannerError(f"下载{label}失败（HTTP {st_d}）。")
    return dl_bytes


def _normalize_pdf_page_size(pdf_bytes: bytes, target_long_pt: float = 842.0) -> bytes:
    """Losslessly normalize oversized CamScanner PDF page rects (e.g. 2200x3000 pt) back to standard
    A4-scale physical points (long edge 842 pt) without re-compressing or downsampling embedded HD images."""
    try:
        import pymupdf
        src = pymupdf.open(stream=pdf_bytes, filetype="pdf")
        try:
            needs_norm = any(max(float(p.rect.width), float(p.rect.height)) > 1200.0 for p in src)
            if not needs_norm:
                return pdf_bytes
            dst = pymupdf.open()
            try:
                for i in range(len(src)):
                    rect = src[i].rect
                    pw = max(1.0, float(rect.width))
                    ph = max(1.0, float(rect.height))
                    long_pt = max(pw, ph)
                    if long_pt > 1200.0:
                        sc = float(target_long_pt) / long_pt
                        nw, nh = pw * sc, ph * sc
                    else:
                        nw, nh = pw, ph
                    np = dst.new_page(width=nw, height=nh)
                    np.show_pdf_page(np.rect, src, i)
                return dst.tobytes(garbage=2, deflate=True)
            finally:
                dst.close()
        finally:
            src.close()
    except Exception:
        return pdf_bytes


def enhance_file_with_camscanner(
    file_bytes: bytes,
    filename: str,
    *,
    pages_spec: str = "",
    public_upload_url: str = "",
) -> dict[str, Any]:
    """Official CamScanner MCP Smart-HD pipeline:
      1. Slice PDF locally to user's selected `pages_spec` (no wasted pages/quota).
      2. Direct upload via `create_upload` -> HTTP PUT -> `complete_upload` -> `file_id`.
      3. PDF -> `convert_pdf_to_images` -> per-page `file_ids` (single image skips this).
      4. Enhance every page concurrently with `image_hd` (official 超级滤镜/智能高清).
      5. Merge enhanced images via `convert_images_to_pdf` -> download HD PDF -> save locally."""
    from concurrent.futures import ThreadPoolExecutor
    import pymupdf

    t0 = time.time()
    ext = Path(filename).suffix.lower()
    is_pdf = ext == ".pdf"
    selected_pages: list[int] = [1]
    orig_total_pages = 1
    pre_sliced = False
    clean_spec = str(pages_spec or "").strip()
    if is_pdf:
        file_bytes, selected_pages, orig_total_pages = _slice_pdf_by_pages_spec(file_bytes, clean_spec)
        pre_sliced = bool(clean_spec and len(selected_pages) < orig_total_pages)

    token = ensure_valid_token()
    sess = _McpSession(token)
    sess.open()

    mime = "application/pdf" if is_pdf else ("image/png" if ext == ".png" else "image/jpeg")
    upload_name = Path(filename).name or ("score.pdf" if is_pdf else "score.png")

    # Step 1: Direct upload
    src_file_id = _mcp_upload_bytes(sess, file_bytes, upload_name, mime)

    # Step 2: Obtain per-page image file_ids
    if is_pdf:
        p2i_res = sess.rpc(
            "tools/call",
            {
                "name": "convert_pdf_to_images",
                "arguments": {"file_id": src_file_id, "timeout_sec": 180},
            },
            timeout=180,
        )
        p2i = _extract_mcp_json(p2i_res, "convert_pdf_to_images")
        page_file_ids = [str(x) for x in (p2i.get("file_ids") or []) if str(x).strip()]
        if not page_file_ids:
            raise CamScannerError(f"PDF 拆图未返回页面 file_ids：{json.dumps(p2i, ensure_ascii=False)[:300]}")
    else:
        page_file_ids = [src_file_id]

    # Step 3: Enhance each page via `image_hd` (official 超级滤镜/智能高清), up to 3 concurrent workers
    def _enhance_one_page(idx_pid: tuple[int, str]) -> tuple[int, str]:
        p_idx, pid = idx_pid
        # Each worker uses its own MCP session so concurrent calls never race on session state
        w_sess = _McpSession(token)
        w_sess.open()
        hd_res = w_sess.rpc(
            "tools/call",
            {
                "name": "image_hd",
                "arguments": {
                    "file_id": pid,
                    "output_mode": "file_id",
                },
            },
            timeout=180,
        )
        hd = _extract_mcp_json(hd_res, f"image_hd(第{p_idx + 1}页)")
        out_fid = str(hd.get("file_id") or "").strip()
        if not out_fid:
            raise CamScannerError(f"第 {p_idx + 1} 页智能高清未返回 file_id")
        return p_idx, out_fid

    if len(page_file_ids) == 1:
        hd_file_ids = [_enhance_one_page((0, page_file_ids[0]))[1]]
    else:
        workers = min(3, len(page_file_ids))
        with ThreadPoolExecutor(max_workers=workers) as ex:
            pairs = list(ex.map(_enhance_one_page, list(enumerate(page_file_ids))))
        pairs.sort(key=lambda x: x[0])
        hd_file_ids = [fid for _, fid in pairs]

    # Step 4: Merge enhanced images back into a single HD PDF and download
    if len(hd_file_ids) == 1:
        pdf_res = sess.rpc(
            "tools/call",
            {
                "name": "convert_image_to_pdf",
                "arguments": {
                    "file_id": hd_file_ids[0],
                    "output_mode": "file_id",
                    "timeout_sec": 120,
                    "title": Path(filename).stem,
                },
            },
            timeout=120,
        )
        pdf_obj = _extract_mcp_json(pdf_res, "convert_image_to_pdf")
    else:
        pdf_res = sess.rpc(
            "tools/call",
            {
                "name": "convert_images_to_pdf",
                "arguments": {
                    "file_ids": hd_file_ids,
                    "output_mode": "file_id",
                    "timeout_sec": 180,
                },
            },
            timeout=180,
        )
        pdf_obj = _extract_mcp_json(pdf_res, "convert_images_to_pdf")

    out_pdf_bytes = _download_from_mcp_result(sess, pdf_obj, "智能高清 PDF")
    out_pdf_bytes = _normalize_pdf_page_size(out_pdf_bytes, target_long_pt=842.0)

    try:
        d_chk = pymupdf.open(stream=out_pdf_bytes, filetype="pdf")
        out_pages = len(d_chk)
        d_chk.close()
    except Exception:
        out_pages = len(hd_file_ids)

    _HD_EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    stem = re.sub(r'[\\/:*?"<>|]+', "_", Path(filename).stem).strip("_") or "score"
    stamp = time.strftime("%Y%m%d_%H%M%S")
    page_tag = ""
    if pre_sliced and clean_spec:
        safe_spec = re.sub(r"[^0-9,\-]+", "", clean_spec)
        if safe_spec:
            page_tag = f"_p{safe_spec}"
    out_name = f"{stem}{page_tag}_智能高清_{stamp}.pdf"
    out_path = _HD_EXPORT_DIR / out_name
    out_path.write_bytes(out_pdf_bytes)

    fid = secrets.token_hex(8)
    rec = {
        "file_id": fid,
        "filename": out_name,
        "path": str(out_path),
        "size_bytes": len(out_pdf_bytes),
        "page_count": out_pages,
        "selected_pages": selected_pages,
        "orig_total_pages": orig_total_pages,
        "source_pages_spec": clean_spec,
        "pre_sliced": pre_sliced,
        "elapsed_sec": round(time.time() - t0, 1),
        "tool_used": "create_upload -> convert_pdf_to_images -> image_hd -> convert_images_to_pdf",
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    with _LOCK:
        _ENHANCED_FILES[fid] = rec
    return rec


def get_enhanced_file(file_id: str) -> dict[str, Any] | None:
    with _LOCK:
        rec = _ENHANCED_FILES.get(file_id)
    if rec and Path(rec["path"]).is_file():
        return rec
    return None
