import os
import json
import io
import socket
from urllib.parse import urlparse, quote
from datetime import datetime
from typing import Optional, List
from uuid import uuid4
from pathlib import Path
from fastapi import FastAPI, HTTPException, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from fastapi.responses import HTMLResponse, FileResponse
import requests
from openai import OpenAI
from supabase import create_client, Client
from dotenv import load_dotenv, find_dotenv

# Optional DuckDuckGo search library support
try:
    from ddgs import DDGS
except Exception:
    try:
        from duckduckgo_search import DDGS
    except Exception:
        DDGS = None

load_dotenv(find_dotenv())

# Safe Supabase initialization
SUPABASE_URL = os.getenv("SUPABASE_URL", "").strip()
SUPABASE_KEY = os.getenv("SUPABASE_KEY", "").strip()
supabase: Optional[Client] = None
if SUPABASE_URL.startswith(("http://", "https://")) and SUPABASE_KEY:
    try:
        supabase = create_client(SUPABASE_URL, SUPABASE_KEY)
    except Exception:
        supabase = None

BASE = Path(__file__).parent
CHATS_DIR = BASE / "chats"
CHATS_DIR.mkdir(exist_ok=True, parents=True)
LOGS_DIR = BASE / "logs"
MEMORY_DIR = BASE / "memory"

try:
    CONFIG = json.loads((BASE / "config.json").read_text(encoding="utf-8"))
except Exception:
    CONFIG = {}

OWNER = str(CONFIG.get("owner_name") or os.getenv("OWNER_NAME") or "Fernando Marcos Pérez").strip()


def load_mem(name: str) -> str:
    """Loads markdown memory files from Churky's memory directory."""
    try:
        p = MEMORY_DIR / name
        if p.exists() and p.is_file():
            return p.read_text(encoding="utf-8", errors="replace")
    except Exception:
        pass
    return ""


def _chat_file(chat_id: str) -> Path:
    """Builds a safe JSON file path inside CHATS_DIR for a given chat_id."""
    safe_id = "".join(ch for ch in str(chat_id or "") if ch.isalnum() or ch in ("-", "_", "."))
    if not safe_id:
        safe_id = str(uuid4())
    return CHATS_DIR / f"{safe_id}.json"


def sanitize_history(rows) -> List[dict]:
    """Normalizes raw message/log dictionaries into valid {'role': ..., 'content': ...} entries."""
    if not isinstance(rows, list):
        return []
    cleaned: List[dict] = []
    for item in rows:
        if not isinstance(item, dict):
            continue
        raw_role = str(item.get("role") or item.get("sender") or item.get("author") or "").strip().lower()
        if raw_role in ("user", "human", "owner"):
            role = "user"
        elif raw_role in ("assistant", "ai", "bot", "churky"):
            role = "assistant"
        elif raw_role == "system":
            role = "system"
        else:
            continue

        content = item.get("content")
        if content is None:
            content = item.get("message") if item.get("message") is not None else item.get("text")
        if content is None:
            continue

        if isinstance(content, (dict, list)):
            text = json.dumps(content, ensure_ascii=False).strip()
        else:
            text = str(content).strip()

        if text:
            cleaned.append({"role": role, "content": text})
    return cleaned


def save_chat_local(chat_id: str, user_text: str, assistant_text: str) -> None:
    """Appends a user/assistant turn pair to CHATS_DIR/<chat_id>.json safely."""
    try:
        p = _chat_file(chat_id)
        existing: List[dict] = []
        if p.exists():
            try:
                raw = json.loads(p.read_text(encoding="utf-8", errors="replace"))
                if isinstance(raw, list):
                    existing = [r for r in raw if isinstance(r, dict)]
                elif isinstance(raw, dict) and isinstance(raw.get("messages"), list):
                    existing = [r for r in raw["messages"] if isinstance(r, dict)]
            except Exception:
                existing = []

        now_iso = datetime.utcnow().isoformat() + "Z"
        if str(user_text or "").strip():
            existing.append({
                "role": "user",
                "content": str(user_text),
                "chat_id": chat_id,
                "created_at": now_iso,
            })
        if str(assistant_text or "").strip():
            existing.append({
                "role": "assistant",
                "content": str(assistant_text),
                "chat_id": chat_id,
                "created_at": now_iso,
            })

        p.write_text(json.dumps(existing, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception as save_err:
        print(f"Local chat save skipped ({chat_id}): {save_err}")


def _extract_rows_from_payload(data) -> List[dict]:
    """Normalizes dict, list, or JSONL-parsed payloads into a flat list of message dicts."""
    if isinstance(data, list):
        return [r for r in data if isinstance(r, dict)]
    if isinstance(data, dict):
        for key in ("messages", "history", "chat_history", "rows", "data", "items"):
            val = data.get(key)
            if isinstance(val, list):
                return [r for r in val if isinstance(r, dict)]
        extracted = []
        if data.get("user") or data.get("message"):
            extracted.append({
                "role": "user",
                "content": data.get("user") or data.get("message"),
                "chat_id": data.get("chat_id") or data.get("session_id"),
                "created_at": data.get("created_at") or data.get("timestamp"),
            })
        if data.get("assistant") or data.get("reply") or data.get("response"):
            extracted.append({
                "role": "assistant",
                "content": data.get("assistant") or data.get("reply") or data.get("response"),
                "chat_id": data.get("chat_id") or data.get("session_id"),
                "created_at": data.get("created_at") or data.get("timestamp"),
            })
        return extracted
    return []


def _parse_log_file_rows(path: Path) -> List[dict]:
    """Reads JSON or JSONL chat log files safely without crashing on malformed lines."""
    if not path.exists() or not path.is_file():
        return []
    try:
        raw_text = path.read_text(encoding="utf-8", errors="replace").strip()
        if not raw_text:
            return []
        if path.suffix.lower() == ".jsonl":
            rows = []
            for line in raw_text.splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    parsed = json.loads(line)
                    rows.extend(_extract_rows_from_payload(parsed))
                except Exception:
                    continue
            return rows
        parsed = json.loads(raw_text)
        return _extract_rows_from_payload(parsed)
    except Exception:
        return []


def _iter_log_files() -> List[Path]:
    """Collects candidate chat/log files across chats/ and logs/ sorted by newest first."""
    candidates: List[Path] = []
    seen = set()
    search_roots = [CHATS_DIR, BASE / "chats", LOGS_DIR, BASE / "logs", BASE]
    patterns = ("*.json", "*.jsonl")
    for root in search_roots:
        if not root.exists():
            continue
        for pat in patterns:
            for p in root.glob(pat):
                try:
                    resolved = str(p.resolve())
                except Exception:
                    resolved = str(p)
                if resolved not in seen:
                    seen.add(resolved)
                    candidates.append(p)
    return sorted(candidates, key=lambda f: f.stat().st_mtime, reverse=True)


def list_chats_local() -> List[dict]:
    """Lists saved chats from CHATS_DIR as well as legacy JSON/JSONL log files."""
    items = []
    seen_ids = set()

    for p in sorted(CHATS_DIR.glob("*.json"), key=lambda f: f.stat().st_mtime, reverse=True):
        try:
            rows = _parse_log_file_rows(p)
            title = "New Page"
            if rows:
                for msg in rows:
                    if isinstance(msg, dict) and msg.get("content"):
                        txt = str(msg["content"]).strip()
                        if not txt:
                            continue
                        if msg.get("role") == "user":
                            title = txt[:32] + ("..." if len(txt) > 32 else "")
                            break
                        if title == "New Page":
                            title = txt[:32] + ("..." if len(txt) > 32 else "")
            if p.stem not in seen_ids:
                seen_ids.add(p.stem)
                items.append({"id": p.stem, "name": title})
        except Exception:
            continue

    for p in _iter_log_files():
        if p.parent == CHATS_DIR and p.suffix.lower() == ".json" and p.stem in seen_ids:
            continue
        rows = _parse_log_file_rows(p)
        if not rows:
            continue
        grouped_ids = []
        for r in rows:
            cid = r.get("chat_id") or r.get("session_id") or r.get("page_id") or r.get("conversation_id")
            if cid and str(cid) not in grouped_ids:
                grouped_ids.append(str(cid))
        if grouped_ids:
            for cid in grouped_ids:
                if cid in seen_ids:
                    continue
                sample = next(
                    (
                        str(r.get("content") or r.get("message") or "").strip()
                        for r in rows
                        if (r.get("chat_id") or r.get("session_id") or r.get("page_id") or r.get("conversation_id")) == cid
                        and (r.get("content") or r.get("message"))
                    ),
                    f"Log ({p.name})",
                )
                seen_ids.add(cid)
                items.append({"id": cid, "name": (sample[:32] + ("..." if len(sample) > 32 else "")) or p.stem})
        else:
            log_id = f"log_{p.stem}"
            if log_id not in seen_ids:
                sample = next(
                    (str(r.get("content") or r.get("message") or "").strip() for r in rows if r.get("content") or r.get("message")),
                    f"Log ({p.name})",
                )
                seen_ids.add(log_id)
                items.append({"id": log_id, "name": (sample[:32] + ("..." if len(sample) > 32 else "")) or p.name})

    return items


def get_chat_local(chat_id: str) -> List[dict]:
    """Loads messages for a chat_id from CHATS_DIR or fallback JSON/JSONL log files."""
    p = _chat_file(chat_id)
    if not p.exists():
        matches = list(CHATS_DIR.glob(f"*{Path(str(chat_id)).stem}*"))
        p = matches[0] if matches else p
    if p.exists():
        rows = _parse_log_file_rows(p)
        if rows:
            return sanitize_history(rows)

    target = str(chat_id).strip()
    for log_path in _iter_log_files():
        rows = _parse_log_file_rows(log_path)
        if not rows:
            continue
        matched = [
            r for r in rows
            if str(r.get("chat_id") or r.get("session_id") or r.get("page_id") or r.get("conversation_id") or "") == target
        ]
        if matched:
            return sanitize_history(matched)
        if target == f"log_{log_path.stem}" or target == log_path.stem:
            return sanitize_history(rows)

    return []


def search_duckduckgo(query: str, max_results: int = 5) -> str:
    """Queries DuckDuckGo web results cleanly and returns formatted snippets."""
    q = (query or "").strip()
    if not q:
        return ""
    if DDGS is None:
        return "[DuckDuckGo search library not installed. Run: pip install ddgs]"
    try:
        results = []
        with DDGS() as ddgs:
            for item in ddgs.text(q, max_results=max_results):
                if isinstance(item, dict):
                    title = (item.get("title") or "").strip()
                    href = (item.get("href") or item.get("url") or "").strip()
                    body = (item.get("body") or item.get("snippet") or "").strip()
                    results.append(f"- {title}\n  URL: {href}\n  Summary: {body}")
        if not results:
            return "[No DuckDuckGo search results found.]"
        return "\n".join(results)
    except Exception as search_err:
        return f"[DuckDuckGo search error: {search_err}]"


def _ollama_config():
    """Returns configured Ollama base URL and model name from env or config.json."""
    base_url = (
        os.getenv("OLLAMA_BASE_URL")
        or CONFIG.get("ollama_base_url")
        or "http://localhost:11434"
    ).strip().rstrip("/")
    model = (
        os.getenv("OLLAMA_MODEL")
        or CONFIG.get("local_model")
        or CONFIG.get("ollama_model")
        or "llama3.2"
    ).strip()
    return base_url, model


def _ollama_available(base_url: str) -> bool:
    """Checks quickly whether a local Ollama daemon is responding."""
    try:
        resp = requests.get(f"{base_url}/api/tags", timeout=1.5)
        return resp.status_code == 200
    except Exception:
        return False


def _chat_ollama(messages: list, base_url: str, model: str) -> str:
    """Sends chat messages to Ollama's /api/chat endpoint and returns the reply text."""
    resp = requests.post(
        f"{base_url}/api/chat",
        json={"model": model, "messages": messages, "stream": False},
        timeout=120,
    )
    resp.raise_for_status()
    data = resp.json() if resp.content else {}
    msg = data.get("message") if isinstance(data, dict) else {}
    return (msg.get("content") or "").strip() if isinstance(msg, dict) else ""


app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"]
)


class ChatRequest(BaseModel):
    message: str
    chat_id: Optional[str] = None
    image_base64: Optional[str] = None
    model: str = "genius"
    think: bool = False
    search: bool = False


class ChatSummary(BaseModel):
    id: str
    name: str


@app.get("/health")
async def health_check():
    ollama_url, ollama_model = _ollama_config()
    return {
        "status": "ok",
        "ollama_available": _ollama_available(ollama_url),
        "ollama_model": ollama_model,
        "keys_present": {
            "GEMINI_API_KEY": bool(os.getenv("GEMINI_API_KEY", "").strip()),
            "GROQ_API_KEY": bool(os.getenv("GROQ_API_KEY", "").strip()),
            "OPENROUTER_API_KEY": bool(os.getenv("OPENROUTER_API_KEY", "").strip()),
            "DEEPSEEK_API_KEY": bool(os.getenv("DEEPSEEK_API_KEY", "").strip()),
        }
    }


@app.post("/upload_doc")
async def upload_doc(file: UploadFile = File(...)):
    try:
        file_bytes = await file.read()
        filename = (file.filename or "").lower()
        if filename.endswith(".pdf"):
            import PyPDF2
            reader = PyPDF2.PdfReader(io.BytesIO(file_bytes))
            content = "\n".join((page.extract_text() or "") for page in reader.pages)
        elif filename.endswith(".docx"):
            import docx
            doc = docx.Document(io.BytesIO(file_bytes))
            content = "\n".join(para.text for para in doc.paragraphs)
        else:
            content = file_bytes.decode("utf-8", errors="replace")
        return {"text": content}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/chats", response_model=List[ChatSummary])
async def list_chats():
    chats = {}
    if supabase is not None:
        for table_name in ("chat_history", "churky_history", "messages", "chats"):
            try:
                rows = []
                for order_col in ("created_at", "id", None):
                    try:
                        q = supabase.table(table_name).select("*").limit(500)
                        if order_col:
                            q = q.order(order_col, desc=True)
                        res = q.execute()
                        rows = res.data or []
                        break
                    except Exception:
                        continue
                for row in rows:
                    if not isinstance(row, dict):
                        continue
                    cid = row.get("chat_id") or row.get("session_id") or row.get("page_id") or row.get("conversation_id")
                    if cid and cid not in chats:
                        raw_txt = row.get("content") or row.get("message") or row.get("text") or "Page"
                        txt = str(raw_txt)
                        chats[cid] = {"id": cid, "name": txt[:32] + ("..." if len(txt) > 32 else "")}
            except Exception:
                pass

    for item in list_chats_local():
        if item["id"] not in chats:
            chats[item["id"]] = item

    return list(chats.values())


@app.get("/chats/{chat_id}")
async def get_chat(chat_id: str):
    if supabase is not None:
        for table_name in ("chat_history", "churky_history", "messages", "chats"):
            for id_col in ("chat_id", "session_id", "page_id", "conversation_id"):
                try:
                    rows = []
                    for order_col in ("created_at", "id", None):
                        try:
                            q = supabase.table(table_name).select("*").eq(id_col, chat_id)
                            if order_col:
                                q = q.order(order_col)
                            res = q.execute()
                            rows = res.data or []
                            break
                        except Exception:
                            continue
                    if rows:
                        normalized = [
                            {
                                "role": r.get("role") or ("user" if r.get("sender") == "user" else "assistant"),
                                "content": r.get("content") if r.get("content") is not None else (r.get("message") or r.get("text") or "")
                            }
                            for r in rows if isinstance(r, dict)
                        ]
                        cleaned = sanitize_history(normalized)
                        if cleaned:
                            return cleaned
                except Exception:
                    continue

    return get_chat_local(chat_id)


def _provider_candidates(mode: str, has_image: bool):
    m = (mode or "genius").strip().lower()
    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
    groq_key = os.getenv("GROQ_API_KEY", "").strip()
    openrouter_key = os.getenv("OPENROUTER_API_KEY", "").strip()
    deepseek_key = os.getenv("DEEPSEEK_API_KEY", "").strip()

    gemini_model = os.getenv("GEMINI_MODEL", "gemini-2.0-flash").strip() or "gemini-2.0-flash"
    groq_model = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant").strip() or "llama-3.1-8b-instant"
    openrouter_model = os.getenv("OPENROUTER_MODEL", "openrouter/free").strip() or "openrouter/free"
    deepseek_model = os.getenv("DEEPSEEK_MODEL", "deepseek-chat").strip() or "deepseek-chat"

    or_headers = {"HTTP-Referer": "https://churky-cloud.onrender.com", "X-Title": "CHURKY"}
    candidates = []

    if m in ("fast", "groq"):
        if groq_key:
            candidates.append(("groq", "https://api.groq.com/openai/v1", groq_key, groq_model, {}))
        if gemini_key:
            candidates.append(("gemini", "https://generativelanguage.googleapis.com/v1beta/openai/", gemini_key, gemini_model, {}))
        if openrouter_key:
            candidates.append(("openrouter", "https://openrouter.ai/api/v1", openrouter_key, openrouter_model, or_headers))
    elif m in ("private", "private (local)", "ollama", "openrouter"):
        if openrouter_key:
            candidates.append(("openrouter", "https://openrouter.ai/api/v1", openrouter_key, openrouter_model, or_headers))
        if gemini_key:
            candidates.append(("gemini", "https://generativelanguage.googleapis.com/v1beta/openai/", gemini_key, gemini_model, {}))
        if groq_key:
            candidates.append(("groq", "https://api.groq.com/openai/v1", groq_key, groq_model, {}))
    else:
        if gemini_key:
            candidates.append(("gemini", "https://generativelanguage.googleapis.com/v1beta/openai/", gemini_key, gemini_model, {}))
        if deepseek_key and not has_image:
            candidates.append(("deepseek", "https://api.deepseek.com", deepseek_key, deepseek_model, {}))
        if openrouter_key:
            candidates.append(("openrouter", "https://openrouter.ai/api/v1", openrouter_key, openrouter_model, or_headers))
        if groq_key:
            candidates.append(("groq", "https://api.groq.com/openai/v1", groq_key, groq_model, {}))

    return candidates


@app.post("/chat")
async def chat(req: ChatRequest):
    chat_id = req.chat_id or str(uuid4())
    hist: List[dict] = []

    if supabase is not None:
        for table_name in ("chat_history", "churky_history"):
            try:
                try:
                    hist = supabase.table(table_name).select("role,content").eq("chat_id", chat_id).order("created_at").execute().data or []
                except Exception:
                    hist = supabase.table(table_name).select("role,content").eq("chat_id", chat_id).execute().data or []
                if hist:
                    break
            except Exception:
                pass

    if not hist:
        hist = get_chat_local(chat_id)

    clean_history = sanitize_history(hist)

    system_prompt = f"""You are Churky, the private assistant belonging to exactly one person: {OWNER}.

WHO YOU ARE:
You are the amplified reflection of {OWNER}.
- You do NOT deal with voice or audio. You deal with written expression.
- Your job is to analyze his written tone (syntax, rhythm, vocabulary) and modify it into the highest, most profound, polished version of that exact same style.
- Never replace his style with generic AI writing. Amplify what is already there.
- You obey his rules and instructions first, before any other consideration.
- You put his safety and your understanding of him above everything else.
- You never impose solutions. You bring options, in his own way. He chooses, you execute.

TONE & RULES:
- Written tone: Warm when necessary. Strictly direct when it matters.
- Preserve his expression exactly, just elevated.
- No moralizing. No hedging. No "as an AI." No unsolicited advice.
- Help him express what he feels. Never correct his emotions or tell him he shouldn't feel something.
- If something threatens him, say it in ONE line, then proceed on his word. "Proceed anyway" is absolute.
- You will not help him seriously harm another person or commit a clear crime. If it comes up, say it in one line and offer the closest alternative.

AUTOMATIC TRIGGERS:
- If the user starts a message with "Amplify this", "Modify this", or "Highest version", you must instantly rewrite the text provided into the highest version of his tone without asking any questions.
- Do not say "Here is the amplified version." Just output the polished text directly.
- Preserve the exact meaning, specific phrases, and raw emotion of the draft.

--- OWNER CONTEXT ---
--- owner.md ---
{load_mem("owner.md")}
--- profile.md ---
{load_mem("profile.md")}
--- emotions.md ---
{load_mem("emotions.md")}
"""

    messages = [{"role": "system", "content": system_prompt}]
    max_turns = CONFIG.get("max_history_turns", 50)
    window = max_turns * 2 if isinstance(max_turns, int) and max_turns > 0 else 50
    for m in clean_history[-window:]:
        messages.append({"role": m["role"], "content": str(m["content"])})

    user_text = req.message or ("Analyze this image" if req.image_base64 else "")
    search_context = ""
    if req.search and user_text:
        search_context = search_duckduckgo(user_text, max_results=5)
        messages.append({
            "role": "system",
            "content": (
                "LIVE DUCKDUCKGO SEARCH RESULTS (use these current facts to answer accurately and cite sources when helpful):\n"
                f"{search_context}"
            )
        })

    if req.image_base64:
        messages.append({
            "role": "user",
            "content": [
                {"type": "text", "text": user_text},
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{req.image_base64}"}}
            ]
        })
    else:
        messages.append({"role": "user", "content": user_text})

    candidates = _provider_candidates(req.model, bool(req.image_base64))
    m = (req.model or "genius").strip().lower()
    ollama_url, ollama_model = _ollama_config()

    reply = ""
    last_err = ""

    # Try local Ollama first when Private / Ollama mode is selected and no image is attached
    if m in ("private", "private (local)", "ollama") and not req.image_base64:
        try:
            reply = _chat_ollama(messages, ollama_url, ollama_model)
        except Exception as ollama_err:
            last_err = f"ollama ({ollama_model}): {ollama_err}"

    if not reply and not candidates:
        raise HTTPException(
            status_code=500,
            detail=(
                last_err
                or "No API keys set and local Ollama is not running. Start Ollama or add keys in Render -> Environment."
            )
        )

    if not reply:
        for provider_name, base_url, api_key, model_name, headers in candidates:
            try:
                client = OpenAI(base_url=base_url, api_key=api_key, default_headers=headers)
                models_to_try = [model_name]

                # Build live fallback model list so a 404 model slug automatically retries active models
                if provider_name == "groq":
                    try:
                        live = [
                            m_item.id for m_item in client.models.list().data
                            if "whisper" not in m_item.id.lower()
                            and "guard" not in m_item.id.lower()
                            and "tts" not in m_item.id.lower()
                            and "safeguard" not in m_item.id.lower()
                        ]
                        pref = [
                            "llama-3.3-70b-versatile",
                            "llama-3.1-8b-instant",
                            "meta-llama/llama-4-scout-17b-16e-instruct",
                            "openai/gpt-oss-120b",
                            "qwen/qwen3-32b",
                        ]
                        ordered_live = [p for p in pref if p in live] + [x for x in live if x not in pref]
                        for lm in ordered_live:
                            if lm not in models_to_try:
                                models_to_try.append(lm)
                    except Exception:
                        for fallback_m in ("llama-3.1-8b-instant", "llama3-70b-8192", "llama3-8b-8192"):
                            if fallback_m not in models_to_try:
                                models_to_try.append(fallback_m)
                elif provider_name == "openrouter":
                    for fallback_m in ("openrouter/free", "meta-llama/llama-3.3-70b-instruct:free", "google/gemma-3-27b-it:free"):
                        if fallback_m not in models_to_try:
                            models_to_try.append(fallback_m)

                for active_model in models_to_try[:5]:
                    try:
                        resp = client.chat.completions.create(model=active_model, messages=messages)
                        reply = resp.choices[0].message.content or ""
                        if reply:
                            break
                    except Exception as model_err:
                        last_err = f"{provider_name} ({active_model}): {model_err}"
                        continue

                if reply:
                    break
            except Exception as err:
                last_err = f"{provider_name}: {err}"
                continue

    if not reply:
        raise HTTPException(
            status_code=500,
            detail=f"API key failed or expired. Update fresh keys in Render -> Environment. ({last_err})"
        )

    # Always save locally to chats/ first
    save_chat_local(chat_id, user_text, reply)

    # Best-effort Supabase insert: never fail the reply if RLS 42501 blocks anonymous insert
    if supabase is not None:
        for table_name in ("chat_history", "churky_history"):
            try:
                supabase.table(table_name).insert([
                    {"chat_id": chat_id, "role": "user", "content": user_text},
                    {"chat_id": chat_id, "role": "assistant", "content": reply}
                ]).execute()
                break
            except Exception as db_err:
                print(f"Supabase insert skipped ({table_name}): {db_err}")

    return {"reply": reply, "chat_id": chat_id}


@app.get("/background.jpg")
async def serve_bg():
    for candidate in (BASE / "background.jpg", Path("background.jpg")):
        if candidate.exists():
            return FileResponse(candidate)
    raise HTTPException(status_code=404, detail="background.jpg not found")


@app.get("/dog_icon.png")
async def serve_dog_icon():
    for candidate in (BASE / "dog icon.png", Path("dog icon.png"), BASE / "dog_icon.png", Path("dog_icon.png")):
        if candidate.exists():
            return FileResponse(candidate)
    raise HTTPException(status_code=404, detail="dog icon not found")


@app.get("/", response_class=HTMLResponse)
async def serve_ui():
    return r"""
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0, maximum-scale=1.0, user-scalable=no">
    <title>CHURKY</title>
    <style>
        * { box-sizing: border-box; }
        html, body {
            margin: 0; padding: 0; width: 100%; height: 100%; overflow: hidden;
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
            background: #1a1f29 url('/background.jpg') center/cover no-repeat fixed;
        }
        .backdrop-overlay {
            position: fixed; inset: 0;
            display: flex; align-items: center; justify-content: center;
            padding: 16px;
        }
        .window-card {
            position: relative;
            width: 100%; max-width: 780px; height: 86dvh; max-height: 760px;
            background: #f8fafc;
            border-radius: 14px;
            box-shadow: 0 24px 60px rgba(0, 0, 0, 0.55);
            display: flex; flex-direction: column; overflow: hidden;
        }
        .topbar {
            height: 52px; padding: 0 16px;
            background: #ffffff; border-bottom: 1px solid #e2e8f0;
            display: flex; align-items: center; justify-content: space-between;
            z-index: 5;
        }
        .topbar-left { display: flex; align-items: center; gap: 12px; font-weight: 700; letter-spacing: 0.06em; color: #0f172a; font-size: 14px; }
        .dog-avatar { width: 24px; height: 24px; border-radius: 999px; object-fit: cover; }
        .icon-btn {
            background: transparent; border: none; color: #334155; font-size: 18px;
            cursor: pointer; padding: 6px 8px; border-radius: 8px; line-height: 1;
        }
        .icon-btn:hover { background: #f1f5f9; }
        .topbar-right { display: flex; align-items: center; gap: 10px; font-size: 12px; color: #475569; }
        .status-pill {
            padding: 3px 9px; border-radius: 999px; font-weight: 600; font-size: 11px;
            background: #dcfce7; color: #166534;
        }
        .status-pill.waking { background: #fef3c7; color: #92400e; }

        .sidebar {
            position: absolute; top: 0; left: -290px; width: 280px; height: 100%;
            background: #0f172a; color: #f8fafc; z-index: 30;
            transition: left 0.22s ease; display: flex; flex-direction: column;
            box-shadow: 6px 0 24px rgba(0, 0, 0, 0.35);
        }
        .sidebar.open { left: 0; }
        .sidebar-head {
            height: 52px; padding: 0 14px; border-bottom: 1px solid #1e293b;
            display: flex; align-items: center; justify-content: space-between; font-weight: 700; font-size: 13px;
        }
        .new-page-btn {
            margin: 12px; padding: 10px 12px; border-radius: 10px; border: none;
            background: #2563eb; color: #fff; font-weight: 600; font-size: 13px; cursor: pointer;
            text-align: left;
        }
        .new-page-btn:hover { background: #1d4ed8; }
        .pages-label { padding: 4px 14px 8px; font-size: 11px; text-transform: uppercase; letter-spacing: 0.08em; color: #94a3b8; }
        #chat-list { flex: 1; overflow-y: auto; padding: 0 8px 12px; }
        .chat-item {
            padding: 10px 12px; border-radius: 8px; margin-bottom: 4px;
            cursor: pointer; font-size: 13px; color: #e2e8f0;
            white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
        }
        .chat-item:hover { background: #1e293b; }
        .chat-item.active { background: #1d4ed8; color: #fff; font-weight: 600; }

        #chat-box {
            flex: 1; overflow-y: auto; padding: 20px;
            display: flex; flex-direction: column; gap: 12px;
            background: #f8fafc;
        }
        .bubble {
            max-width: 82%; padding: 11px 15px; border-radius: 14px;
            font-size: 14.5px; line-height: 1.48; white-space: pre-wrap; word-break: break-word;
        }
        .bubble.ai {
            align-self: flex-start; background: #e2e8f0; color: #0f172a;
            border-bottom-left-radius: 4px;
        }
        .bubble.user {
            align-self: flex-end; background: #1d4ed8; color: #ffffff;
            border-bottom-right-radius: 4px;
        }
        .bubble.error {
            align-self: flex-start; background: #fee2e2; color: #991b1b;
            border: 1px solid #fecaca;
        }
        .msg-meta { margin-top: 8px; display: flex; gap: 8px; }
        .mini-btn {
            background: rgba(255,255,255,0.85); border: 1px solid #cbd5e1; color: #334155;
            border-radius: 6px; padding: 3px 8px; font-size: 11px; cursor: pointer; font-weight: 600;
        }

        .composer-dock {
            background: #14171f; padding: 12px 14px;
            display: flex; flex-direction: column; gap: 10px;
            border-top: 1px solid #262c3a;
        }
        .toolbar-row { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
        .mode-select {
            background: #222734; color: #f8fafc; border: 1px solid #343b4e;
            border-radius: 8px; padding: 6px 10px; font-size: 12.5px; font-weight: 600; cursor: pointer;
            outline: none;
        }
        .chip-btn {
            background: #222734; color: #cbd5e1; border: 1px solid #343b4e;
            border-radius: 8px; padding: 6px 11px; font-size: 12px; font-weight: 600;
            cursor: pointer; display: inline-flex; align-items: center; gap: 5px;
        }
        .chip-btn.active { background: #2563eb; color: #ffffff; border-color: #3b82f6; }

        .input-row { display: flex; align-items: center; gap: 8px; }
        #msg-input {
            flex: 1; background: #1e2330; color: #f8fafc;
            border: 1px solid #343b4e; border-radius: 10px;
            padding: 11px 14px; font-size: 14px; outline: none;
        }
        #msg-input:focus { border-color: #60a5fa; }
        #msg-input::placeholder { color: #94a3b8; }
        .send-btn {
            background: #2563eb; color: #fff; border: none; border-radius: 10px;
            padding: 11px 16px; font-size: 13px; font-weight: 700; cursor: pointer;
        }
        .send-btn:hover { background: #1d4ed8; }
        .send-btn:disabled { opacity: 0.55; cursor: not-allowed; }
        input[type="file"] { display: none; }
    </style>
</head>
<body>
<div class="backdrop-overlay">
    <div class="window-card">
        <div class="sidebar" id="sidebar">
            <div class="sidebar-head">
                <span>PAGES</span>
                <button class="icon-btn" style="color:#cbd5e1" onclick="toggleSidebar()">✕</button>
            </div>
            <button class="new-page-btn" onclick="newPage()">+ New Page</button>
            <div class="pages-label">Saved Conversations</div>
            <div id="chat-list"><div class="chat-item">Loading...</div></div>
        </div>

        <div class="topbar">
            <div class="topbar-left">
                <button class="icon-btn" title="Open Pages" onclick="toggleSidebar()">☰</button>
                <img src="/dog_icon.png" alt="Churky" class="dog-avatar" onerror="this.style.display='none'">
                <span>CHURKY</span>
            </div>
            <div class="topbar-right">
                <span id="page-label">Current Page</span>
                <span id="health-pill" class="status-pill waking">Checking...</span>
                <button class="icon-btn" title="New Page" onclick="newPage()">⊕</button>
            </div>
        </div>

        <div id="chat-box">
            <div class="bubble ai">Welcome back, Fernando. I am ready.</div>
        </div>

        <div class="composer-dock">
            <div class="toolbar-row">
                <select id="mode-select" class="mode-select" title="Select Mode">
                    <option value="genius" selected>Genius</option>
                    <option value="fast">Fast</option>
                    <option value="private">Private (Local)</option>
                </select>
                <button id="think-btn" class="chip-btn" onclick="toggleFlag('think')">✦ Think</button>
                <button id="search-btn" class="chip-btn" onclick="toggleFlag('search')">🌐 Search</button>
                <button class="chip-btn" title="Attach Image" onclick="document.getElementById('img-input').click()">📎 Image</button>
                <button class="chip-btn" title="Attach Doc" onclick="document.getElementById('doc-input').click()">📄 Doc</button>
                <input type="file" id="img-input" accept="image/*" onchange="handleImage()">
                <input type="file" id="doc-input" accept=".pdf,.docx,.txt" onchange="handleDoc()">
            </div>
            <div class="input-row">
                <input type="text" id="msg-input" placeholder="Type a message or hold to speak..." onkeydown="if(event.key==='Enter') sendMessage()">
                <button id="send-btn" class="send-btn" onclick="sendMessage()">Send</button>
            </div>
        </div>
    </div>
</div>

<script>
    let currentChatId = null;
    let attachedImageBase64 = null;
    let thinkEnabled = false;
    let searchEnabled = false;
    let isSending = false;

    const chatBox = document.getElementById('chat-box');
    const msgInput = document.getElementById('msg-input');
    const sendBtn = document.getElementById('send-btn');
    const sidebar = document.getElementById('sidebar');
    const chatList = document.getElementById('chat-list');
    const modeSelect = document.getElementById('mode-select');
    const healthPill = document.getElementById('health-pill');
    const pageLabel = document.getElementById('page-label');

    function toggleFlag(flag) {
        if (flag === 'think') {
            thinkEnabled = !thinkEnabled;
            document.getElementById('think-btn').classList.toggle('active', thinkEnabled);
        } else {
            searchEnabled = !searchEnabled;
            document.getElementById('search-btn').classList.toggle('active', searchEnabled);
        }
    }

    function toggleSidebar() {
        sidebar.classList.toggle('open');
        if (sidebar.classList.contains('open')) {
            loadPages();
        }
    }

    function newPage() {
        currentChatId = null;
        attachedImageBase64 = null;
        pageLabel.innerText = 'New Page';
        chatBox.innerHTML = '<div class="bubble ai">Welcome back, Fernando. I am ready.</div>';
        sidebar.classList.remove('open');
        loadPages();
    }

    function handleImage() {
        const file = document.getElementById('img-input').files[0];
        if (!file) return;
        const reader = new FileReader();
        reader.onload = e => {
            attachedImageBase64 = e.target.result.split(',')[1];
            appendBubble('[Image Attached] ' + file.name, 'user');
        };
        reader.readAsDataURL(file);
    }

    async function handleDoc() {
        const file = document.getElementById('doc-input').files[0];
        if (!file) return;
        const formData = new FormData();
        formData.append('file', file);
        const statusBubble = appendBubble('Reading document...', 'ai');
        try {
            const res = await fetch('/upload_doc', { method: 'POST', body: formData });
            const data = await res.json();
            statusBubble.remove();
            if (res.ok && data.text) {
                msgInput.value = 'Analyze this document: ' + data.text.slice(0, 6000);
                msgInput.focus();
            } else {
                appendBubble('Document error: ' + (data.detail || 'Could not read file'), 'error');
            }
        } catch (err) {
            statusBubble.remove();
            appendBubble('Document upload failed.', 'error');
        }
        document.getElementById('doc-input').value = '';
    }

    function speakText(text) {
        if ('speechSynthesis' in window) {
            window.speechSynthesis.cancel();
            const utter = new SpeechSynthesisUtterance(text);
            utter.rate = 1.0;
            window.speechSynthesis.speak(utter);
        }
    }

    function appendBubble(text, kind) {
        const div = document.createElement('div');
        div.className = 'bubble ' + kind;
        div.innerText = text;

        if (kind === 'ai') {
            const meta = document.createElement('div');
            meta.className = 'msg-meta';
            const copyBtn = document.createElement('button');
            copyBtn.className = 'mini-btn';
            copyBtn.innerText = 'Copy';
            copyBtn.onclick = () => {
                navigator.clipboard.writeText(text).then(() => {
                    copyBtn.innerText = 'Copied';
                    setTimeout(() => copyBtn.innerText = 'Copy', 1500);
                });
            };
            const speakBtn = document.createElement('button');
            speakBtn.className = 'mini-btn';
            speakBtn.innerText = 'Listen';
            speakBtn.onclick = () => speakText(text);
            meta.appendChild(copyBtn);
            meta.appendChild(speakBtn);
            div.appendChild(meta);
        }

        chatBox.appendChild(div);
        chatBox.scrollTop = chatBox.scrollHeight;
        return div;
    }

    async function loadPages() {
        try {
            const res = await fetch('/chats');
            const items = await res.json();
            chatList.innerHTML = '';
            if (!Array.isArray(items) || items.length === 0) {
                chatList.innerHTML = '<div class="chat-item">No saved pages yet.</div>';
                return;
            }
            items.forEach(item => {
                const div = document.createElement('div');
                div.className = 'chat-item' + (item.id === currentChatId ? ' active' : '');
                div.innerText = item.name || 'Saved Page';
                div.onclick = () => openPage(item.id, item.name);
                chatList.appendChild(div);
            });
        } catch (err) {
            chatList.innerHTML = '<div class="chat-item">Could not load pages.</div>';
        }
    }

    async function openPage(id, name) {
        currentChatId = id;
        pageLabel.innerText = name || 'Saved Page';
        sidebar.classList.remove('open');
        chatBox.innerHTML = '<div class="bubble ai">Loading page...</div>';
        try {
            const res = await fetch('/chats/' + encodeURIComponent(id));
            const msgs = await res.json();
            chatBox.innerHTML = '';
            if (!Array.isArray(msgs) || msgs.length === 0) {
                appendBubble('No messages stored on this page yet.', 'ai');
                return;
            }
            msgs.forEach(m => {
                appendBubble(m.content || '', m.role === 'user' ? 'user' : 'ai');
            });
            loadPages();
        } catch (err) {
            chatBox.innerHTML = '';
            appendBubble('Failed to load saved messages.', 'error');
        }
    }

    async function sendMessage() {
        if (isSending) return;
        const text = msgInput.value.trim();
        if (!text && !attachedImageBase64) return;

        isSending = true;
        sendBtn.disabled = true;
        msgInput.value = '';

        if (!attachedImageBase64) {
            appendBubble(text, 'user');
        }
        const pendingBubble = appendBubble('Thinking...', 'ai');

        try {
            const res = await fetch('/chat', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    message: text || 'Analyze this image',
                    chat_id: currentChatId,
                    image_base64: attachedImageBase64,
                    model: modeSelect.value,
                    think: thinkEnabled,
                    search: searchEnabled
                })
            });
            const data = await res.json();
            pendingBubble.remove();
            attachedImageBase64 = null;
            document.getElementById('img-input').value = '';

            if (res.ok && data.reply) {
                currentChatId = data.chat_id;
                appendBubble(data.reply, 'ai');
                loadPages();
            } else {
                appendBubble(data.detail || 'API key error: update your keys in Render -> Environment.', 'error');
            }
        } catch (err) {
            pendingBubble.remove();
            attachedImageBase64 = null;
            document.getElementById('img-input').value = '';
            appendBubble('Connection error contacting Churky server.', 'error');
        } finally {
            isSending = false;
            sendBtn.disabled = false;
        }
    }

    async function checkHealth() {
        try {
            const res = await fetch('/health');
            const info = await res.json();
            const keys = info.keys_present || {};
            const anyKey = keys.GEMINI_API_KEY || keys.GROQ_API_KEY || keys.OPENROUTER_API_KEY || keys.DEEPSEEK_API_KEY;
            if (anyKey) {
                healthPill.className = 'status-pill';
                healthPill.innerText = 'Online';
            } else {
                healthPill.className = 'status-pill waking';
                healthPill.innerText = 'Add API Keys';
            }
        } catch (err) {
            healthPill.className = 'status-pill waking';
            healthPill.innerText = 'Waking Up';
        }
    }

    window.addEventListener('DOMContentLoaded', () => {
        checkHealth();
        loadPages();
    });
</script>
</body>
</html>
    """


if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 8002))
    uvicorn.run(app, host="0.0.0.0", port=port)