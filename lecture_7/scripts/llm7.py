"""Модель для блокнотов и опытов лекции 7.

pick_llm() возвращает (chat, описание). chat(messages, max_tokens=90) -> текст ответа.
Порядок выбора:
  1. сервер с OpenAI-совместимым API: переменные LLM_BASE_URL, LLM_API_KEY, LLM_MODEL,
     или Ollama на OLLAMA_HOST (по умолчанию 127.0.0.1:11434) с моделью AGENT_MODEL или первой из списка;
  2. локальная модель transformers из кэша Hugging Face: LOCAL_MODEL, по умолчанию Qwen/Qwen2.5-0.5B-Instruct;
  3. None: блокнот печатает записанный ответ из data/.
Порождение детерминировано: жадное декодирование на локальной модели, temperature 0 на сервере.
Переменная LLM_BACKEND=server|local|record задаёт выбор явно.
"""
import json, os, urllib.request

LOCAL_MODEL = os.environ.get("LOCAL_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")
OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "127.0.0.1:11434")
_local_cache = {}


def _ollama_models():
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(f"http://{OLLAMA_HOST}/api/tags", timeout=2) as r:
            return sorted(m.get("name") or m.get("model") for m in json.load(r).get("models", []))
    except Exception:
        return []


def server_chat():
    """Чат через OpenAI-совместимый сервер или Ollama. None, если сервера нет."""
    base, key = os.environ.get("LLM_BASE_URL"), os.environ.get("LLM_API_KEY")
    model = os.environ.get("LLM_MODEL")
    if not (base and key):
        names = _ollama_models()
        if not names:
            return None, ""
        base, key = f"http://{OLLAMA_HOST}/v1", "ollama"
        model = os.environ.get("AGENT_MODEL") or next((n for n in names if n.startswith("qwen")), names[0])
    try:
        from openai import OpenAI
        kw = dict(api_key=key, base_url=base, timeout=180, max_retries=0)
        if any(h in base for h in ("127.0.0.1", "localhost")):
            import httpx
            kw["http_client"] = httpx.Client(trust_env=False, timeout=180)
        client = OpenAI(**kw)
    except Exception:
        return None, ""

    def chat(messages, max_tokens=90):
        r = client.chat.completions.create(model=model, messages=messages, temperature=0, max_tokens=max_tokens)
        return (r.choices[0].message.content or "").strip()
    return chat, f"сервер {base}, модель {model}"


def local_chat(name=LOCAL_MODEL):
    """Чат через локальную модель transformers. None, если модели нет в кэше."""
    try:
        if name not in _local_cache:
            import torch
            from transformers import AutoTokenizer, AutoModelForCausalLM
            tok = AutoTokenizer.from_pretrained(name)
            model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float32)
            model.eval()
            _local_cache[name] = (tok, model)
        tok, model = _local_cache[name]
    except Exception:
        return None, ""

    def chat(messages, max_tokens=90):
        import torch
        ids = tok.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt")
        with torch.no_grad():
            out = model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=max_tokens,
                                 do_sample=False, pad_token_id=tok.eos_token_id)
        return tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True).strip()
    return chat, f"локальная модель {name} на процессоре"


def pick_llm():
    choice = os.environ.get("LLM_BACKEND", "")
    if choice == "record":
        return None, "запись: ответы взяты из data/"
    if choice in ("", "server"):
        chat, info = server_chat()
        if chat:
            return chat, info
    if choice in ("", "local"):
        chat, info = local_chat()
        if chat:
            return chat, info
    return None, "модели нет: ответы взяты из записи в data/"
