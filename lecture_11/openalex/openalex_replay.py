"""Запуск openalex_server.py с записанными ответами OpenAlex.

Режимы задаются переменной окружения OPENALEX_MODE:
  replay (по умолчанию) — ответы берутся из data/openalex_cache.json, сеть не нужна;
  record — запрос идёт в OpenAlex, ответ дописывается в кэш;
  live   — запрос идёт в OpenAlex, кэш не трогается.
Код сервера не меняется: подменяется только функция get, через которую сервер обращается к сервису.
"""
import datetime
import http
import json
import os
import pathlib
import urllib.error

import openalex_server as S

CACHE = pathlib.Path(__file__).with_name("data") / "openalex_cache.json"
MODE = os.environ.get("OPENALEX_MODE", "replay")
real_get = S.get
RECORD_DATE = {"value": None}          # дата записи ответа, который вернулся последним


def key(path, params):
    params = {k: v for k, v in params.items() if k != "api_key"}
    return path + "?" + "&".join(f"{k}={params[k]}" for k in sorted(params))


def load():
    return json.loads(CACHE.read_text(encoding="utf-8")) if CACHE.exists() else {}


def cached_get(path, **params):
    k = key(path, params)
    if MODE == "replay":
        entry = load().get(k)
        if entry is None:
            raise RuntimeError(f"в записи нет ответа на запрос {k}; запустите с OPENALEX_MODE=record")
        RECORD_DATE["value"] = entry.get("date")
        if entry.get("http_error"):
            code = entry["http_error"]
            raise urllib.error.HTTPError(k, code, http.HTTPStatus(code).phrase, None, None)
        return entry["json"]
    try:
        answer = real_get(path, **params)
        entry = {"json": answer}
    except urllib.error.HTTPError as error:
        answer, entry = error, {"http_error": error.code}
    entry["date"] = datetime.date.today().isoformat()
    RECORD_DATE["value"] = None
    if MODE == "record":
        cache = load()
        cache[k] = entry
        CACHE.write_text(json.dumps(cache, ensure_ascii=False, indent=1), encoding="utf-8")
    if isinstance(answer, Exception):
        raise answer
    return answer


def stamp():
    """Источник и дата. При воспроизведении — дата записи ответа."""
    if MODE == "replay" and RECORD_DATE["value"]:
        return f"источник: OpenAlex, {RECORD_DATE['value']} (запись)"
    return real_stamp()


real_stamp = S.stamp
S.get = cached_get
S.stamp = stamp

if __name__ == "__main__":
    S.serve()
