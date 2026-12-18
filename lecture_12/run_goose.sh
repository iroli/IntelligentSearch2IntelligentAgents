#!/usr/bin/env bash
# Goose с моделью Yandex AI Studio и двумя серверами MCP практикума 3: знания о мире книг (hp) и долговременная память (mem).
#
#   ./run_goose.sh                 диалог с агентом (goose session)
#   ./run_goose.sh "вопрос"        один вопрос без диалога (goose run)
#
# Ключ, каталог и модель: YANDEX_CLOUD_API_KEY, YANDEX_CLOUD_FOLDER, YANDEX_CLOUD_MODEL из .env этой папки;
# если его нет — из .env агента практикума 2 (../lecture_9/agent/.env). Ключ никуда не копируется.
# Goose ищется в GOOSE_BIN, затем в .tools/goose, затем в соседних папках и в PATH.
# Настройки, сессии и журналы Goose пишутся в .goose/ этой папки, ~/.config/goose не меняется.
# Goose читает AGENTS.md из рабочей папки сам.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
for f in "$HERE/.env" "$HERE/../lecture_9/agent/.env"; do
  if [ -f "$f" ]; then set -a; . "$f"; set +a; break; fi
done
for v in ALL_PROXY all_proxy HTTPS_PROXY https_proxy HTTP_PROXY http_proxy; do
  case "${!v:-}" in socks://*) unset "$v" ;; esac
done

GOOSE="${GOOSE_BIN:-}"
for c in "$HERE/.tools/goose" "$HERE/../lecture_9/agent/.tools/goose" "$(command -v goose || true)"; do
  if [ -z "$GOOSE" ] && [ -n "$c" ] && [ -x "$c" ]; then GOOSE="$c"; fi
done
[ -n "$GOOSE" ] || { echo "Goose не найден: скачайте его скриптом ../lecture_9/agent/install_goose.sh"; exit 1; }
: "${YANDEX_CLOUD_API_KEY:?нет YANDEX_CLOUD_API_KEY в .env}"
: "${YANDEX_CLOUD_FOLDER:?нет YANDEX_CLOUD_FOLDER в .env}"
MODEL="${YANDEX_CLOUD_MODEL:-yandexgpt-5.1}"
case "$MODEL" in gpt://*) ;; *) MODEL="gpt://$YANDEX_CLOUD_FOLDER/$MODEL" ;; esac
PY="${KURS_PYTHON:-$(command -v python3)}"

export GOOSE_PROVIDER=openai
export OPENAI_HOST="${KURS_OPENAI_HOST:-https://ai.api.cloud.yandex.net}"
export OPENAI_BASE_PATH="/v1/chat/completions"
export OPENAI_API_KEY="$YANDEX_CLOUD_API_KEY" OPENAI_PROJECT="$YANDEX_CLOUD_FOLDER" GOOSE_MODEL="$MODEL"
export GOOSE_MAX_TOKENS="${GOOSE_MAX_TOKENS:-2000}"
export GOOSE_CONTEXT_LIMIT="${GOOSE_CONTEXT_LIMIT:-32768}"
export GOOSE_MAX_TURNS="${GOOSE_MAX_TURNS:-15}"
export GOOSE_MODE="${GOOSE_MODE:-auto}"                        # инструменты сервера только читают данные
export GOOSE_PATH_ROOT="$HERE/.goose" GOOSE_TELEMETRY_ENABLED=false GOOSE_DISABLE_KEYRING=1 GOOSE_DISABLE_SESSION_NAMING=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
EXT="hp:$PY $HERE/scripts/kg_server.py --module hp_tools"
MEM="mem:$PY $HERE/scripts/kg_server.py --module memory_tools"   # долговременная память: runs/memory.jsonl

cd "$HERE"
echo "Goose: $("$GOOSE" --version) | модель: ${MODEL#gpt://*/} | сервер: hp-kg | папка: $HERE" >&2
if [ $# -gt 0 ]; then
  exec "$GOOSE" run --no-session --no-profile --with-extension "$EXT" --with-extension "$MEM" -t "$*"
else
  exec "$GOOSE" session --no-profile --with-extension "$EXT" --with-extension "$MEM"
fi
