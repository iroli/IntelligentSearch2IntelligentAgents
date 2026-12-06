#!/usr/bin/env bash
# Goose с моделью Yandex AI Studio и инструментами практикума 2 через сервер MCP.
#
#   ./run_goose.sh                           диалог с агентом редактора (goose session)
#   ./run_goose.sh "вопрос"                  один вопрос без диалога (goose run)
#   KURS_DOMAIN=onegin ./run_goose.sh ...    агент «Онегина», рабочая папка onegin/
#
# Ключ, каталог и модель берутся из .env: YANDEX_CLOUD_API_KEY, YANDEX_CLOUD_FOLDER, YANDEX_CLOUD_MODEL.
# Goose ищется в GOOSE_BIN, затем в .tools/goose (скачивает ./install_goose.sh), затем в соседних папках и в PATH.
# Настройки, сессии и журналы Goose пишутся в .goose/ этой папки, ~/.config/goose не меняется.
# Goose читает AGENTS.md из рабочей папки сам: это та же инструкция, что у ask.py.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ -f "$HERE/.env" ]; then set -a; . "$HERE/.env"; set +a; fi
# Прокси со схемой socks:// из окружения не используется: Яндекс доступен напрямую, так же работает ask.py
for v in ALL_PROXY all_proxy HTTPS_PROXY https_proxy HTTP_PROXY http_proxy; do
  case "${!v:-}" in socks://*) unset "$v" ;; esac
done

GOOSE="${GOOSE_BIN:-}"
for c in "$HERE/.tools/goose" "$HERE/../../goose-tutorial/.tools/goose" "$HERE/../../ai4science-razbor/build/.tools/goose" "$(command -v goose || true)"; do
  if [ -z "$GOOSE" ] && [ -n "$c" ] && [ -x "$c" ]; then GOOSE="$c"; fi
done
[ -n "$GOOSE" ] || { echo "Goose не найден: запустите ./install_goose.sh"; exit 1; }
: "${YANDEX_CLOUD_API_KEY:?в .env нет YANDEX_CLOUD_API_KEY}"
: "${YANDEX_CLOUD_FOLDER:?в .env нет YANDEX_CLOUD_FOLDER}"
MODEL="${YANDEX_CLOUD_MODEL:-yandexgpt-5.1}"
case "$MODEL" in gpt://*) ;; *) MODEL="gpt://$YANDEX_CLOUD_FOLDER/$MODEL" ;; esac
DOMAIN="${KURS_DOMAIN:-editor}"
WORK="$HERE"; [ "$DOMAIN" = onegin ] && WORK="$HERE/onegin"
PY="${KURS_PYTHON:-$(command -v python3)}"

export GOOSE_PROVIDER=openai                                   # «openai» = любой OpenAI-совместимый адрес
export OPENAI_HOST="${KURS_OPENAI_HOST:-https://ai.api.cloud.yandex.net}"
export OPENAI_BASE_PATH="/v1/chat/completions"
export OPENAI_API_KEY="$YANDEX_CLOUD_API_KEY" OPENAI_PROJECT="$YANDEX_CLOUD_FOLDER" GOOSE_MODEL="$MODEL"
export GOOSE_MAX_TOKENS="${GOOSE_MAX_TOKENS:-2000}"            # без этого Goose просит слишком длинный ответ
export GOOSE_CONTEXT_LIMIT="${GOOSE_CONTEXT_LIMIT:-32768}"     # окно YandexGPT Pro 5 и 5.1
export GOOSE_MAX_TURNS="${GOOSE_MAX_TURNS:-15}"                # защита от зацикливания
export GOOSE_MODE="${GOOSE_MODE:-auto}"                        # инструменты курса только читают данные
export GOOSE_PATH_ROOT="$HERE/.goose" GOOSE_TELEMETRY_ENABLED=false GOOSE_DISABLE_KEYRING=1 GOOSE_DISABLE_SESSION_NAMING=1
EXT="kurs:$PY $HERE/mcp_server.py --domain $DOMAIN"

cd "$WORK"
echo "Goose: $("$GOOSE" --version) | модель: ${MODEL#gpt://*/} | инструменты: $DOMAIN | папка: $WORK" >&2
if [ $# -gt 0 ]; then
  exec "$GOOSE" run --no-session --no-profile --with-extension "$EXT" -t "$*"
else
  exec "$GOOSE" session --no-profile --with-extension "$EXT"
fi
