#!/usr/bin/env bash
# Скачивает Goose закреплённой версии в .tools/goose рядом с этим файлом (Linux x86_64 и aarch64, macOS).
# В систему ничего не ставится: удаление папки .tools убирает всё.
# Версия 1.50.0 та же, что в goose-tutorial: с ней проверены сервер курса и поддельная модель (tests/test_practice2.py --goose).
set -euo pipefail
VERSION="${GOOSE_VERSION:-v1.50.0}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
case "$(uname -m)" in x86_64|amd64) ARCH=x86_64 ;; aarch64|arm64) ARCH=aarch64 ;; *) echo "неподдерживаемая архитектура"; exit 1 ;; esac
case "$(uname -s)" in Linux) TARGET=unknown-linux-gnu ;; Darwin) TARGET=apple-darwin ;; *) echo "неподдерживаемая ОС"; exit 1 ;; esac
mkdir -p "$HERE/.tools" && cd "$HERE/.tools"
curl -fL -o goose.tar.bz2 "https://github.com/aaif-goose/goose/releases/download/$VERSION/goose-$ARCH-$TARGET.tar.bz2"
tar xjf goose.tar.bz2 && rm goose.tar.bz2 && chmod +x goose
GOOSE_PATH_ROOT="$HERE/.goose" ./goose --version
