#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"

echo "=== Tahrik bot: запуск ==="

if ! command -v python3 >/dev/null 2>&1; then
    echo "Python 3 не найден. Установи Python 3.10+ и запусти скрипт снова."
    exit 1
fi

echo "Устанавливаю зависимости..."
python3 -m pip install --upgrade pip >/dev/null
python3 -m pip install -r requirements.txt

echo "Запускаю бота..."
echo "При первом запуске Telegram попросит номер телефона и код — вводи их прямо здесь."
python3 main.py
