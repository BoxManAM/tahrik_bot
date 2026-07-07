"""
Персистентный лог сообщений по каждому чату — отдельный JSONL-файл.

Зачем это нужно (в дополнение к in-memory истории в bot.py):
- Проверка "общался не как все" должна видеть ВСЮ видимую беседу, а не
  только последние 40 сообщений в памяти процесса.
- При рестарте бота in-memory история терялась — теперь при старте она
  подгружается из файла, и ничего не приходится анализировать "с нуля".

Формат строки: {"ts": float, "message_id": int, "sender": str, "text": str, "is_me": bool}
"""

import json
import os
import threading

import config

_locks: dict[int, threading.Lock] = {}


def _lock_for(chat_id: int) -> threading.Lock:
    if chat_id not in _locks:
        _locks[chat_id] = threading.Lock()
    return _locks[chat_id]


def _path_for(chat_id: int) -> str:
    os.makedirs(config.CHAT_LOG_DIR, exist_ok=True)
    return os.path.join(config.CHAT_LOG_DIR, f"{chat_id}.jsonl")


def append(chat_id: int, entry: dict) -> None:
    path = _path_for(chat_id)
    with _lock_for(chat_id):
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        _trim_if_needed(path)


def _trim_if_needed(path: str) -> None:
    try:
        with open(path, "r", encoding="utf-8") as f:
            lines = f.readlines()
    except FileNotFoundError:
        return
    if len(lines) > config.CHAT_LOG_MAX_LINES:
        tail = lines[-config.CHAT_LOG_MAX_LINES:]
        tmp_path = path + ".tmp"
        with open(tmp_path, "w", encoding="utf-8") as f:
            f.writelines(tail)
        os.replace(tmp_path, path)


def load_recent(chat_id: int, limit: int) -> list[dict]:
    path = _path_for(chat_id)
    if not os.path.exists(path):
        return []
    with _lock_for(chat_id):
        with open(path, "r", encoding="utf-8") as f:
            lines = f.readlines()
    out = []
    for line in lines[-limit:]:
        line = line.strip()
        if not line:
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return out


def list_known_chats() -> list[int]:
    """
    Все чаты, для которых у нас есть персистентный лог — нужно, чтобы
    Тахрик мог "помнить" о других своих чатах/группах (не только о текущем),
    если его об этом спросят.
    """
    if not os.path.isdir(config.CHAT_LOG_DIR):
        return []
    ids = []
    for fname in os.listdir(config.CHAT_LOG_DIR):
        if fname.endswith(".jsonl"):
            try:
                ids.append(int(fname[: -len(".jsonl")]))
            except ValueError:
                continue
    return ids
