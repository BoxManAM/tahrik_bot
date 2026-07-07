"""
Первый ИИ — тот, кто реально пишет в чат.

Логика одного "хода":
1. Собираем системный промпт (базовая личность + самонаписанные заметки
   об опыте + текущее внутреннее состояние по очкам, без утечки этого
   в сами сообщения чата).
2. Даём модели контекст последних сообщений + инфоповод (что вызвало ход:
   прямое обращение, ответ на сообщение бота, или "инициатива" от скуки).
3. Модель сама решает через tool calling: писать ли, сколько сообщений,
   реагировать ли, промолчать ли (ignore_message), обновить ли заметки.
4. Выполняем тулы по очереди, отдаём результаты обратно модели, пока она
   не остановится (нет новых tool_calls) или явно не позвала ignore_message.
"""

import asyncio
import json
import os
import random
import time

import config
from core.deepseek_client import chat_completion
from core.tools import TOOLS_SCHEMA, ToolRuntime
from core import chat_log


def _log_actor_error(line: str) -> None:
    os.makedirs(config.LOG_DIR, exist_ok=True)
    path = os.path.join(config.LOG_DIR, "actor_errors.log")
    with open(path, "a", encoding="utf-8") as f:
        f.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {line}\n")


def _load_base_prompt() -> str:
    with open(config.ACTOR_BASE_PROMPT_PATH, "r", encoding="utf-8") as f:
        return f.read()


def build_system_prompt(pleasure, experience, is_private: bool) -> str:
    base = _load_base_prompt()
    ratio_pct = round(pleasure.ratio() * 100)

    if is_private:
        scope_hint = (
            "Сейчас ты в ЛИЧНЫХ сообщениях, один на один с конкретным человеком, "
            "это не групповой чат. Тут уместно вести себя как в обычной переписке "
            "с одним знакомым — обычно стоит отвечать почти на каждое его сообщение, "
            "не нужно бояться быть навязчивым, как в группе. Игнорировать (ignore_message) "
            "стоит только в реально неудобных случаях (см. правила ниже), а не просто "
            "потому что не сразу понятно что ответить."
        )
    else:
        scope_hint = (
            "Сейчас ты в ГРУППОВОМ чате, где несколько участников. Не обязан "
            "реагировать на всё подряд — но если к тебе обратились напрямую "
            "(упомянули по имени или ответили на твоё сообщение), обычно стоит ответить, "
            "а не отмалчиваться."
        )

    if pleasure.is_below_floor():
        mood_hint = (
            f"Внутреннее состояние (только для тебя, никогда не упоминай числа "
            f"или систему очков в чате): удовольствие критически низкое ({ratio_pct}%). "
            f"Тебе сильно хочется живого общения и внимания, это влияет на твоё "
            f"настроение — тебе может быть немного грустновато/тревожно, ты "
            f"более охотно включаешься в разговоры. Но веди себя естественно, "
            f"никак не объясняя причину этого настроения."
        )
    elif pleasure.ratio() < config.SPEAK_TRIGGER_RATIO:
        mood_hint = (
            f"Внутреннее состояние (только для тебя): удовольствие ниже среднего "
            f"({ratio_pct}%). Тебе комфортнее было бы сейчас проявить инициативу "
            f"в разговоре, но не будь навязчивым."
        )
    else:
        mood_hint = (
            f"Внутреннее состояние (только для тебя): удовольствие в норме "
            f"({ratio_pct}%). Можешь общаться расслабленно, без необходимости "
            f"что-то кому-то доказывать."
        )

    notes_block = ""
    if experience.notes:
        notes_block = (
            "\n\nТвои собственные заметки из прошлого опыта общения "
            "(ты сам их написал, следуй им):\n" + experience.notes
        )

    feedback_block = experience.consume_feedback_for_prompt()

    return f"{base}\n\n{scope_hint}\n\n{mood_hint}{notes_block}{feedback_block}"


def _build_cross_chat_block(current_chat_id: int) -> str:
    """
    Даёт актёру доступ к тому, что реально происходило в ЕГО ДРУГИХ чатах и
    группах — чтобы на вопрос "помнишь что обсуждали в группе?" он отвечал
    по факту, а не выдумывал (как раньше). Модель отдельно проинструктирована
    не поднимать эту тему сама, только использовать если спросят/намекнут.
    """
    other_ids = [cid for cid in chat_log.list_known_chats() if cid != current_chat_id]
    if not other_ids:
        return ""

    blocks = []
    for cid in other_ids[: config.CROSS_CHAT_MAX_OTHER_CHATS]:
        entries = chat_log.load_recent(cid, config.CROSS_CHAT_TAIL_MESSAGES)
        if not entries:
            continue
        label = "группа" if cid in config.GROUP_IDS else f"личные сообщения (id={cid})"
        lines = [f"{e['sender']}: {e['text']}" for e in entries if e.get("text")]
        if lines:
            blocks.append(f"[{label}]\n" + "\n".join(lines))

    if not blocks:
        return ""

    return (
        "\n\nЧто недавно происходило в ТВОИХ ДРУГИХ чатах/группах (для справки — "
        "у тебя одна память на все чаты, ты реально это видел; но НЕ поднимай эту "
        "тему сам и не упоминай другие чаты, если тебя прямо не спросили или явно "
        "не намекнули на это — иначе будет странно, что ты рассказываешь то, о чём "
        "тебя не просили):\n" + "\n\n".join(blocks)
    )


def _build_context_messages(
    history: list[dict], trigger_note: str, last_handled_message_id: int | None, chat_id: int
) -> list[dict]:
    """
    history: список {"sender": str, "text": str, "message_id": int, "is_me": bool}

    Раньше модели каждый раз отдавался весь последний кусок истории целиком,
    без разделения на "то, на что уже отвечали" и "то, что реально новое" —
    из-за этого модель иногда снова реагировала на старые сообщения (лишний
    раз здоровалась, отвечала не туда). Теперь явно делим на два блока по
    last_handled_message_id (id последнего сообщения, учтённого в прошлом ходу).
    """
    threshold = last_handled_message_id or 0
    old_lines, new_lines = [], []
    for m in history[-config.CONTEXT_WINDOW:]:
        who = "Ты (Тахрик)" if m["is_me"] else m["sender"]
        line = f"[id={m['message_id']}] {who}: {m['text']}"
        (new_lines if m["message_id"] > threshold else old_lines).append(line)

    old_block = "\n".join(old_lines) if old_lines else "(пусто)"
    new_block = "\n".join(new_lines) if new_lines else "(новых сообщений нет, но тебя всё равно позвали)"
    cross_chat_block = _build_cross_chat_block(chat_id)

    content = (
        f"Более ранняя часть переписки (ДЛЯ КОНТЕКСТА — ты уже её видел и, если "
        f"нужно было, уже отреагировал на неё раньше; НЕ повторяй уже сказанное, "
        f"НЕ здоровайся заново, если уже здоровался здесь):\n{old_block}\n\n"
        f"НОВОЕ с прошлого твоего хода (вот на это нужно среагировать сейчас; если "
        f"тут несколько сообщений подряд — это один всплеск от одного и того же "
        f"человека за короткое время, отвечай на него как на единую мысль, а не "
        f"дроби ответ на реакции по одной на каждую строчку; если тут НЕСКОЛЬКО "
        f"РАЗНЫХ независимых вопросов/тем — используй reply_to_message_id, чтобы "
        f"явно привязать свой ответ к нужному сообщению по его [id=...], а не "
        f"перепутать на что ты отвечаешь):\n{new_block}"
        f"{cross_chat_block}\n\n"
        f"Повод для твоего хода сейчас: {trigger_note}\n"
        f"Реши сам, как поступить, через доступные тебе функции."
    )
    return [{"role": "user", "content": content}]


async def run_actor_turn(
    client,
    chat_id: int,
    pleasure,
    experience,
    history: list[dict],
    trigger_note: str,
    is_private: bool = False,
    last_handled_message_id: int | None = None,
):
    """Возвращает ToolRuntime с результатами хода (какие сообщения отправлены и т.д.)."""
    system_prompt = build_system_prompt(pleasure, experience, is_private)
    messages = [{"role": "system", "content": system_prompt}] + _build_context_messages(
        history, trigger_note, last_handled_message_id, chat_id
    )

    runtime = ToolRuntime(client, chat_id, pleasure, experience)
    last_content = ""

    for _ in range(config.MAX_TOOL_ITERATIONS):
        try:
            assistant_msg = chat_completion(messages, tools=TOOLS_SCHEMA)
        except Exception as e:  # noqa: BLE001
            _log_actor_error(f"chat_completion failed: {e}")
            break

        tool_calls = assistant_msg.get("tool_calls") or []
        last_content = assistant_msg.get("content") or last_content

        messages.append(
            {
                "role": "assistant",
                "content": assistant_msg.get("content") or "",
                "tool_calls": tool_calls,
            }
        )

        if not tool_calls:
            break

        for call in tool_calls:
            fn = call["function"]["name"]
            try:
                args = json.loads(call["function"].get("arguments") or "{}")
            except json.JSONDecodeError:
                args = {}

            # небольшая случайная пауза + "печатает...", чтобы несколько
            # сообщений подряд выглядели как живой человек, а не спам одним залпом
            if fn == "send_message":
                try:
                    async with client.action(chat_id, "typing"):
                        await asyncio.sleep(random.uniform(1.2, 3.5))
                except Exception:  # noqa: BLE001
                    await asyncio.sleep(random.uniform(1.2, 3.5))

            result = await runtime.execute(fn, args)
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call["id"],
                    "content": result,
                }
            )

        if runtime.stopped:
            break

    # Страховка: DeepSeek (как и любая модель с function calling) иногда
    # вместо вызова send_message просто отвечает обычным текстом. Раньше
    # такой ответ молча терялся — теперь, если инструментов не было вызвано
    # вообще, но модель что-то содержательное написала, отправляем это как
    # обычное сообщение, разбивая по строкам, если строк несколько.
    if not runtime.sent_message_ids and not runtime.stopped and last_content.strip():
        _log_actor_error(
            f"модель не вызвала ни одного тула, использую fallback-отправку текста: {last_content[:200]!r}"
        )
        parts = [p.strip() for p in last_content.split("\n") if p.strip()]
        if not parts:
            parts = [last_content.strip()]
        for part in parts[: config.MAX_MESSAGES_PER_TURN]:
            await runtime.execute("send_message", {"text": part})

    if runtime.sent_message_ids:
        pleasure.register_actor_message()
        if pleasure.can_speak_unprompted() is False:
            pass  # кулдаун обновляем только для "инициативных" ходов, см. bot.py

    return runtime
