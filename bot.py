"""
Юзербот Тахрика на Telethon.

Логика триггеров хода:
- Личка -> всегда прямое обращение.
- Группа + упоминание ника/имени Тахрика в тексте -> прямое обращение.
- Группа + ответ (reply) на сообщение самого Тахрика -> прямое обращение.
- Иначе -> "инициативный" ход возможен только если pleasure.can_speak_unprompted()
  и прошёл случайный ролл (config.UNPROMPTED_SPEAK_PROBABILITY).

Сглаживание всплесков (debounce): если несколько сообщений приходят подряд
за пару секунд (человек печатает по частям), бот не отвечает на каждое
отдельно — ждёт config.DEBOUNCE_SECONDS тишины и обрабатывает всё одним
цельным ходом. Это же решает проблему "бот смотрит на весь диалог, а не
на актуальную часть": вместе с этим ведётся last_handled_message_id —
id последнего учтённого сообщения по чату, и на каждый ход модели явно
показывается, что уже было учтено раньше, а что реально новое.

После каждого хода:
- Детерминированная (без LLM) проверка повторного приветствия — тяжёлый
  штраф и гарантированная наводка актёру, если он поздоровался повторно
  в рамках одного и того же разговора.
- Детерминированная оценка человечности по фактически отправленным
  сообщениям.
- Учёт ответов/реакций на предыдущие сообщения бота.
- Раз в N сообщений/минут — холистическая LLM-оценка последнего диалога.
- Раз в M сообщений/минут (реже, дороже) — анализ ВСЕЙ видимой истории на
  предмет "общался не как все", с доставкой конкретной наводки актёру.

Вся история чата параллельно пишется в персистентный JSONL-лог
(core/chat_log.py), чтобы: а) не терять контекст при рестарте, б) дать
style-проверке доступ к полной картине, а не только к памяти процесса.
"""

import asyncio
import os
import random
import time
from collections import defaultdict, deque
from dataclasses import dataclass

from telethon import TelegramClient, events, utils
from telethon.tl.types import UpdateMessageReactions

import config
from core.state_manager import PleasureState, ActorExperience
from core.actor import run_actor_turn
from core.judge import run_judge_cycle
from core import chat_log
from core.text_utils import display_name

client = TelegramClient(config.SESSION_NAME, config.API_ID, config.API_HASH)

pleasure = PleasureState()
experience = ActorExperience()

# история сообщений по чатам в памяти (для быстрой сборки контекста хода);
# на старте подгружается из персистентного лога, чтобы не начинать с нуля
_history: dict[int, deque] = defaultdict(lambda: deque(maxlen=config.CONTEXT_WINDOW * 3))
# один активный ход на чат одновременно, чтобы не было гонок
_chat_locks: dict[int, asyncio.Lock] = defaultdict(asyncio.Lock)


@dataclass
class _PendingBatch:
    """Накопленный всплеск сообщений, ожидающий тишины перед обработкой."""
    is_direct: bool = False
    is_private: bool = False
    task: "asyncio.Task | None" = None


_pending: dict[int, _PendingBatch] = {}


def _console(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _log_bot_error(line: str) -> None:
    os.makedirs(config.LOG_DIR, exist_ok=True)
    path = os.path.join(config.LOG_DIR, "bot_errors.log")
    with open(path, "a", encoding="utf-8") as f:
        f.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {line}\n")
    _console(f"⚠️ ОШИБКА: {line}")


def _mentions_bot(text: str) -> bool:
    low = (text or "").lower()
    return any(alias in low for alias in config.BOT_ALIASES)


async def _resolve_sender_name(event) -> str:
    try:
        sender = await event.get_sender()
    except Exception:  # noqa: BLE001
        return "кто-то"
    return display_name(sender)


def _append_history(chat_id: int, message_id: int, sender_name: str, text: str, is_me: bool) -> None:
    entry = {"ts": time.time(), "message_id": message_id, "sender": sender_name, "text": text or "", "is_me": is_me}
    _history[chat_id].append(entry)
    chat_log.append(chat_id, entry)


def _seed_history_from_disk() -> None:
    for chat_id in config.GROUP_IDS:
        for entry in chat_log.load_recent(chat_id, config.CONTEXT_WINDOW * 3):
            _history[chat_id].append(entry)


def _transcript_from_entries(entries: list[dict]) -> str:
    return "\n".join(f"{e['sender']}: {e['text']}" for e in entries if e.get("text"))


def _schedule_batch(chat_id: int, is_direct: bool, is_private: bool) -> None:
    """Добавляет сообщение в текущий формирующийся всплеск и (пере)запускает таймер тишины."""
    pb = _pending.get(chat_id)
    if pb is None:
        pb = _PendingBatch(is_private=is_private)
        _pending[chat_id] = pb
    pb.is_direct = pb.is_direct or is_direct

    if pb.task and not pb.task.done():
        pb.task.cancel()
    pb.task = asyncio.create_task(_debounced_run(chat_id))


async def _debounced_run(chat_id: int) -> None:
    try:
        await asyncio.sleep(config.DEBOUNCE_SECONDS)
    except asyncio.CancelledError:
        return  # пришло новое сообщение, таймер уже перезапущен снаружи

    pb = _pending.pop(chat_id, None)
    if pb is None:
        return

    try:
        await _run_turn(chat_id, pb.is_direct, pb.is_private)
    except Exception as e:  # noqa: BLE001
        _log_bot_error(f"_run_turn failed for chat {chat_id}: {e!r}")


@client.on(events.NewMessage())
async def on_new_message(event):
    try:
        await _handle_new_message(event)
    except Exception as e:  # noqa: BLE001
        _log_bot_error(f"on_new_message failed: {e!r}")


async def _handle_new_message(event) -> None:
    chat_id = event.chat_id
    is_private = event.is_private

    if not is_private and chat_id not in config.GROUP_IDS:
        return  # чужие чаты/группы не трогаем

    me = await client.get_me()
    is_me = event.sender_id == me.id

    sender_name = "Тахрик" if is_me else await _resolve_sender_name(event)
    text = event.raw_text or ""
    _append_history(chat_id, event.id, sender_name, text, is_me)

    if not is_me:
        preview = (text[:60] + "…") if len(text) > 60 else text
        _console(f"💬 [{chat_id}] {sender_name}: {preview}")

    if is_me:
        return  # свои же сообщения не должны триггерить сами себя

    # если это ответ на сообщение Тахрика — засчитываем как "получен ответ"
    replied_to_id = None
    if event.is_reply:
        try:
            reply_msg = await event.get_reply_message()
        except Exception:  # noqa: BLE001
            reply_msg = None
        if reply_msg and reply_msg.sender_id == me.id:
            replied_to_id = reply_msg.id
            pleasure.mark_reply_received(chat_id, replied_to_id)

    direct_trigger = is_private or _mentions_bot(text) or (replied_to_id is not None)
    already_forming = chat_id in _pending

    if direct_trigger:
        _console(
            "→ прямое обращение, жду пару секунд на случай продолжения, потом отвечу..."
            if not already_forming else "→ ещё сообщение в тот же всплеск, продлеваю ожидание..."
        )
        _schedule_batch(chat_id, is_direct=True, is_private=is_private)
        return

    if already_forming:
        # кто-то уже начал формирующийся всплеск (например прямое обращение) —
        # просто продлеваем таймер тишины, не перекатываем вероятность заново
        _schedule_batch(chat_id, is_direct=False, is_private=is_private)
        return

    if pleasure.can_speak_unprompted():
        probability = (
            config.UNPROMPTED_SPEAK_PROBABILITY_CRITICAL
            if pleasure.is_below_floor()
            else config.UNPROMPTED_SPEAK_PROBABILITY
        )
        if random.random() < probability:
            _console(
                f"→ низкое удовольствие ({round(pleasure.ratio() * 100)}%), "
                "пробую инициативно включиться в разговор..."
            )
            _schedule_batch(chat_id, is_direct=False, is_private=is_private)
    # иначе ничего не делаем — не тратим вызов LLM


async def _run_turn(chat_id: int, is_direct: bool, is_private: bool) -> None:
    async with _chat_locks[chat_id]:
        if is_direct:
            pleasure.mark_direct_reply()
            trigger_note = (
                "к тебе обратились напрямую (упоминание/ответ на твоё сообщение/личка). "
                "В блоке НОВОЕ ниже может быть несколько сообщений подряд от одного человека "
                "(он мог писать по частям) — восприми их как единую мысль и ответь цельно. "
                "Отвечай почти всегда, если это не реально неудобный/провокационный вопрос."
            )
        else:
            pleasure.mark_unprompted_speak()
            trigger_note = (
                "тебя никто не звал, но у тебя сейчас низкий уровень удовольствия "
                "и давно не было общения по твоей инициативе. Если в чате есть за что "
                "зацепиться — можешь естественно влиться в разговор. Если реально не за что "
                "зацепиться, лучше промолчи (ignore_message), не пиши в пустоту."
            )

        history_list = list(_history[chat_id])
        last_handled = pleasure.get_last_handled(chat_id)

        # именно эти сообщения показывались модели как "НОВОЕ" в этом ходу —
        # они же нужны надзирателю для проверки "заподозрили ли бота"
        threshold = last_handled or 0
        incoming_texts = [
            m["text"] for m in history_list
            if not m["is_me"] and m["message_id"] > threshold and m.get("text")
        ]

        try:
            runtime = await run_actor_turn(
                client,
                chat_id,
                pleasure,
                experience,
                history_list,
                trigger_note,
                is_private=is_private,
                last_handled_message_id=last_handled,
            )
        except Exception as e:  # noqa: BLE001
            _log_bot_error(f"run_actor_turn failed for chat {chat_id}: {e!r}")
            return

        if history_list:
            pleasure.mark_handled(chat_id, history_list[-1]["message_id"])

        if runtime.sent_message_ids:
            _console(f"✅ отправлено {len(runtime.sent_message_ids)} сообщение(й) в чат {chat_id}")
        elif runtime.stopped:
            _console("… решил промолчать/проигнорировать (ignore_message)")
        else:
            _console("… ход завершён без действий")

        if not runtime.sent_message_ids and not runtime.stopped:
            return  # ход ничего не дал (модель не вызвала ни одного тула) — оценивать нечего

        try:
            style_entries = chat_log.load_recent(chat_id, config.STYLE_ANALYSIS_WINDOW)
            style_transcript = _transcript_from_entries(style_entries) if style_entries else None

            recent_entries = list(_history[chat_id])[-config.CONTEXT_WINDOW:]
            dialogue_transcript = _transcript_from_entries(recent_entries)

            points_before = pleasure.points
            run_judge_cycle(
                pleasure,
                experience,
                chat_id,
                runtime.sent_message_texts,
                dialogue_transcript,
                style_transcript_text=style_transcript,
                incoming_texts=incoming_texts,
            )
            delta = pleasure.points - points_before
            _console(
                f"⚖️ надзиратель: {delta:+.1f} очков, "
                f"итого {pleasure.points:.1f}/{pleasure.max_points:.1f} "
                f"({round(pleasure.ratio() * 100)}%)"
            )
        except Exception as e:  # noqa: BLE001
            _log_bot_error(f"run_judge_cycle failed for chat {chat_id}: {e!r}")


@client.on(events.Raw(types=UpdateMessageReactions))
async def on_reaction(update: UpdateMessageReactions):
    try:
        chat_id = utils.get_peer_id(update.peer)
    except Exception as e:  # noqa: BLE001
        _log_bot_error(f"on_reaction peer resolve failed: {e!r}")
        return

    total_reactions = 0
    try:
        total_reactions = sum(r.count for r in (update.reactions.results or []))
    except Exception:  # noqa: BLE001
        pass

    if total_reactions > 0:
        pleasure.bump_reaction(chat_id, update.msg_id)
        _console(f"👍 реакция(и) на сообщение {update.msg_id} в чате {chat_id} (+к очкам при следующей оценке)")


async def _background_refresh_loop():
    while True:
        await asyncio.sleep(900)  # 15 минут — тот же такт, что и у затухания очков
        try:
            pleasure.refresh()
            _console(
                f"⏱ бот жив. очки: {pleasure.points:.1f}/{pleasure.max_points:.1f} "
                f"({round(pleasure.ratio() * 100)}%)"
            )
        except Exception as e:  # noqa: BLE001
            _log_bot_error(f"background refresh failed: {e!r}")


async def _proactive_initiative_loop():
    """
    Работает независимо от чужих сообщений: раз в PROACTIVE_CHECK_INTERVAL_SEC
    проверяет, не пора ли Тахрику самому написать в группу и поискать общения
    (когда удовольствие ниже 50%, а особенно если оно ниже критических 20%).
    Это отдельно от реактивного триггера в _handle_new_message — тот срабатывает
    только когда кто-то что-то написал, а этот работает даже если в чате тишина.
    """
    while True:
        await asyncio.sleep(config.PROACTIVE_CHECK_INTERVAL_SEC)
        for chat_id in config.GROUP_IDS:
            try:
                if chat_id in _pending or _chat_locks[chat_id].locked():
                    continue  # уже что-то формируется/обрабатывается в этом чате

                if not pleasure.can_speak_unprompted():
                    continue

                probability = (
                    config.UNPROMPTED_SPEAK_PROBABILITY_CRITICAL
                    if pleasure.is_below_floor()
                    else config.UNPROMPTED_SPEAK_PROBABILITY
                )
                if random.random() >= probability:
                    continue

                urgency = "критически низкое" if pleasure.is_below_floor() else "низкое"
                _console(
                    f"→ {urgency} удовольствие ({round(pleasure.ratio() * 100)}%), никто давно не писал — "
                    f"пробую сам начать разговор в группе {chat_id}..."
                )
                await _run_turn(chat_id, is_direct=False, is_private=False)
            except Exception as e:  # noqa: BLE001
                _log_bot_error(f"_proactive_initiative_loop failed for chat {chat_id}: {e!r}")


async def _startup_diagnostics() -> None:
    """
    Печатает в консоль понятный статус подключения, чтобы сразу было видно,
    что всё реально работает (или конкретно что именно сломано).
    """
    _console("=" * 60)
    me = await client.get_me()
    handle = f"@{me.username}" if me.username else me.first_name
    _console(f"✅ Telegram: вошёл как {handle} (id={me.id})")

    for chat_id in config.GROUP_IDS:
        try:
            entity = await client.get_entity(chat_id)
            title = getattr(entity, "title", None) or getattr(entity, "first_name", None) or str(chat_id)
            _console(f"✅ Группа найдена: «{title}» ({chat_id}) — аккаунт состоит в ней")
        except Exception as e:  # noqa: BLE001
            _console(
                f"❌ Не удаётся найти группу {chat_id}: {e!r}. "
                "Проверь, что аккаунт, от которого запущен бот, реально состоит в этой группе."
            )

    try:
        from core.deepseek_client import simple_completion
        reply = simple_completion(
            "Ответь одним словом.", "Напиши слово: готово", temperature=0.0
        )
        if reply.strip():
            _console(f"✅ DeepSeek API отвечает (тестовый ответ: {reply.strip()[:40]!r})")
        else:
            _console("⚠️ DeepSeek API вернул пустой ответ — проверь ключ и баланс на platform.deepseek.com")
    except Exception as e:  # noqa: BLE001
        _console(f"❌ DeepSeek API не отвечает: {e!r}. Проверь DEEPSEEK_API_KEY в .env и баланс аккаунта.")

    _console(
        f"📊 Текущие очки удовольствия: {pleasure.points:.1f}/{pleasure.max_points:.1f} "
        f"({round(pleasure.ratio() * 100)}%)"
    )
    _console("=" * 60)
    _console(f"{config.BOT_NAME} запущен и слушает сообщения. Ctrl+C — остановить.")


async def main():
    _seed_history_from_disk()
    _console("Подключаюсь к Telegram...")
    await client.start()
    await _startup_diagnostics()
    asyncio.create_task(_background_refresh_loop())
    asyncio.create_task(_proactive_initiative_loop())
    await client.run_until_disconnected()


if __name__ == "__main__":
    asyncio.run(main())
