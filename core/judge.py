"""
Второй ИИ — строгий надзиратель.

Три источника изменения очков, полностью соответствуют ТЗ:

1. Человечность речи (правило 1 и 2) — считается детерминированно, без LLM,
   чтобы не тратить токены на то, что легко проверить кодом: наличие "—",
   разбивка на несколько сообщений вместо одной простыни, длина сообщений.

2. Ответили/не ответили, реакции (правила 3 и 4) — тоже детерминированно,
   на основе PendingMessage из state_manager (что реально произошло в чате).

3. Холистическая оценка качества диалога (правило 5) — единственная часть,
   для которой реально нужен LLM-надзиратель с собственным промптом,
   т.к. "насколько был хорош разговор в целом" не формализуется правилами.
"""

import json
import os
import re
import time

import config
from core.deepseek_client import simple_completion


def _load_judge_prompt() -> str:
    with open(config.JUDGE_PROMPT_PATH, "r", encoding="utf-8") as f:
        return f.read()


def _load_style_prompt() -> str:
    with open(config.JUDGE_STYLE_PROMPT_PATH, "r", encoding="utf-8") as f:
        return f.read()


def _log(line: str) -> None:
    os.makedirs(config.LOG_DIR, exist_ok=True)
    path = os.path.join(config.LOG_DIR, "judge.log")
    with open(path, "a", encoding="utf-8") as f:
        f.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {line}\n")


# ---------------------------------------------------------------------------
# -1. Кто-то заподозрил, что Тахрик бот / что он "странно разговаривает".
#    Это самое серьёзное нарушение иллюзии живого собеседника — наказание
#    жёстче, чем за обычные проблемы стиля. Проверяется по входящим
#    сообщениям СОБЕСЕДНИКОВ (не по тому, что написал сам Тахрик), каждый
#    ход, без расписания.
# ---------------------------------------------------------------------------

# Точные фразы (короткие, специфичные) проверяются как есть; более "гибкие"
# формулировки вроде "а ты часом не бот?" ловятся близостью слов через regex,
# т.к. люди редко пишут ровно "ты бот" — обычно вставляют слова между ними.
_SUSPICION_PROXIMITY_PATTERNS = [
    re.compile(r"\bты\b[^.!?\n]{0,20}\bбот\b", re.IGNORECASE),
    re.compile(r"\bбот\b[^.!?\n]{0,20}\bты\b", re.IGNORECASE),
    re.compile(r"\bты\b[^.!?\n]{0,20}(нейросет|искусственн\w*\s+интеллект)", re.IGNORECASE),
    re.compile(r"(нейросет|искусственн\w*\s+интеллект)[^.!?\n]{0,20}\bты\b", re.IGNORECASE),
    re.compile(r"\bты\b[^.!?\n]{0,15}\bгпт\b", re.IGNORECASE),
    # "странно ты общаешься/общаешся/разговариваешь/себя ведёшь" — устойчиво к опечаткам,
    # т.к. корень слова матчится частично (\w* добирает окончание любым)
    re.compile(r"странно\w*[^.!?\n]{0,20}(обща\w*|разговар\w*|веде\w*|себя\s+вед\w*)", re.IGNORECASE),
    re.compile(r"(обща\w*|разговар\w*)[^.!?\n]{0,20}странно\w*", re.IGNORECASE),
]


def check_suspicion(incoming_texts: list[str]) -> tuple[int, str]:
    if not incoming_texts:
        return 0, ""
    for t in incoming_texts:
        low = t.lower()
        for kw in config.SUSPICION_KEYWORDS:
            if kw in low:
                _log(f"suspicion detected (keyword): {kw!r} in {t!r}")
                return config.POINTS_SUSPICION, f"собеседник заподозрил бота/странную манеру речи (триггер: {kw!r})"
        for pat in _SUSPICION_PROXIMITY_PATTERNS:
            if pat.search(low):
                _log(f"suspicion detected (pattern): {pat.pattern!r} in {t!r}")
                return config.POINTS_SUSPICION, f"собеседник заподозрил бота/странную манеру речи (фраза: {t[:80]!r})"
    return 0, ""


def _load_reflection_prompt() -> str:
    with open(config.ACTOR_REFLECTION_PROMPT_PATH, "r", encoding="utf-8") as f:
        return f.read()


def force_self_reflection(experience, violation_summary: str) -> None:
    """
    Вызывается при крупной единовременной потере очков — актёр не просто
    получает наводку в очередь, а НЕМЕДЛЕННО прогоняет саморефлексию и
    обновляет постоянные заметки, не дожидаясь нескольких ходов.
    """
    try:
        system_prompt = _load_reflection_prompt()
        existing = experience.notes or "(заметок пока нет)"
        user_msg = (
            f"Текущие заметки Тахрика:\n{existing}\n\n"
            f"За что надзиратель сильно занизил очки в этом ходу:\n{violation_summary}\n\n"
            "Сформулируй обновлённые заметки."
        )
        new_notes = simple_completion(system_prompt, user_msg, temperature=0.3)
        if new_notes.strip():
            experience.update_notes(new_notes.strip())
            _log(f"forced self-reflection applied after major loss: {new_notes.strip()[:200]!r}")
    except Exception as e:  # noqa: BLE001
        _log(f"force_self_reflection failed: {e!r}")


# ---------------------------------------------------------------------------
# 0. Повторное приветствие в рамках одного разговора — серьёзная проблема
#    стиля ("почему он постоянно повторно здоровается"). Проверяется
#    детерминированно, КАЖДЫЙ ход (не по расписанию), и если нарушение есть —
#    даёт тяжёлый штраф и гарантированно доставляет наводку актёру.
# ---------------------------------------------------------------------------

def check_repeated_greeting(pleasure, experience, chat_id: int, sent_texts: list[str]) -> tuple[int, str]:
    if not sent_texts:
        return 0, ""

    greeted_now = any(
        any(kw in t.lower() for kw in config.GREETING_KEYWORDS) for t in sent_texts
    )
    if not greeted_now:
        return 0, ""

    last_ts = pleasure.get_last_greeting_ts(chat_id)
    now = time.time()
    is_repeat = last_ts > 0 and (now - last_ts) < config.GREETING_COOLDOWN_HOURS * 3600

    pleasure.mark_greeting(chat_id)

    if not is_repeat:
        return 0, "первое приветствие в разговоре — без штрафа"

    hint = (
        "Ты только что поздоровался повторно, хотя уже здоровался недавно в этом же "
        "разговоре — это звучит как робот, который не помнит контекст. Прежде чем "
        "поздороваться, проверяй: если в переписке выше (в этом же чате, за последние "
        "часы) уже было твоё приветствие — не здоровайся снова, просто отвечай по теме "
        "без вступительного 'привет'."
    )
    experience.push_feedback(hint)
    _log(f"repeated_greeting violation in chat {chat_id}: {config.POINTS_REPEATED_GREETING}")
    return config.POINTS_REPEATED_GREETING, "повторное приветствие в рамках одного разговора — тяжёлый штраф"


# ---------------------------------------------------------------------------
# 1. Человечность (детерминированная проверка)
# ---------------------------------------------------------------------------

def score_humanness(sent_texts: list[str]) -> tuple[int, str]:
    """
    sent_texts — все текстовые сообщения, отправленные Тахриком за один ход.
    Возвращает (delta_points, reason).
    """
    if not sent_texts:
        return 0, "сообщений не было"

    reasons = []
    delta = 0

    has_em_dash = any("—" in t for t in sent_texts)
    if has_em_dash:
        delta += config.POINTS_HUMAN_BAD
        reasons.append("использовано длинное тире — минус")
    else:
        delta += config.POINTS_HUMAN_GOOD // 2  # небольшой плюс за отсутствие тире

    total_chars = sum(len(t) for t in sent_texts)
    msg_count = len(sent_texts)

    # если суммарный текст длинный, но отправлен одним куском — не по-человечески
    if total_chars > 220 and msg_count == 1:
        delta += config.POINTS_HUMAN_BAD
        reasons.append("длинный текст одним сообщением вместо нескольких — минус")
    elif msg_count >= 2 and total_chars > 60:
        delta += config.POINTS_HUMAN_GOOD
        reasons.append("сообщение разбито на несколько частей — плюс")

    # отдельные сообщения не должны сами быть "простынями"
    if any(len(t) > 300 for t in sent_texts):
        delta += config.POINTS_HUMAN_BAD
        reasons.append("одно из сообщений слишком длинное — минус")

    return delta, "; ".join(reasons)


# ---------------------------------------------------------------------------
# 2. Ответили / не ответили, реакции (по факту из pleasure.pending)
# ---------------------------------------------------------------------------

def score_engagement_outcomes(pleasure) -> tuple[int, str]:
    due = pleasure.finalize_evaluations()
    if not due:
        return 0, "нечего оценивать"

    delta = 0
    parts = []
    for p in due:
        if p.got_reply:
            delta += config.POINTS_GOT_REPLY
            parts.append(f"msg {p.message_id}: получен ответ (+{config.POINTS_GOT_REPLY})")
        else:
            delta += config.POINTS_NO_REPLY
            parts.append(f"msg {p.message_id}: без ответа ({config.POINTS_NO_REPLY})")

        if p.reaction_count:
            reaction_points = min(p.reaction_count * config.POINTS_PER_REACTION, config.POINTS_PER_REACTION_CAP)
            delta += reaction_points
            parts.append(f"msg {p.message_id}: {p.reaction_count} реакция(й) (+{reaction_points})")

    return delta, "; ".join(parts)


# ---------------------------------------------------------------------------
# 3. Холистическая оценка диалога (LLM)
# ---------------------------------------------------------------------------

def score_dialogue_quality(transcript_text: str) -> tuple[int, str]:
    system_prompt = _load_judge_prompt()
    raw = simple_completion(system_prompt, transcript_text, temperature=0.3)
    try:
        cleaned = raw.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
        data = json.loads(cleaned)
        delta = int(data.get("delta", 0))
        delta = max(config.JUDGE_DIALOGUE_MIN, min(config.JUDGE_DIALOGUE_MAX, delta))
        reasoning = str(data.get("reasoning", ""))
        return delta, reasoning
    except Exception as e:  # noqa: BLE001
        _log(f"не удалось распарсить ответ надзирателя: {raw!r} ({e})")
        return 0, "ошибка парсинга ответа надзирателя"


# 4. "Общался не как все" — анализ ВСЕЙ видимой беседы (не последнего обмена),
#    сравнивая манеру речи Тахрика с тем, как реально общаются остальные
#    участники этого конкретного чата. Если есть расхождение — не только
#    штраф, но и конкретная наводка, что поправить (уходит в experience).
# ---------------------------------------------------------------------------

def score_style_conformity(full_transcript_text: str) -> tuple[int, str | None, str]:
    """Возвращает (delta, hint_or_none, reasoning)."""
    system_prompt = _load_style_prompt()
    raw = simple_completion(system_prompt, full_transcript_text, temperature=0.2)
    try:
        cleaned = raw.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
        data = json.loads(cleaned)
        delta = int(data.get("delta", 0))
        delta = max(config.POINTS_STYLE_DEVIATION_MIN, min(config.POINTS_STYLE_DEVIATION_MAX, delta))
        hint = data.get("hint")
        hint = str(hint).strip() if hint else None
        reasoning = str(data.get("reasoning", ""))
        return delta, hint, reasoning
    except Exception as e:  # noqa: BLE001
        _log(f"не удалось распарсить ответ style-надзирателя: {raw!r} ({e})")
        return 0, None, "ошибка парсинга ответа style-надзирателя"


# ---------------------------------------------------------------------------
# Полный цикл, вызывается из bot.py по расписанию
# ---------------------------------------------------------------------------

def run_judge_cycle(
    pleasure,
    experience,
    chat_id: int,
    sent_texts_since_last_judge: list[str],
    transcript_text: str,
    style_transcript_text: str | None = None,
    incoming_texts: list[str] | None = None,
) -> None:
    total_delta = 0
    log_lines = []

    d_susp, r_susp = check_suspicion(incoming_texts or [])
    if d_susp != 0:
        total_delta += d_susp
        log_lines.append(f"suspicion: {d_susp:+d} ({r_susp})")

    d0, r0 = check_repeated_greeting(pleasure, experience, chat_id, sent_texts_since_last_judge)
    if d0 != 0:
        total_delta += d0
        log_lines.append(f"repeated_greeting: {d0:+d} ({r0})")

    d1, r1 = score_humanness(sent_texts_since_last_judge)
    total_delta += d1
    log_lines.append(f"humanness: {d1:+d} ({r1})")

    d2, r2 = score_engagement_outcomes(pleasure)
    total_delta += d2
    log_lines.append(f"engagement: {d2:+d} ({r2})")

    if pleasure.judge_is_due():
        d3, r3 = score_dialogue_quality(transcript_text)
        total_delta += d3
        log_lines.append(f"dialogue_quality: {d3:+d} ({r3})")
        pleasure.mark_judged()

    if style_transcript_text and pleasure.style_check_is_due():
        d4, hint, r4 = score_style_conformity(style_transcript_text)
        total_delta += d4
        log_lines.append(f"style_conformity: {d4:+d} ({r4})" + (f" | hint: {hint}" if hint else ""))
        if hint:
            experience.push_feedback(hint)
        pleasure.mark_style_checked()

    pleasure.add_points(total_delta, reason="; ".join(log_lines))
    _log(f"total_delta={total_delta:+d} | points={pleasure.points:.1f}/{pleasure.max_points:.1f} | " + " | ".join(log_lines))

    if total_delta <= config.MAJOR_LOSS_THRESHOLD:
        violation_summary = "; ".join(log_lines) if log_lines else f"суммарная потеря {total_delta}"
        force_self_reflection(experience, violation_summary)
