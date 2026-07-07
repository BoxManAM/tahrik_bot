"""
Хранилище состояния в локальных JSON-файлах.

Два независимых файла:
- pleasure_state.json   — очки удовольствия, потолок, кулдауны, очередь
                           "своих" сообщений, ожидающих оценки (ответили/
                           поставили реакцию или нет)
- actor_experience.json — то, что первый ИИ сам пишет о себе между
                           диалогами (какие темы заходят, что не заходит,
                           стиль, который стоит подкрутить и т.п.)

Всё простое, без БД — но с блокировкой файлов от гонок при записи
(на случай если несколько корутин пишут почти одновременно).
"""

import json
import os
import time
import threading
from dataclasses import dataclass, field, asdict
from typing import Optional

import config

_lock = threading.Lock()


def _read_json(path: str, default: dict) -> dict:
    if not os.path.exists(path):
        return default
    with open(path, "r", encoding="utf-8") as f:
        try:
            return json.load(f)
        except json.JSONDecodeError:
            return default


def _write_json(path: str, data: dict) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp_path = path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(tmp_path, path)


# ---------------------------------------------------------------------------
# Pleasure economy
# ---------------------------------------------------------------------------

@dataclass
class PendingMessage:
    """Собственное сообщение Тахрика, ждущее оценки реакции чата."""
    chat_id: int
    message_id: int
    sent_ts: float
    evaluated: bool = False
    got_reply: bool = False
    reaction_count: int = 0


class PleasureState:
    def __init__(self):
        with _lock:
            data = _read_json(config.PLEASURE_STATE_PATH, {})
        now = time.time()
        self.points: float = data.get("points", config.PLEASURE_START)
        self.max_points: float = data.get("max_points", config.PLEASURE_START)
        self.last_update_ts: float = data.get("last_update_ts", now)
        self.last_unprompted_speak_ts: float = data.get("last_unprompted_speak_ts", 0.0)
        self.last_direct_reply_ts: float = data.get("last_direct_reply_ts", 0.0)
        self.last_judge_ts: float = data.get("last_judge_ts", now)
        self.messages_since_last_judge: int = data.get("messages_since_last_judge", 0)
        self.last_style_check_ts: float = data.get("last_style_check_ts", now)
        self.messages_since_last_style_check: int = data.get("messages_since_last_style_check", 0)
        self.pending: list[PendingMessage] = [
            PendingMessage(**p) for p in data.get("pending", [])
        ]
        # message_id последнего сообщения в каждом чате, которое уже было
        # учтено в каком-то ходу актёра — нужно, чтобы следующий ход видел
        # только ДЕЙСТВИТЕЛЬНО новую часть переписки, а не весь диалог заново
        self.last_handled_message_id: dict[str, int] = data.get("last_handled_message_id", {})
        # когда бот последний раз здоровался в каждом чате — чтобы не
        # здороваться повторно в рамках одного и того же разговора
        self.last_greeting_ts: dict[str, float] = data.get("last_greeting_ts", {})
        self._apply_decay(now)

    # -- decay ---------------------------------------------------------
    def _apply_decay(self, now: float) -> None:
        elapsed_hours = max(0.0, (now - self.last_update_ts) / 3600.0)
        if elapsed_hours > 0:
            self.points = max(0.0, self.points - config.DECAY_PER_HOUR * elapsed_hours)
        self.last_update_ts = now

    def refresh(self) -> None:
        self._apply_decay(time.time())
        self.save()

    # -- points ----------------------------------------------------------
    def add_points(self, delta: float, reason: str = "") -> None:
        self._apply_decay(time.time())  # сначала "досчитываем" затухание, потом добавляем очки
        self.points = max(0.0, self.points + delta)
        self._check_level_up()
        self.save()

    def _check_level_up(self) -> None:
        while self.points >= self.max_points:
            self.max_points = round(self.max_points * config.LEVEL_UP_GROWTH, 2)

    def ratio(self) -> float:
        self._apply_decay(time.time())  # затухание считается лениво при каждом чтении, не только раз в 15 минут
        if self.max_points <= 0:
            return 0.0
        return self.points / self.max_points

    def is_below_floor(self) -> bool:
        return self.ratio() < config.FLOOR_RATIO

    def can_speak_unprompted(self) -> bool:
        below_trigger = self.ratio() < config.SPEAK_TRIGGER_RATIO
        cooldown_min = (
            config.UNPROMPTED_COOLDOWN_MIN_CRITICAL if self.is_below_floor() else config.UNPROMPTED_COOLDOWN_MIN
        )
        cooldown_ok = (time.time() - self.last_unprompted_speak_ts) > cooldown_min * 60
        return below_trigger and cooldown_ok

    def mark_unprompted_speak(self) -> None:
        self.last_unprompted_speak_ts = time.time()
        self.save()

    def can_reply_direct(self) -> bool:
        return (time.time() - self.last_direct_reply_ts) > config.DIRECT_REPLY_COOLDOWN_SEC

    def mark_direct_reply(self) -> None:
        self.last_direct_reply_ts = time.time()
        self.save()

    # -- pending messages (для оценки ответили/реакции) ------------------
    def track_own_message(self, chat_id: int, message_id: int) -> None:
        self.pending.append(PendingMessage(chat_id=chat_id, message_id=message_id, sent_ts=time.time()))
        self.save()

    def due_for_evaluation(self) -> list[PendingMessage]:
        """Сообщения, для которых окно ожидания ответа истекло и их пора засчитать."""
        cutoff = time.time() - config.REPLY_WINDOW_MIN * 60
        return [p for p in self.pending if not p.evaluated and p.sent_ts < cutoff]

    def mark_reply_received(self, chat_id: int, replied_to_message_id: int) -> None:
        for p in self.pending:
            if p.chat_id == chat_id and p.message_id == replied_to_message_id and not p.evaluated:
                p.got_reply = True

    def bump_reaction(self, chat_id: int, message_id: int) -> None:
        for p in self.pending:
            if p.chat_id == chat_id and p.message_id == message_id:
                p.reaction_count += 1

    def finalize_evaluations(self) -> list[PendingMessage]:
        """Забирает истёкшие записи, помечает их обработанными, чистит старые."""
        due = self.due_for_evaluation()
        for p in due:
            p.evaluated = True
        # держим список компактным
        self.pending = [p for p in self.pending if not p.evaluated][-200:] + due
        self.save()
        return due

    # -- судейский таймер --------------------------------------------------
    def register_actor_message(self) -> None:
        self.messages_since_last_judge += 1
        self.messages_since_last_style_check += 1
        self.save()

    def judge_is_due(self) -> bool:
        by_count = self.messages_since_last_judge >= config.JUDGE_EVERY_N_MESSAGES
        by_time = (time.time() - self.last_judge_ts) > config.JUDGE_EVERY_MIN * 60
        return by_count or (by_time and self.messages_since_last_judge > 0)

    def mark_judged(self) -> None:
        self.messages_since_last_judge = 0
        self.last_judge_ts = time.time()
        self.save()

    # -- расписание проверки "общался не как все" --------------------------
    def style_check_is_due(self) -> bool:
        by_count = self.messages_since_last_style_check >= config.STYLE_CHECK_EVERY_N_MESSAGES
        by_time = (time.time() - self.last_style_check_ts) > config.STYLE_CHECK_EVERY_MIN * 60
        return by_count or (by_time and self.messages_since_last_style_check > 0)

    def mark_style_checked(self) -> None:
        self.messages_since_last_style_check = 0
        self.last_style_check_ts = time.time()
        self.save()

    # -- "что уже обработано" по каждому чату (для актуального контекста) --
    def get_last_handled(self, chat_id: int) -> int | None:
        return self.last_handled_message_id.get(str(chat_id))

    def mark_handled(self, chat_id: int, message_id: int) -> None:
        current = self.last_handled_message_id.get(str(chat_id), 0)
        self.last_handled_message_id[str(chat_id)] = max(current, message_id)
        self.save()

    # -- когда последний раз здоровался в чате --------------------------
    def get_last_greeting_ts(self, chat_id: int) -> float:
        return self.last_greeting_ts.get(str(chat_id), 0.0)

    def mark_greeting(self, chat_id: int) -> None:
        self.last_greeting_ts[str(chat_id)] = time.time()
        self.save()

    # -- persistence -------------------------------------------------------
    def save(self) -> None:
        with _lock:
            _write_json(
                config.PLEASURE_STATE_PATH,
                {
                    "points": self.points,
                    "max_points": self.max_points,
                    "last_update_ts": self.last_update_ts,
                    "last_unprompted_speak_ts": self.last_unprompted_speak_ts,
                    "last_direct_reply_ts": self.last_direct_reply_ts,
                    "last_judge_ts": self.last_judge_ts,
                    "messages_since_last_judge": self.messages_since_last_judge,
                    "last_style_check_ts": self.last_style_check_ts,
                    "messages_since_last_style_check": self.messages_since_last_style_check,
                    "pending": [asdict(p) for p in self.pending],
                    "last_handled_message_id": self.last_handled_message_id,
                    "last_greeting_ts": self.last_greeting_ts,
                },
            )


# ---------------------------------------------------------------------------
# Actor self-notes ("опыт", который агент сам себе пишет и потом читает)
# ---------------------------------------------------------------------------

class ActorExperience:
    def __init__(self):
        with _lock:
            data = _read_json(config.ACTOR_EXPERIENCE_PATH, {})
        self.notes: str = data.get("notes", "")
        self.history: list[dict] = data.get("history", [])
        # очередь наводок от надзирателя (правило: "общался не как все" -> подсказка,
        # что стоит поправить в промпте/поведении). Каждый элемент:
        # {"text": str, "created_ts": float, "shown_count": int}
        self.pending_feedback: list[dict] = data.get("pending_feedback", [])

    def update_notes(self, new_notes: str) -> None:
        """Актёр сам вызывает это (через тул update_self_notes)."""
        if self.notes:
            self.history.append({"ts": time.time(), "notes": self.notes})
            self.history = self.history[-30:]
        self.notes = new_notes.strip()
        # предполагаем, что раз актёр сам сел переписывать заметки — он учёл
        # то, на что ему указывал надзиратель, поэтому очередь наводок чистим
        self.pending_feedback = []
        self.save()

    def push_feedback(self, text: str) -> None:
        """Надзиратель кладёт сюда конкретную наводку, что поправить."""
        text = text.strip()
        if not text:
            return
        # не дублируем одну и ту же наводку подряд
        if self.pending_feedback and self.pending_feedback[-1]["text"] == text:
            return
        self.pending_feedback.append({"text": text, "created_ts": time.time(), "shown_count": 0})
        self.save()

    def consume_feedback_for_prompt(self) -> str:
        """
        Вызывается при сборке системного промпта актёра. Возвращает текстовый
        блок с активными наводками (и увеличивает счётчик показов). Если
        какая-то наводка была показана слишком много раз, а актёр так и не
        отредактировал заметки сам — система принудительно вписывает её в
        постоянные заметки, чтобы обратная связь надзирателя не терялась.
        """
        if not self.pending_feedback:
            return ""

        still_pending = []
        auto_applied = []
        for item in self.pending_feedback:
            item["shown_count"] += 1
            if item["shown_count"] > config.AUTO_APPLY_FEEDBACK_AFTER_TURNS:
                auto_applied.append(item["text"])
            else:
                still_pending.append(item)

        if auto_applied:
            merged = (self.notes + "\n" if self.notes else "") + "\n".join(f"- {t}" for t in auto_applied)
            self.notes = merged.strip()[-2000:]
            if self.notes:
                self.history.append({"ts": time.time(), "notes": self.notes})
                self.history = self.history[-30:]

        self.pending_feedback = still_pending
        self.save()

        if not still_pending:
            return ""

        lines = [f"- {item['text']}" for item in still_pending]
        return (
            "\n\nНадзиратель обратил внимание, что твой стиль общения местами "
            "выбивается из того, как реально общаются в этом чате. Конкретные "
            "замечания:\n" + "\n".join(lines) +
            "\nУчти это в следующих сообщениях. Если согласен с замечанием — "
            "стоит вызвать update_self_notes и зафиксировать это в своей памяти, "
            "чтобы не наступать на те же грабли."
        )

    def save(self) -> None:
        with _lock:
            _write_json(
                config.ACTOR_EXPERIENCE_PATH,
                {
                    "notes": self.notes,
                    "history": self.history,
                    "pending_feedback": self.pending_feedback,
                },
            )
