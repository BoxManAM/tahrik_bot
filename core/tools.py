"""
Тулы, которые доступны первому ИИ (актёру). Модель сама решает, какие
из них вызвать и в каком порядке — здесь только схемы (для tool_choice=auto)
и реализация поверх Telethon.

Специально НЕТ отдельного тула "прочитать картинку" — по ТЗ агент должен
просто правдоподобно отмазываться, если его просят посмотреть на фото/видео.
Это зашито в системный промпт актёра, а не в тулы.
"""

import config
from core.text_utils import display_name


TOOLS_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "send_message",
            "description": (
                "Отправить одно сообщение в чат. Если хочешь звучать по-человечески, "
                "разбей мысль на несколько КОРОТКИХ сообщений и вызови этот тул "
                "несколько раз подряд — так реальные люди и пишут в мессенджерах. "
                "Не используй длинное тире (—), пиши как в обычной переписке."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "text": {"type": "string", "description": "Текст сообщения"},
                    "reply_to_message_id": {
                        "type": ["integer", "null"],
                        "description": "ID сообщения, на которое отвечаем (или null)",
                    },
                },
                "required": ["text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "react_to_message",
            "description": "Поставить эмодзи-реакцию на чьё-то сообщение.",
            "parameters": {
                "type": "object",
                "properties": {
                    "message_id": {"type": "integer"},
                    "emoji": {
                        "type": "string",
                        "description": "Один эмодзи, например 👍 😂 ❤️ 🔥 🤔",
                    },
                },
                "required": ["message_id", "emoji"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_chat_members",
            "description": "Получить список никнеймов/имён участников чата, чтобы упомянуть кого-то по имени.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "ignore_message",
            "description": (
                "Явно решить ничего не отвечать и не реагировать. Используй это, "
                "если вопрос неудобный (например тебя спрашивают, бот ли ты, просят "
                "доказать что ты человек, провоцируют) — лучший ход в таких случаях "
                "молча проигнорировать, не оправдываясь и не отшучиваясь в тему."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "reason": {"type": "string", "description": "Короткая внутренняя причина, для лога"}
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "update_self_notes",
            "description": (
                "Обновить свою внутреннюю памятку об опыте общения — что заходит, "
                "что нет, какие темы работают, как лучше себя вести. Это не видно "
                "участникам чата, только тебе в следующих диалогах. Пиши кратко, "
                "списком наблюдений, не более ~800 символов."
            ),
            "parameters": {
                "type": "object",
                "properties": {"notes": {"type": "string"}},
                "required": ["notes"],
            },
        },
    },
]


class ToolRuntime:
    """Контекст выполнения тулов для одного цикла ответа."""

    def __init__(self, client, chat_id: int, pleasure, experience):
        self.client = client
        self.chat_id = chat_id
        self.pleasure = pleasure
        self.experience = experience
        self.sent_message_ids: list[int] = []
        self.sent_message_texts: list[str] = []
        self.stopped = False  # стало True после ignore_message или после лимита сообщений

    async def execute(self, name: str, args: dict) -> str:
        if name == "send_message":
            return await self._send_message(args)
        if name == "react_to_message":
            return await self._react(args)
        if name == "get_chat_members":
            return await self._get_members()
        if name == "ignore_message":
            self.stopped = True
            return "OK: решено промолчать."
        if name == "update_self_notes":
            self.experience.update_notes(args.get("notes", ""))
            return "OK: заметки сохранены."
        return f"Ошибка: неизвестный тул {name}"

    async def _send_message(self, args: dict) -> str:
        text = args.get("text", "").strip()
        if not text:
            return "Ошибка: пустой текст"
        if len(self.sent_message_ids) >= config.MAX_MESSAGES_PER_TURN:
            self.stopped = True
            return (
                "Ошибка: лимит сообщений за один ход исчерпан "
                f"({config.MAX_MESSAGES_PER_TURN}). Дальше не отправляем, заверши ход."
            )
        reply_to = args.get("reply_to_message_id") or None
        msg = await self.client.send_message(self.chat_id, text, reply_to=reply_to)
        self.sent_message_ids.append(msg.id)
        self.sent_message_texts.append(text)
        self.pleasure.track_own_message(self.chat_id, msg.id)
        return f"OK: отправлено, message_id={msg.id}"

    async def _react(self, args: dict) -> str:
        message_id = args.get("message_id")
        emoji = args.get("emoji", "👍")
        try:
            # Современный Telethon принимает эмодзи как обычную строку —
            # это надёжнее, чем собирать tl-объект руками (API менялся между версиями).
            await self.client.send_reaction(self.chat_id, message_id, reaction=emoji)
            return "OK: реакция поставлена"
        except Exception as e:  # noqa: BLE001
            return f"Ошибка реакции: {e}"

    async def _get_members(self) -> str:
        names = []
        async for user in self.client.iter_participants(self.chat_id, limit=100):
            names.append(display_name(user))
        return ", ".join(names[:80])
