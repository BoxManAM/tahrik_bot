"""
Утилиты для имён участников.

По просьбе: бот должен обращаться к людям по их отображаемому имени
(first_name), а не по @тэгу, и писать это имя русскими буквами, даже если
у человека имя/ник задано латиницей в Telegram.
"""

import re

# Порядок важен: сначала длинные сочетания букв, потом одиночные буквы.
_MULTI = [
    ("shch", "щ"), ("sch", "щ"),
    ("yo", "ё"), ("yu", "ю"), ("ya", "я"),
    ("zh", "ж"), ("kh", "х"), ("ts", "ц"), ("ch", "ч"), ("sh", "ш"),
    ("ye", "е"), ("yi", "йи"), ("ii", "ий"),
]

_SINGLE = {
    "a": "а", "b": "б", "c": "к", "d": "д", "e": "е", "f": "ф", "g": "г",
    "h": "х", "i": "и", "j": "дж", "k": "к", "l": "л", "m": "м", "n": "н",
    "o": "о", "p": "п", "q": "к", "r": "р", "s": "с", "t": "т", "u": "у",
    "v": "в", "w": "в", "x": "кс", "y": "й", "z": "з",
}

_LATIN_RE = re.compile(r"[A-Za-z]")


def _translit_word(word: str) -> str:
    lower = word.lower()
    out = []
    i = 0
    while i < len(lower):
        matched = False
        for pattern, repl in _MULTI:
            if lower.startswith(pattern, i):
                out.append(repl)
                i += len(pattern)
                matched = True
                break
        if not matched:
            ch = lower[i]
            out.append(_SINGLE.get(ch, ch))
            i += 1
    result = "".join(out)
    # сохраняем заглавную первую букву, если в оригинале имя было с большой буквы
    if word[:1].isupper() and result:
        result = result[0].upper() + result[1:]
    return result


def to_cyrillic(name: str) -> str:
    """Если имя написано латиницей — транслитерирует в кириллицу. Кириллицу не трогает."""
    if not name:
        return name
    if not _LATIN_RE.search(name):
        return name  # уже кириллица (или цифры/эмодзи) — оставляем как есть
    # обрабатываем по словам, чтобы не портить пробелы/дефисы/эмодзи в нике
    parts = re.split(r"(\s+)", name)
    return "".join(_translit_word(p) if _LATIN_RE.search(p) else p for p in parts)


def display_name(user) -> str:
    """
    Отображаемое имя человека для использования В ТЕКСТЕ сообщений бота —
    ПЕРВОЕ ИМЯ (first_name), а не @username, транслитерированное в кириллицу
    если оно на латинице. username используется только как самый последний
    резерв, если у пользователя вообще не задано имя.
    """
    if user is None:
        return "кто-то"
    first = getattr(user, "first_name", None)
    if first:
        return to_cyrillic(first.strip())
    username = getattr(user, "username", None)
    if username:
        return to_cyrillic(username)
    return str(getattr(user, "id", "кто-то"))
