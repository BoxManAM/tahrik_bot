"""
Тонкая обёртка над DeepSeek Chat Completions API (OpenAI-совместимый формат).
Поддерживает tool calling — модель сама решает, какие функции вызвать.
"""

import json
import time

import requests

import config


class DeepSeekError(RuntimeError):
    pass


_RETRYABLE_STATUS = {408, 409, 429, 500, 502, 503, 504}


def chat_completion(
    messages: list[dict],
    tools: list[dict] | None = None,
    temperature: float = 0.9,
    max_tokens: int = 800,
) -> dict:
    """
    Делает запрос к DeepSeek с ретраями на транзиентные ошибки (сеть,
    таймауты, 429/5xx). Возвращает сырое сообщение ассистента:
    {"role": "assistant", "content": "...", "tool_calls": [...]}
    """
    headers = {
        "Authorization": f"Bearer {config.DEEPSEEK_API_KEY}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": config.DEEPSEEK_MODEL,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = "auto"

    last_error: Exception | None = None
    for attempt in range(config.DEEPSEEK_MAX_RETRIES):
        try:
            resp = requests.post(
                f"{config.DEEPSEEK_BASE_URL}/v1/chat/completions",
                headers=headers,
                data=json.dumps(payload),
                timeout=config.DEEPSEEK_TIMEOUT_SEC,
            )
        except requests.RequestException as e:
            last_error = e
        else:
            if resp.status_code == 200:
                data = resp.json()
                try:
                    return data["choices"][0]["message"]
                except (KeyError, IndexError) as e:
                    raise DeepSeekError(f"Неожиданный формат ответа DeepSeek: {data!r}") from e

            last_error = DeepSeekError(f"DeepSeek {resp.status_code}: {resp.text[:500]}")
            if resp.status_code not in _RETRYABLE_STATUS:
                raise last_error  # ошибки вроде 401/400 повторять бессмысленно

        if attempt < config.DEEPSEEK_MAX_RETRIES - 1:
            time.sleep(config.DEEPSEEK_RETRY_BACKOFF_BASE * (2 ** attempt))

    raise last_error or DeepSeekError("DeepSeek: исчерпаны попытки без ответа")


def simple_completion(system_prompt: str, user_prompt: str, temperature: float = 0.7) -> str:
    """Для не-агентных вызовов (например, надзиратель просто возвращает JSON)."""
    msg = chat_completion(
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        tools=None,
        temperature=temperature,
    )
    return msg.get("content") or ""
