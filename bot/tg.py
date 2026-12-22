"""Telegram API без внешних зависимостей (urllib): запрос с повторами, отправка длинного
текста частями. Лёгкий модуль — его берёт и bot/chat.py, которому не нужен весь агент."""

import html
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request

TOKEN = os.environ.get("TELEGRAM_TOKEN", "")
API = f"https://api.telegram.org/bot{TOKEN}/"


def call(method, **params):
    """Запрос к Telegram с повторами: обрыв связи не должен терять отчёт."""
    data = urllib.parse.urlencode(params).encode()
    for attempt in range(5):
        try:
            with urllib.request.urlopen(API + method, data=data, timeout=70) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            if e.code != 429 and e.code < 500:
                raise                                  # ошибка в запросе — повтор не поможет
            err = e
        except (urllib.error.URLError, ConnectionError, TimeoutError) as e:
            err = e
        time.sleep(2 ** attempt)
    raise err


def chunks(text, limit=3800):
    """Разрезать по строкам (не посреди строки и не посреди HTML-сущности)."""
    out, cur = [], ""
    for line in text.splitlines(keepends=True):
        while len(line) > limit:
            out.append(cur + line[:limit - len(cur)]) if cur else out.append(line[:limit])
            line = line[limit - len(cur):] if cur else line[limit:]
            cur = ""
        if len(cur) + len(line) > limit:
            out.append(cur)
            cur = ""
        cur += line
    if cur:
        out.append(cur)
    return out


def send(chat, text, pre=False):
    for part in chunks(text):
        body = f"<pre>{html.escape(part)}</pre>" if pre else part
        call("sendMessage", chat_id=chat, text=body, parse_mode="HTML" if pre else "")
