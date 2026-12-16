"""Telegram-бот: показывает результаты полигона и запускает прогоны.

Переменные окружения (на VPS лежат в /etc/asi/bot.env):
    TELEGRAM_TOKEN     токен от @BotFather
    ALLOWED_CHAT_IDS   id чатов через запятую, кому можно командовать
    AUTO_BENCH         1 — после каждого деплоя сразу прогнать полигон и прислать итог

Команды:
    /results  последние результаты
    /bench    полный прогон (около минуты)
    /quick    быстрый прогон
    /status   версия, время работы, когда был последний прогон
    /roadmap  план проекта
    /id       показать id этого чата (работает для всех, нужно для настройки)

Без внешних зависимостей: только стандартная библиотека и numpy.
"""

import html
import json
import os
import sys
import threading
import time
import traceback
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from asi import arena as arena_mod  # noqa: E402
from asi.bench import RESULTS, _commit, bench, render  # noqa: E402

TOKEN = os.environ.get("TELEGRAM_TOKEN", "")
ALLOWED = {int(x) for x in os.environ.get("ALLOWED_CHAT_IDS", "").replace(" ", "").split(",") if x}
API = f"https://api.telegram.org/bot{TOKEN}/"
STARTED = time.time()
_lock = threading.Lock()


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


def latest_text():
    p = RESULTS / "latest.json"
    if not p.exists():
        return "Результатов пока нет. Запустите /bench."
    out = json.loads(p.read_text())
    head = f"Прогон {out['time']}, commit {out['commit']}{' (быстрый)' if out['quick'] else ''}, {out['seconds']} c\n"
    head += "ПРЕДСКАЗАНИЕ. Точность: первые 200 шагов → конец жизни, биты на символ\n\n"
    text = head + render(out, compact=True)
    pa = RESULTS / "arena_latest.json"
    if pa.exists():
        text += "\n\nДЕЙСТВИЕ (арена). " + arena_mod.render(json.loads(pa.read_text()), compact=True)
    return text


def run_bench(chats, quick):
    if not _lock.acquire(blocking=False):
        for c in chats:
            send(c, "Прогон уже идёт, подождите.")
        return
    try:
        for c in chats:
            send(c, "Запускаю " + ("быстрый прогон…" if quick else "полный прогон, около минуты…"))
        bench(quick=quick)
        arena_mod.arena(quick=quick)
        for c in chats:
            send(c, latest_text(), pre=True)
    except Exception:
        for c in chats:
            send(c, "Ошибка прогона:\n" + traceback.format_exc()[-1500:], pre=True)
    finally:
        _lock.release()


def status_text():
    up = int(time.time() - STARTED)
    p = RESULTS / "latest.json"
    last = json.loads(p.read_text())["time"] if p.exists() else "не было"
    return (f"Версия: {_commit()}\nРаботаю: {up // 3600} ч {up % 3600 // 60} мин\n"
            f"Последний прогон: {last}\nИдёт прогон: {'да' if _lock.locked() else 'нет'}")


def handle(msg):
    chat = msg["chat"]["id"]
    cmd = msg.get("text", "").split("@")[0].split()[0] if msg.get("text") else ""
    if cmd == "/id":
        send(chat, f"id этого чата: {chat}")
        return
    if chat not in ALLOWED:
        send(chat, "Нет доступа. Добавьте id этого чата в ALLOWED_CHAT_IDS (узнать: /id).")
        return
    if cmd in ("/start", "/help"):
        send(chat, __doc__.split("Команды:")[1].split("Без внешних")[0].strip(), pre=True)
    elif cmd == "/results":
        send(chat, latest_text(), pre=True)
    elif cmd in ("/bench", "/quick"):
        threading.Thread(target=run_bench, args=([chat], cmd == "/quick"), daemon=True).start()
    elif cmd == "/status":
        send(chat, status_text())
    elif cmd == "/roadmap":
        send(chat, (ROOT / "docs" / "ROADMAP.md").read_text()[:3900])
    else:
        send(chat, "Не знаю такой команды. /help — список.")


def main():
    if not TOKEN:
        sys.exit("Нет TELEGRAM_TOKEN в окружении.")
    for c in ALLOWED:
        send(c, f"Бот запущен, версия {_commit()}.")
    if os.environ.get("AUTO_BENCH") == "1" and ALLOWED:
        threading.Thread(target=run_bench, args=(sorted(ALLOWED), False), daemon=True).start()
    offset = 0
    while True:
        try:
            upd = call("getUpdates", offset=offset, timeout=60)
            for u in upd.get("result", []):
                offset = u["update_id"] + 1
                if "message" in u:
                    try:
                        handle(u["message"])
                    except Exception:
                        traceback.print_exc()
        except Exception:
            traceback.print_exc()
            time.sleep(5)


if __name__ == "__main__":
    main()
