"""Разговор с агентом через Telegram без сервера (шаг 4.34): GitHub Actions по расписанию
(.github/workflows/chat.yml) забирает новые сообщения, ум агента (asi/talk.py) отвечает.

Отвечает только чатам из TELEGRAM_CHAT_ID (секрет репозитория): бот публичный, писать ему
может кто угодно, но говорить агент будет только с владельцем. Остальные сообщения
подтверждаются и отбрасываются. Ответ приходит с задержкой — до следующего запуска
(расписание раз в 10 минут, GitHub может задерживать).

    python bot/chat.py           # забрать сообщения и ответить
    python bot/chat.py --peek    # только узнать, есть ли что отвечать (для workflow)

Сообщения подтверждаются (offset) после ответа: если запуск упал, ответ придёт в следующий
раз, а не потеряется. Ум собирается заново на каждый запуск, засев — от даты: в один день
говоришь с тем же учеником; тело в начале запуска — там, где закончилась его жизнь.
"""

import argparse
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from bot.tg import call, send  # noqa: E402


def owners():
    return {c.strip() for c in os.environ.get("TELEGRAM_CHAT_ID", "").split(",") if c.strip()}


def pending():
    """(сообщения владельца [(chat, text)], id последнего обновления или None)."""
    ups = call("getUpdates", timeout=0).get("result", [])
    mine = []
    for u in ups:
        m = u.get("message") or {}
        chat, text = str(m.get("chat", {}).get("id", "")), m.get("text")
        if chat in owners() and text:
            mine.append((chat, text))
    return mine, (ups[-1]["update_id"] if ups else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--peek", action="store_true")
    a = ap.parse_args()
    if not os.environ.get("TELEGRAM_TOKEN") or not owners():
        print("Нет TELEGRAM_TOKEN или TELEGRAM_CHAT_ID — говорить не с кем.")
        return
    mine, last = pending()
    if a.peek:
        out = os.environ.get("GITHUB_OUTPUT")
        if out:
            with open(out, "a") as f:
                f.write(f"has={'1' if mine else '0'}\n")
        print(f"сообщений владельца: {len(mine)}")
        if not mine and last is not None:
            call("getUpdates", offset=last + 1, timeout=0)     # чужие — отбросить
        return
    if mine:
        from asi import talk
        mind = talk.Mind(talk.config(), int(time.strftime("%Y%m%d")))
        for chat, text in mine:
            send(chat, mind.reply(text)[0])
    if last is not None:
        call("getUpdates", offset=last + 1, timeout=0)
    print(f"ответил на {len(mine)}")


if __name__ == "__main__":
    main()
