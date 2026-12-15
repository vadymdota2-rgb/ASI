"""Разовый отчёт в Telegram: отправляет results/latest.json и выходит.
Используется из GitHub Actions (workflow report), сервер не нужен.

Переменные окружения: TELEGRAM_TOKEN, TELEGRAM_CHAT_ID (можно несколько через запятую).
"""

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from bot.telegram_bot import latest_text, send  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--text-file", help="отправить этот текст вместо результатов полигона")
    ap.add_argument("--header", default=os.environ.get("REPORT_HEADER", ""))
    a = ap.parse_args()
    chats = [c.strip() for c in os.environ.get("TELEGRAM_CHAT_ID", "").split(",") if c.strip()]
    if not os.environ.get("TELEGRAM_TOKEN") or not chats:
        sys.exit("Нет TELEGRAM_TOKEN или TELEGRAM_CHAT_ID.")
    body = Path(a.text_file).read_text() if a.text_file else latest_text()
    for c in chats:
        if a.header.strip():
            send(c, a.header.strip())
        send(c, body, pre=True)


if __name__ == "__main__":
    main()
