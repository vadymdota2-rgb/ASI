---
name: deploy
description: Как код попадает на VPS и в Telegram-бота. Используй, когда что-то меняешь в bot/ или deploy/, или когда деплой не работает.
---

# Деплой

Пуш в `main` → `.github/workflows/deploy.yml`: тесты → rsync в `/opt/asi` → `sudo bash /opt/asi/deploy/setup.sh`
→ перезапуск systemd-сервиса `asi-bot`. В `/opt/asi/REVISION` кладётся хеш коммита — его показывает бот.

- Секреты (VPS_HOST, VPS_USER, VPS_SSH_KEY, VPS_PORT) задаёт только владелец в настройках GitHub.
  Никогда не проси прислать их в чат и не пиши их в файлы.
- Токен бота живёт только в `/etc/asi/bot.env` на сервере.
- `setup.sh` должен оставаться идемпотентным: его запускают при каждом деплое.
- Сервис работает от пользователя `asi` и может писать только в `/opt/asi/results`.
- Бот без внешних зависимостей (urllib). Новые команды — в `handle()` в `bot/telegram_bot.py`,
  и проверь их офлайн: `import bot.telegram_bot as b; b.send = lambda c, t, pre=False: print(t); b.ALLOWED = {1}; b.handle({"chat": {"id": 1}, "text": "/status"})`.

Отладка на сервере: `journalctl -u asi-bot -f`, `systemctl status asi-bot`.
