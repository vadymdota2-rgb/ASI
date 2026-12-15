# ASI from scratch

Исследовательский проект: строим разум с нуля, без готовых обученных моделей,
шаг за шагом, и каждый шаг меряем честно.

Это не ASI и пока не близко к нему. Это лаборатория, в которой проверяются
идеи, ведущие к нему. План — в [docs/ROADMAP.md](docs/ROADMAP.md).

## Как устроено

```
asi/
  worlds.py          миры полигона: потоки символов, каждый проверяет одну способность
  bench.py           полигон: прогоняет разумы по мирам, пишет results/*.json
  learners/
    base.py          интерфейс разума: predict() -> вероятности, update(символ)
    baselines.py     базовые уровни: случайный, статистика, нейросеть
    __init__.py      реестр LEARNERS
bot/telegram_bot.py  Telegram-бот на VPS: результаты и запуск прогонов по командам
bot/notify.py        разовый отчёт в Telegram (из GitHub Actions)
deploy/              установка на VPS (systemd), пример настроек бота
tests/               быстрые проверки
.claude/skills/      навыки для Claude Code: как работать с проектом
```

Разум рождается в потоке без знаний и на каждом шаге предсказывает следующий
символ. Перезапусков нет: учится всю жизнь.

| Мир | Проверяет | Потолок точности |
|---|---|---|
| цикл | заметить повтор | 100% |
| счётчик | понять правило | 100% |
| копия | рабочая память | ~62% |
| сложение | арифметика | ~74% |
| большое сложение | понять правило, а не заучить (10 000 вариантов) | ~64% |
| сложение 3 разр. | цепочка переносов | ~58% |
| сложение 4 разр. | длинная цепочка переносов | ~55% |
| шум | честная неуверенность | — (меряем биты) |
| смена правил | переучивание | ~100% |

Мера: точность в первые 200 шагов (главное — скорость обучения), на шагах
200–1000, в конце жизни, и биты на символ в конце (меньше — лучше).

## Запуск локально

```bash
pip install -r requirements.txt
python -m unittest discover -s tests   # проверки
python -m asi.bench --quick            # быстрый прогон, ~2 с
python -m asi.bench                    # полный прогон, ~20 с
python -m asi.bench --learners core,core2,core3   # по умолчанию: ngram,net,core2,core3
```

## Отчёты в Telegram без сервера (сейчас основной способ)

Каждый пуш в `main` → GitHub Actions (workflow `report`) прогоняет полный
полигон → таблица приходит в Telegram. Вручную: Actions → report → Run workflow.
Результат также виден на странице запуска (Summary) и скачивается как artifact.

Настроить один раз:

1. [@BotFather](https://t.me/BotFather) → `/newbot` → токен. Напишите своему боту любое сообщение (иначе он не сможет писать вам).
2. Узнайте свой id: напишите [@userinfobot](https://t.me/userinfobot).
3. Репозиторий → Settings → Secrets and variables → Actions → New repository secret:
   `TELEGRAM_TOKEN` и `TELEGRAM_CHAT_ID`.

Без секретов прогон всё равно идёт, а результат виден в Summary.

## Telegram-бот на VPS (позже, для команд /bench, /status)

1. В Telegram напишите [@BotFather](https://t.me/BotFather) → `/newbot` → получите токен.
2. Токен кладётся только на сервер в `/etc/asi/bot.env`. Не в код, не в чат, не в GitHub.
3. Напишите своему боту `/id`, получите id чата и впишите его в `ALLOWED_CHAT_IDS`.

Команды: `/results`, `/bench`, `/quick`, `/status`, `/roadmap`, `/id`.
При `AUTO_BENCH=1` бот после каждого деплоя сам прогоняет полигон и присылает итог.

## Деплой на VPS

Каждый пуш в `main` → тесты → код копируется на сервер в `/opt/asi` →
`deploy/setup.sh` ставит зависимости и перезапускает сервис `asi-bot`.

Один раз настроить:

1. **Сервер.** Ubuntu/Debian, пользователь с `sudo` без пароля (или root).
2. **Ключ для деплоя.** На своём компьютере:
   `ssh-keygen -t ed25519 -f asi_deploy -N ""`
   Содержимое `asi_deploy.pub` добавьте на сервере в `~/.ssh/authorized_keys`.
3. **Секреты GitHub** (Settings → Secrets and variables → Actions):
   `VPS_HOST`, `VPS_USER`, `VPS_SSH_KEY` (содержимое файла `asi_deploy`), при
   необходимости `VPS_PORT`.
4. Запустите деплой: Actions → deploy → Run workflow. Первый запуск создаст
   `/etc/asi/bot.env`.
5. **Настройки бота** на сервере:
   `sudo nano /etc/asi/bot.env` → впишите `TELEGRAM_TOKEN` и `ALLOWED_CHAT_IDS`,
   затем `sudo systemctl restart asi-bot`.

Логи: `journalctl -u asi-bot -f`.

Пока секреты не заданы, деплой пропускается с предупреждением, а тесты работают.

## Как добавить свой разум

См. `.claude/skills/add-learner/SKILL.md`. Коротко: класс с `predict()` и
`update()` в `asi/learners/`, строка в `LEARNERS`, прогон полигона.
