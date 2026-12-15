#!/usr/bin/env bash
# Установка и обновление на VPS (Ubuntu/Debian). Идемпотентно: можно запускать сколько угодно раз.
# Запускается автоматически из GitHub Actions после копирования кода в /opt/asi,
# либо вручную:  sudo bash /opt/asi/deploy/setup.sh
set -euo pipefail

APP=/opt/asi
ENV_FILE=/etc/asi/bot.env

if ! command -v python3 >/dev/null || ! python3 -c "import venv" 2>/dev/null; then
  apt-get update -y && apt-get install -y python3 python3-venv
fi

id asi >/dev/null 2>&1 || useradd --system --home "$APP" --shell /usr/sbin/nologin asi

python3 -m venv "$APP/.venv"
"$APP/.venv/bin/pip" install -q --upgrade pip
"$APP/.venv/bin/pip" install -q -r "$APP/requirements.txt"

mkdir -p "$APP/results" /etc/asi
chown -R asi:asi "$APP/results"

if [ ! -f "$ENV_FILE" ]; then
  cp "$APP/deploy/bot.env.example" "$ENV_FILE"
  chmod 600 "$ENV_FILE"
  echo "Создан $ENV_FILE — впишите туда TELEGRAM_TOKEN и ALLOWED_CHAT_IDS, затем: systemctl restart asi-bot"
fi

cp "$APP/deploy/asi-bot.service" /etc/systemd/system/asi-bot.service
systemctl daemon-reload
systemctl enable asi-bot >/dev/null 2>&1

if grep -q '^TELEGRAM_TOKEN=.\+' "$ENV_FILE"; then
  systemctl restart asi-bot
  echo "asi-bot перезапущен"
else
  echo "TELEGRAM_TOKEN не задан в $ENV_FILE — бот не запущен"
fi
