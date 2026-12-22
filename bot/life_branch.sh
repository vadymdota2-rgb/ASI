#!/usr/bin/env bash
# Состояние жизни агента (asi/life.py) — в ветке `life`, не в main: история main чистая,
# а пуши жизни не запускают тесты, отчёт и деплой.
#   bash bot/life_branch.sh load            -> life.json (пустой, если жизни ещё нет: агент родится)
#   bash bot/life_branch.sh save "сообщение" <- life.json
set -euo pipefail
case "${1:-}" in
  load)
    if git fetch -q --depth=1 origin life 2>/dev/null; then
      git show FETCH_HEAD:state.json > life.json
      echo "жизнь продолжается"
    else
      : > life.json
      echo "ветки life нет — агент родится"
    fi
    ;;
  save)
    wt="${RUNNER_TEMP:-/tmp}/life-wt"
    rm -rf "$wt"
    git worktree prune
    if git fetch -q --depth=1 origin life 2>/dev/null; then
      git worktree add -q --detach "$wt" FETCH_HEAD
    else
      git worktree add -q --detach "$wt" HEAD
      (cd "$wt" && git checkout -q --orphan life-new && git rm -rqf .)
    fi
    cp life.json "$wt/state.json"
    cd "$wt"
    git add state.json
    if git diff --cached --quiet; then
      echo "жизнь не изменилась"
      exit 0
    fi
    git -c user.name=asi-life -c user.email="41898282+github-actions[bot]@users.noreply.github.com" \
      commit -q -m "${2:-жизнь}"
    git push -q origin HEAD:refs/heads/life
    echo "жизнь сохранена"
    ;;
  *) echo "использование: life_branch.sh load|save [сообщение]"; exit 2 ;;
esac
