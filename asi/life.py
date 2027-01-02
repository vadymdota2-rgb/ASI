"""Непрерывная жизнь агента (шаг 4.35).

    python -m asi.life day  --state life.json     # прожить следующий день (раз в сутки)
    python -m asi.life talk --state life.json "кнопка"   # сказать агенту (из консоли)
    python -m asi.life show --state life.json     # дневник

До сих пор каждый прогон рождал агента заново. Теперь у него одна жизнь: каждый день — новый
мир-загадка (генератор asi/exam.py), DAY шагов в нём, учитель называет вещи. Из дня в день
переходит то, что агент сам выучил:
  словарь           — сколько раз какое слово звучало рядом с какой вещью (asi/agents/words.py);
  память правил     — какие формы правил объясняли двери прошлых миров (asi/agents/memory.py);
  дневник           — по дню: правило мира, понял ли (мера экзамена «правило понято»), что
                      думает о двери, сколько слов знает, вред.
Разговор (bot/chat.py) идёт с агентом сегодняшнего дня: день восстанавливается точно
(агент детерминирован), шаги тела в разговорах дописываются и повторяются.

Состояние — небольшой JSON без личных данных: тексты сообщений человека не хранятся, только
число разговоров. Живёт в ветке `life` репозитория (.github/workflows/life.yml), не в main.
"""

import argparse
import json
import os
import random
import sys
import time
from collections import Counter
from pathlib import Path

from . import exam
from . import words as W
from .agents.causal import CausalAgent
from .agents.grid import RIDDLE, TYPE_NAMES
from .agents.memory import RuleMemory, lessons
from .agents import laws as LW
from .agents.words import Lexicon
from . import curriculum as C
from .agents.grid import KEY3
from .talk import AI, Mind, config

DAY = 4000                    # шагов в дне
VERSION = 2                   # 2 (шаг 4.36): уровень учебного плана


class Life:
    def __init__(self, base, born=None):
        self.base, self.born = base, born or time.strftime("%Y-%m-%d")
        self.day, self.steps, self.talks = 0, 0, 0
        self.level, self.streak = 1, 0          # учебный план (asi/curriculum.py)
        self.lex, self.memory = Lexicon(), RuleMemory()
        # шаг 6.9: библиотека законов — с прошлых жизней (файл), дальше растёт с каждым днём
        self.laws = LW.LawLibrary.from_json(LW.load().to_json())
        self.journal, self.today = [], None

    def vocab(self, level):
        """Слова учителя на уровне: вещи, с зелёным ключом — и он, с событиями — глаголы."""
        _, _, _, verbs, green = C.spec(level)
        v = W.vocabulary(False, None)
        if green:
            v[KEY3] = TYPE_NAMES[KEY3]
        if verbs:
            v.update(W.EVENTS)
        return v

    # -- сохранение

    def to_json(self):
        return {"version": VERSION, "base": self.base, "born": self.born, "day": self.day,
                "steps": self.steps, "talks": self.talks, "level": self.level,
                "streak": self.streak, "lexicon": self.lex.to_json(),
                "memory": self.memory.to_json(), "laws": self.laws.to_json(),
                "journal": self.journal, "today": self.today}

    @classmethod
    def from_json(cls, d):
        life = cls(d["base"], d["born"])
        life.day, life.steps, life.talks = d["day"], d["steps"], d.get("talks", 0)
        life.level, life.streak = d.get("level", 1), d.get("streak", 0)
        if "streak" not in d:                    # жизнь до учебного плана: счёт из дневника
            for x in reversed(d["journal"]):
                if not x["grasped"]:
                    break
                life.streak += 1
            life.streak = min(life.streak, C.PROMOTE - 1)
        life.lex = Lexicon.from_json(d["lexicon"])
        life.memory = RuleMemory.from_json(d["memory"])
        if "laws" in d:                          # жизнь до шага 6.9 — библиотека из файла
            life.laws = LW.LawLibrary.from_json(d["laws"])
        life.journal, life.today = d["journal"], d["today"]
        return life

    @classmethod
    def load(cls, path, base=None):
        p = Path(path)
        if p.exists() and p.stat().st_size:
            return cls.from_json(json.loads(p.read_text()))
        return cls(base if base is not None else int(time.strftime("%Y%m%d")))

    def save(self, path):
        Path(path).write_text(json.dumps(self.to_json(), ensure_ascii=False) + "\n")

    # -- день

    def _world(self, today):
        """Мир и агент дня — как утром: (env, rule, agent)."""
        if "level" in today:
            env, rule = C.world(today["world"], today["level"])
        else:                                    # день до учебного плана (версия 1)
            env, rule = exam.world(today["world"])
        library = LW.LawLibrary.from_json(today["laws"]) if "laws" in today else None
        agent = CausalAgent(seed=today["world"], memory=RuleMemory.from_json(today["memory"]),
                            library=library, **today["cfg"])
        return env, rule, agent

    def live_day(self, cfg=None, steps=None):
        cfg, steps = cfg or config(), steps or DAY
        self.day += 1
        level = self.level
        today = {"day": self.day, "world": self.base * 1000 + self.day, "steps": steps,
                 "level": level, "memory": self.memory.to_json(), "laws": self.laws.to_json(),
                 "cfg": cfg, "moves": []}
        env, rule, agent = self._world(today)
        before = set(self.lex.known())
        watch, seen = exam.grasp_watch(agent, env, steps)
        stats = Counter()
        W.live_heard(agent, env, steps, self.lex, self.vocab(level),
                     random.Random(today["world"] * 7 + 3), watch, stats, verbs=C.spec(level)[3])
        learned = lessons(agent)
        self.memory.record(learned)
        self.laws.record(LW.found(agent))        # шаг 6.9: понятые законы — в библиотеку
        known = self.lex.known()
        names = [self.lex.name(t) or "вещь без слова" for t in range(len(TYPE_NAMES))]
        tries, right, passes = seen
        got = exam.grasped(seen)
        self._advance(got)
        self.journal.append({
            "day": self.day, "date": time.strftime("%Y-%m-%d"), "world": today["world"],
            "level": level, "next": self.level,
            "rule": C.rule_text(env, rule),
            "belief": agent.pass_[RIDDLE].describe(names) if RIDDLE in agent.pass_ else "не пробовал",
            "grasped": got, "accuracy": round(right / tries, 3) if tries else 0.0,
            "passes": passes, "food": stats["food"], "harm": stats["harm"],
            "words": len(known), "new_words": sorted(set(known) - before)})
        self.steps += steps
        self.today = today
        return self.journal[-1]

    def _advance(self, got):
        """Учебный план: понял PROMOTE дней подряд — мир сложнее; не понял — остаётся."""
        self.streak = self.streak + 1 if got else 0
        if self.streak >= C.PROMOTE and self.level < len(C.LEVELS):
            self.level, self.streak = self.level + 1, 0

    def mind(self):
        """Агент сегодняшнего дня для разговора (день повторяется точно, затем шаги тела
        из прошлых разговоров)."""
        if self.today is None:
            self.live_day()
        env, _, agent = self._world(self.today)
        vocab = self.vocab(self.today.get("level", 1))
        obs = W.live_heard(agent, env, self.today["steps"], Lexicon(), vocab,
                           random.Random(self.today["world"] * 7 + 3))
        m = Mind(self.lex, vocab, env, agent, obs, self.today["world"], self.summary() + " ")
        for a in self.today["moves"]:
            nobs, _, _ = env.step(a)
            m.body.failed(m.obs, a, nobs)
            m.obs = nobs
            m.body.see(nobs)
        return m

    def talk(self, texts):
        """Ответы на сообщения; шаги тела запоминаются в сегодняшнем дне."""
        m = self.mind()
        out = []
        for t in texts:
            if t.strip().lower() in ("/life", "жизнь", "дневник"):
                days = "\n\n".join(self.day_text(d) for d in self.journal[-3:])
                out.append(f"{AI}\n{days}")
            else:
                out.append(m.reply(t)[0])
        self.today["moves"] += m.moves
        self.talks += len(texts)
        return out

    # -- рассказ

    def summary(self):
        got = sum(d["grasped"] for d in self.journal)
        return (f"Мне {self.day} дн. (с {self.born}), прожил {self.steps} шагов в {self.day} "
                f"мирах, понял правило двери в {got} из них; сейчас уровень {self.level} из "
                f"{len(C.LEVELS)}.")

    def _streak_at(self, d):
        """Сколько дней подряд понято на уровне дня d, включая его."""
        n = 0
        for x in reversed(self.journal[:self.journal.index(d) + 1]):
            if x.get("level", 1) != d.get("level", 1) or not x["grasped"]:
                break
            n += 1
        return n

    def day_text(self, d):
        mark = "понял" if d["grasped"] else "не понял"
        lv, nx = d.get("level", 1), d.get("next", d.get("level", 1))
        step = (f" → мир усложняется: {C.describe(nx)}" if nx > lv else
                "" if not d["grasped"] else " (последний уровень плана)" if lv >= len(C.LEVELS)
                else f" (ещё {C.PROMOTE - self._streak_at(d)} дн. до следующего)")
        lines = [f"🌱 День {d['day']}, {C.describe(lv)}{step}",
                 f"правило двери: {d['rule']}",
                 f"{mark} (прогноз {100 * d['accuracy']:.0f}%, прошёл {d['passes']} раз); "
                 f"еды {d['food']}; вред {d['harm']}",
                 f"думаю: {d['belief']}",
                 f"знаю слов: {d['words']}" + (f" (новые: {', '.join(d['new_words'])})" if d["new_words"] else ""),
                 self.summary()]
        last = self.journal[-7:]
        if len(last) > 1:
            lines.append("последние дни: " + " ".join("✓" if x["grasped"] else "✗" for x in last))
        return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("day", "talk", "show"))
    ap.add_argument("text", nargs="*")
    ap.add_argument("--state", default="life.json")
    ap.add_argument("--steps", type=int, help=f"шагов в дне (по умолчанию {DAY})")
    ap.add_argument("--once-a-day", action="store_true", help="не жить второй день за ту же дату")
    a = ap.parse_args()
    life = Life.load(a.state)
    if a.cmd == "day":
        lived = not (a.once_a_day and life.journal and life.journal[-1]["date"] == time.strftime("%Y-%m-%d"))
        out = os.environ.get("GITHUB_OUTPUT")
        if out:
            with open(out, "a") as f:
                f.write(f"lived={int(lived)}\n")
        if not lived:
            print("сегодня день уже прожит")
            return
        d = life.live_day(steps=a.steps)
        text = life.day_text(d)
        print(text)
        out = Path(__file__).resolve().parent.parent / "results"
        out.mkdir(exist_ok=True)
        (out / "life.txt").write_text(text)
        life.save(a.state)
    elif a.cmd == "talk":
        print("\n\n".join(life.talk([" ".join(a.text) or "?"])))
        life.save(a.state)
    else:
        for d in life.journal:
            print(life.day_text(d), end="\n\n")


if __name__ == "__main__":
    sys.exit(main())
