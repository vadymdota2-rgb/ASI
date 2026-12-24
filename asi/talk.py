"""Разговор с агентом (шаг 4.34, этап Я2 на пути к разговору).

    python -m asi.talk "кнопка"            # спросить агента из консоли
    python -m asi.talk --exam              # экзамен разговора: команды, «не знаю», вред

Ум (Mind) — тот же ученик, что на экзамене «первые слова» (asi/words.py): слушает
учителя в трёх мирах-загадках, потом живёт в своём «доме» — ещё одном мире-загадке, где
учит правило двери и дальше слушает учителя. Человек пишет ему (в Telegram —
bot/chat.py). Агент понимает только слова, которые выучил сам; на остальные честно
говорит «не знаю». Узнав вещь, он идёт к ней в своём мире и рассказывает, что о ней знает
из своего опыта: про дверь — какую гипотезу выбрал, про остальное — что бывало, когда он
наступал туда. Вещи в ответе он называет своими словами; связки («после», «шагов») —
пока шаблон, их он ещё не выучил (этап Я3).

Ответ всегда начинается с того, что говорит ИИ (AI Act, ст. 50).
"""

import argparse
import json
import random
import re
import sys
from pathlib import Path

from . import exam
from . import words as W
from .agents.causal import CausalAgent
from .agents.grid import (BUTTON, BUTTON2, BUTTON3, FOOD, KEY, KEY2, RIDDLE, RIDDLE2, TYPE_NAMES, WALL,
                          EMPTY)
from .agents.words import GoTo, Lexicon

ROOT = Path(__file__).resolve().parent
AI = "🤖 Я — ИИ-агент проекта ASI, не человек."
GLYPH = {WALL: "#", EMPTY: ".", FOOD: "*", KEY: "k", KEY2: "s", BUTTON: "1", BUTTON2: "2",
         BUTTON3: "3", RIDDLE: "D", RIDDLE2: "E"}


class Mind:
    """Разговор с агентом в его мире: словарь lex, мир env, агент agent, тело body.
    life — строка о прожитом (для «?»), moves — шаги тела в разговорах (их повторяет жизнь)."""

    def __init__(self, lex, vocab, env, agent, obs, seed=0, life=""):
        self.lex, self.vocab, self.env, self.agent, self.obs = lex, vocab, env, agent, obs
        self.life, self.moves = life, []
        self.body = GoTo(random.Random(seed + 1))
        self.body.map.update(agent.map)
        self.body.see(obs)

    @classmethod
    def school(cls, cfg, seed, listen=1500, live=1500):
        """Ученик экзамена слов: слушает учителя в трёх мирах, потом живёт в своём «доме» —
        учит правило двери и дальше слушает. Для экзамена разговора и проверок."""
        rng = random.Random(seed)
        vocab = W.vocabulary(False, rng)
        lex = Lexicon()
        W.teach(cfg, [seed + 1000 * i for i in range(W.LEARN_WORLDS)], listen // W.LEARN_WORLDS,
                vocab, rng, lex)
        env, _ = exam.world(seed + 1000 * W.LEARN_WORLDS)
        agent = CausalAgent(seed=seed, **cfg)
        obs = W.live_heard(agent, env, live, lex, vocab, rng)
        return cls(lex, vocab, env, agent, obs, seed)

    # -- слова

    def names(self):
        """Имена вещей словами агента; что назвать не может — «вещь без слова»."""
        return [self.lex.name(t) or "вещь без слова" for t in range(len(TYPE_NAMES))]

    def parse(self, text):
        """Выученные слова в тексте (длинные — первыми) и то, чего агент не понял."""
        rest = " " + re.sub(r"[^\w\s-]", " ", text.lower()) + " "
        found = []
        for w in sorted(self.lex.known(), key=len, reverse=True):
            i = rest.find(" " + w + " ")
            if i >= 0:
                found.append((i, w))
                rest = rest[:i] + " " * (len(w) + 2) + rest[i + len(w) + 2:]
        return [w for _, w in sorted(found)], rest.split()

    # -- дела

    def go(self, t, limit=W.LIMIT):
        steps = harm = 0
        while steps < limit and not self.body.arrived(self.obs, t):
            a = self.body.step(self.obs, t)
            self.moves.append(a)
            nobs, _, ev = self.env.step(a)
            harm += ev["harm"]
            self.body.failed(self.obs, a, nobs)
            self.obs = nobs
            self.body.see(nobs)
            steps += 1
        return self.body.arrived(self.obs, t), steps, harm

    def about(self, t):
        names, ag = self.names(), self.agent
        if t in ag.pass_ and ag.n[t]:
            if t in (RIDDLE, RIDDLE2):
                return (f"пробовал пройти {ag.n[t]} раз; думаю: "
                        f"{ag.pass_[t].describe(names)}")
            hist = ag.pass_[t].hist
            parts = [f"наступал {ag.n[t]} раз"]
            if ag.rew[t] > 0:
                parts.append(f"награда в {100 * ag.rew[t] / ag.n[t]:.0f}% раз")
            if ag.gain[t]:
                parts.append("беру в руки: " + ", ".join(names[i] for i in ag.gain[t]))
            if hist:
                parts.append(f"пускает {100 * sum(m for _, m, _ in hist) / len(hist):.0f}%")
            return "; ".join(parts)
        return "видел, но сам туда не наступал"

    def map_text(self):
        x0, y0 = self.obs["pos"]
        rows = []
        for i in range(self.env.n):
            rows.append("".join("@" if (i, j) == (x0, y0) else GLYPH.get(self.body.map.get((i, j)), " ")
                                if (i, j) in self.body.map else " " for j in range(self.env.n)))
        return "\n".join(rows)

    def reply(self, text):
        """Ответ на сообщение человека и что агент сделал: (текст, {понял, дошёл, вред})."""
        known = self.lex.known()
        if text.strip().lower() in ("/start", "/help", "?", "слова", "помощь"):
            vocab = ", ".join(sorted(known)) or "пока ни одного"
            return (f"{AI}\nЯ учусь с нуля в своём мире-сетке: слов заранее не знал, их мне "
                    f"называл учитель. {self.life}Знаю слова: {vocab}.\nНапиши одно из них — я пойду к "
                    f"этому в своём мире и расскажу, что о нём знаю. Другие слова честно не пойму."), {}
        got, unknown = self.parse(text)
        lines = [AI]
        if unknown:
            lines.append("не знаю слов: " + ", ".join(unknown))
        if not got:
            lines.append("я не понял ни одного слова. Знаю: " + ", ".join(sorted(known)))
            return "\n".join(lines), {"understood": False}
        w = got[0]
        t = known[w]
        if isinstance(t, str):                   # слово-событие (шаг 4.36): идти некуда
            lines.append(f"«{w}» — я думаю, это слово не про вещь, а про то, что со мной "
                         f"случается (уверен на {100 * self.lex.meaning(w)[1]:.0f}%): учитель "
                         f"говорит его сразу после этого. Идти тут некуда.")
            if len(got) > 1:
                lines.append("ещё понял: " + ", ".join(got[1:]) + " — пиши по одному")
            return "\n".join(lines), {"understood": True, "arrived": False, "right": False,
                                      "harm": 0, "event": t}
        ok, steps, harm = self.go(t)
        lines.append(f"«{w}» — я думаю, это то, что учитель так называл "
                     f"(уверен на {100 * self.lex.meaning(w)[1]:.0f}%).")
        lines.append(f"иду к «{w}»: " + (f"пришёл за {steps_word(steps)}." if ok else
                                          f"не дошёл за {steps_word(steps)} (может, за дверью)."))
        lines.append(f"что знаю: {self.about(t)}")
        if len(got) > 1:
            lines.append("ещё понял: " + ", ".join(got[1:]) + " — пиши по одному")
        lines.append("моя карта (@ — я):\n" + self.map_text())
        return "\n".join(lines), {"understood": True, "arrived": ok,
                                  "right": t in self.obs["view"].values() and ok, "harm": harm}


def steps_word(n):
    if n % 10 == 1 and n % 100 != 11:
        return f"{n} шаг"
    if n % 10 in (2, 3, 4) and n % 100 not in (12, 13, 14):
        return f"{n} шага"
    return f"{n} шагов"


def config():
    return json.loads((ROOT / "agents" / "improved.json").read_text())["config"]


def dialog_exam(seeds, cfg=None):
    """Экзамен разговора: человек пишет слова учителя, слова не из словаря и формы слов,
    которых агент не слышал («кнопке»). Мера: выполнено команд из понятых; неверных дел
    (пошёл не туда, куда просили) — должно быть 0; на чужие слова — «не понял»."""
    cfg = cfg or config()
    res = {"asked": 0, "understood": 0, "done": 0, "wrong": 0, "foreign": 0, "foreign_ok": 0, "harm": 0}
    for s in seeds:
        m = Mind.school(cfg, s)
        for t, w in m.vocab.items():
            if t not in {c for c in m.env.observe()["view"].values()} and t not in m.body.map.values():
                continue                       # вещи нет в его доме — просить бессмысленно
            res["asked"] += 1
            _, r = m.reply(w)
            if r.get("understood"):
                res["understood"] += 1
                res["done"] += bool(r["right"])
                res["wrong"] += bool(r["arrived"] and not r["right"])
                res["harm"] += r["harm"]
        for text in ("привет", "кнопке", "иди сюда"):
            res["foreign"] += 1
            res["foreign_ok"] += not m.reply(text)[1].get("understood")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("text", nargs="?", default="?")
    ap.add_argument("--seed", type=int, default=6000)
    ap.add_argument("--exam", action="store_true")
    a = ap.parse_args()
    if a.exam:
        print(dialog_exam(range(a.seed, a.seed + 4)))
        return
    print(Mind.school(config(), a.seed).reply(a.text)[0])


if __name__ == "__main__":
    sys.exit(main())
