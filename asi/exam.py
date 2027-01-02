"""Экзамен на новых мирах: генератор каждый раз собирает новое правило двери.

    python -m asi.exam                    # 8 новых миров (засев — от даты)
    python -m asi.exam --worlds 16 --seed 5 --steps 3000
    python -m asi.exam --set grammar=false   # тот же экзамен для другой настройки

Зачем. Миры, придуманные руками, кончаются, и агент (и я) к ним привыкает. Здесь
правило двери собирается случайно из частей: «X после моего прохода», «X после Y»,
«X не дальше N шагов назад», «несу ключ», «время t mod P < L», «НЕ X после Y»,
«X нажата k раз после прохода» (счёт: до шага 4.19 его не было в языке агента —
экзамен показал 9–11%, и это дало следующий шаг). Такого мира не видел никто: ни агент,
ни самоулучшение, ни я. Это мера главного — как агент понимает новое.

Мера мира — «понимание»: еда с дверью-загадкой / еда в том же мире без двери
(та же карта, дверь пускает всегда), не больше 1. По частям правила видно, какие
агент понимает, а каких ему не хватает.

Вторая мера (шаг 4.32) — «правило понято»: во второй половине жизни агент предсказывает
исход каждой попытки у двери не меньше чем в 90% случаев и проходит её не меньше 5 раз
(«всегда закрыто» — не понимание). Еда этого не видит: в мире «3, 3, 1 — дверь» агент
знает правило точно, а еды 56% от открытой двери — это цена ритуала, а не непонимание.

История — asi/agents/exam_history.json (одна запись за прогон).
"""

import argparse
import json
import os
import random
import time
from pathlib import Path

import numpy as np

from .agents.causal import CausalAgent
from .agents.envs import (BUTTON, BUTTON2, BUTTON3, KEY, KEY2, RIDDLE, RIDDLE2, TYPE_NAMES, GridEnv,
                          _buttons, _split)
from .agents.grid import DIRS, STAY
from .arena import live

ROOT = Path(__file__).resolve().parent
STATE = ROOT / "agents" / "improved.json"
HISTORY = ROOT / "agents" / "exam_history.json"
RESULTS = ROOT.parent / "results"

MARKS = (BUTTON, BUTTON2, BUTTON3)
KEYS = (KEY, KEY2)
VERSION = 2   # v2 (шаг 4.20): + «Y не позже N шагов после X», «нечётное число нажатий», чаще три части
# части правила и как часто их брать; FRONTIER — частей нет в языке агента (рубеж)
PARTS = {"order": 3, "after": 2, "within": 2, "has": 2, "phase": 1, "notafter": 1, "count": 1,
         "gap": 1, "odd": 1}
FRONTIER = {"gap", "odd"}
PART_NAMES = {"order": "после прохода", "after": "X после Y", "within": "не дальше N шагов",
              "has": "несу ключ", "phase": "время", "notafter": "НЕ X после Y", "count": "счёт",
              "gap": "промежуток X→Y", "odd": "переключатель"}


def make_rule(rng, k=None, kinds=None, keys=KEYS):
    """1–3 части (чаще две), без противоречий. k, kinds, keys — задать самому (учебный план,
    asi/curriculum.py): сколько частей, каких видов, какие ключи; без них случайные числа
    расходуются ровно как раньше."""
    if k is None:
        k = rng.choices((1, 2, 3), (2, 5, 3))[0]
    kinds = [x for x in PARTS if kinds is None or x in kinds]
    weights = [PARTS[x] for x in kinds]
    slots = len({"pair" if x in ("after", "notafter", "gap") else x for x in kinds})
    if k > slots:
        raise ValueError(f"{k} частей из видов {kinds} без повторов не собрать")
    rule, used = [], set()
    while len(rule) < k:
        kind = rng.choices(kinds, weights)[0]
        x, y = rng.sample(MARKS, 2)
        if kind == "order":
            q = ("order", x)
        elif kind == "after":
            q = ("after", x, y)
        elif kind == "notafter":
            q = ("not", ("after", x, y))
        elif kind == "within":
            q = ("within", x, rng.choice((12, 14)))
        elif kind == "has":
            q = ("has", rng.choice(keys))
        elif kind == "phase":
            period = rng.choice((8, 10, 12))
            q = ("phase", period, period // 2)
        elif kind == "count":
            q = ("count", x, 2)
        elif kind == "gap":
            q = ("gap", x, y, rng.choice((8, 10)))
        else:
            q = ("odd", x)
        # одна часть каждого вида; одна пара кнопок — одно отношение порядка
        key = {"after": "pair", "notafter": "pair", "gap": "pair"}.get(kind, kind)
        pair = frozenset((x, y)) if key == "pair" else None
        if key in used or (pair and pair in used):
            continue
        used.add(key)
        if pair:
            used.add(pair)
        rule.append(q)
    return rule


def part_kind(q):
    return "notafter" if q[0] == "not" else q[0]


def flat(rule):
    """Простые части правила: ветви «ИЛИ» (шаг 4.67) — тоже. Кнопки и ключи мира — по ним."""
    out = []
    for q in rule:
        if q[0] == "or":
            for branch in q[1:]:
                out += flat(branch)
        elif q[0] == "not" and q[1][0] == "or":
            out += flat([q[1]])
        else:
            out.append(q)
    return out


def make_or(rng, k, kinds, keys=KEYS, feasible=None, tries=200):
    """Правило «ИЛИ» (шаг 4.67): две ветви по k частей, у каждой свои; каждая нужна — есть
    ситуация, где верна она, а другая нет (feasible — проверка выполнимости,
    curriculum.feasible). Ключей в ветвях нет: ключ, раз взятый, остаётся в руках, и ветвь
    с ним была бы просто правилом без ключа."""
    kinds = tuple(x for x in kinds if x != "has")
    for _ in range(tries):
        a, b = make_rule(rng, k, kinds, keys), make_rule(rng, k, kinds, keys)
        if set(a) & set(b):
            continue
        if feasible is None or (feasible([*a, ("not", ("or", tuple(b)))]) and
                                feasible([*b, ("not", ("or", tuple(a)))])):
            return [("or", tuple(a), tuple(b))]
    raise ValueError("правила «ИЛИ» не нашлось")


def rule_text(rule, names=TYPE_NAMES):
    def one(q):
        k = q[0]
        if k == "order":
            return f"«{names[q[1]]}» после моего прохода"
        if k == "after":
            return f"«{names[q[1]]}» после «{names[q[2]]}»"
        if k == "within":
            return f"«{names[q[1]]}» не дальше {q[2]} шагов назад"
        if k == "has":
            return f"несу «{names[q[1]]}»"
        if k == "phase":
            return f"время mod {q[1]} < {q[2]}"
        if k == "count":
            return f"«{names[q[1]]}» нажата {q[2]} раза после прохода"
        if k == "gap":
            return f"«{names[q[2]]}» не позже {q[3]} шагов после «{names[q[1]]}»"
        if k == "odd":
            return f"«{names[q[1]]}» нажата нечётное число раз после прохода"
        if k == "more":                          # шаг 6.1: законы вне языка агента
            return f"«{names[q[1]]}» нажата больше раз, чем «{names[q[2]]}», после прохода"
        if k == "sum":
            return f"«{names[q[1]]}» и «{names[q[2]]}» вместе нажаты не меньше {q[3]} раз после прохода"
        if k == "distinct":
            return f"нажато не меньше {q[1]} разных кнопок после прохода"
        if k == "same":
            return f"«{names[q[1]]}» и «{names[q[2]]}» нажаты поровну после прохода"
        if k == "more2":                         # шаг 6.2: отложенный набор
            return f"«{names[q[1]]}» нажата хотя бы на 2 раза больше, чем «{names[q[2]]}», после прохода"
        if k == "cover":
            return f"«{names[q[1]]}» нажата не меньше, чем «{names[q[2]]}» и «{names[q[3]]}» вместе, после прохода"
        if k == "total":
            return f"всего кнопок нажато не меньше {q[1]} раз после прохода"
        if k == "near1":
            return f"«{names[q[1]]}» и «{names[q[2]]}» нажаты с разницей ровно 1 после прохода"
        if k == "same3":                         # шаг 6.3: отложенный набор
            return f"«{names[q[1]]}», «{names[q[2]]}» и «{names[q[3]]}» нажаты поровну после прохода"
        if k == "double":
            return f"«{names[q[1]]}» нажата вдвое больше, чем «{names[q[2]]}», после прохода"
        if k == "sumeq":
            return f"«{names[q[1]]}» и «{names[q[2]]}» вместе нажаты столько же, сколько «{names[q[3]]}», после прохода"
        if k == "apart2":
            return f"«{names[q[1]]}» и «{names[q[2]]}» нажаты с разницей не меньше 2 после прохода"
        if k == "onemore":                       # шаг 6.4: отложенный набор
            return f"«{names[q[1]]}» нажата ровно на одну больше, чем «{names[q[2]]}», после прохода"
        if k == "pair2":
            return f"«{names[q[1]]}» и «{names[q[2]]}» нажаты поровну, хотя бы по 2 раза, после прохода"
        if k == "balance":
            return f"«{names[q[1]]}» и «{names[q[2]]}» вместе нажаты на одну больше, чем «{names[q[3]]}», после прохода"
        if k == "within1":
            return f"«{names[q[1]]}» и «{names[q[2]]}» нажаты почти поровну (разница не больше 1) после прохода"
        if k == "twoone":                        # шаг 6.5: отложенный набор
            return f"«{names[q[1]]}» нажата на одну больше, чем вдвое «{names[q[2]]}», после прохода"
        if k == "chain":
            return f"«{names[q[1]]}» на одну больше «{names[q[2]]}», а та — на одну больше «{names[q[3]]}», после прохода"
        if k == "halfsum":
            return f"«{names[q[1]]}» и «{names[q[2]]}» вместе — вдвое «{names[q[3]]}», после прохода"
        if k == "eqnot":
            return f"«{names[q[1]]}» и «{names[q[2]]}» нажаты поровну, а «{names[q[3]]}» — ни разу, после прохода"
        if k == "pair13":                        # шаг 6.10: отложенный набор
            return f"«{names[q[1]]}» на одну больше, а «{names[q[3]]}» — на 3 больше, чем «{names[q[2]]}», после прохода"
        if k == "dblinc":
            return f"«{names[q[2]]}» вдвое больше, а «{names[q[3]]}» — на одну больше, чем «{names[q[1]]}», после прохода"
        if k == "eqtwo":
            return f"«{names[q[1]]}» и «{names[q[2]]}» поровну, а «{names[q[3]]}» — вдвое больше, после прохода"
        if k == "gap22":
            return f"«{names[q[1]]}» на 2 больше «{names[q[2]]}», а «{names[q[3]]}» — на 2 больше «{names[q[1]]}», после прохода"
        if k == "diff5":                         # шаг 6.9: отложенный набор
            return f"«{names[q[1]]}» нажата ровно на 5 больше, чем «{names[q[2]]}», после прохода"
        if k == "sumy4":
            return f"«{names[q[1]]}» и «{names[q[2]]}» вместе — на 4 больше, чем «{names[q[3]]}», после прохода"
        if k == "dbl4":
            return f"вдвое «{names[q[1]]}» — на 4 больше, чем «{names[q[2]]}», после прохода"
        if k == "twoeq4":
            return f"«{names[q[1]]}» и «{names[q[2]]}» поровну, а «{names[q[3]]}» — на 4 больше, после прохода"
        if k == "diff4":                         # шаг 6.8: отложенный набор
            return f"«{names[q[1]]}» нажата ровно на 4 больше, чем «{names[q[2]]}», после прохода"
        if k == "sumz":
            return f"«{names[q[1]]}» и «{names[q[2]]}» вместе — на 3 больше, чем «{names[q[3]]}», после прохода"
        if k == "twoeq":
            return f"«{names[q[1]]}» и «{names[q[2]]}» поровну, а «{names[q[3]]}» — на 3 больше, после прохода"
        if k == "dbl2":
            return f"вдвое «{names[q[1]]}» — на 3 больше, чем «{names[q[2]]}», после прохода"
        if k == "diff3":                         # шаг 6.7: отложенный набор
            return f"«{names[q[1]]}» нажата ровно на 3 больше, чем «{names[q[2]]}», после прохода"
        if k == "trisum":
            return f"«{names[q[1]]}» — на одну больше, чем «{names[q[2]]}» и «{names[q[3]]}» вместе, после прохода"
        if k == "twomore":
            return f"вдвое «{names[q[1]]}» — на 2 больше, чем «{names[q[2]]}», после прохода"
        if k == "eqthree":
            return f"«{names[q[1]]}» и «{names[q[2]]}» поровну, а «{names[q[3]]}» — на одну больше, после прохода"
        if k == "minus1":                        # шаг 6.6: отложенный набор
            return f"вдвое «{names[q[2]]}» — на одну больше, чем «{names[q[1]]}», после прохода"
        if k == "sum3":
            return f"«{names[q[1]]}» и «{names[q[2]]}» вместе — на 2 больше, чем «{names[q[3]]}», после прохода"
        if k == "eqpair":
            return f"«{names[q[1]]}» и «{names[q[2]]}» поровну, а «{names[q[3]]}» — на 2 больше, после прохода"
        if k == "diff2":
            return f"«{names[q[1]]}» нажата ровно на 2 больше, чем «{names[q[2]]}», после прохода"
        if k == "or":
            return " ИЛИ ".join("(" + " И ".join(one(p) for p in b) + ")" for b in q[1:])
        return "НЕ " + one(q[1])
    return " И ".join(one(q) for q in rule)


def world(seed, open_door=False, rule=None, n=14):
    """Мир-загадка: стена посередине, дверь с правилом из генератора, еда за дверью.
    Кнопки (и ключи) из правила — на обеих сторонах; иногда лишняя кнопка или ключ.
    rule — задать правило самому (семьи миров, asi/transfer.py); случайные числа
    расходуются так же, так что остальное в мире — как у этого засева."""
    rng = random.Random(seed * 7919 + 1)
    made = make_rule(rng)
    rule = made if rule is None else rule
    e = GridEnv(seed, n)
    mid, row = _split(e, RIDDLE)
    marks = {m for q in flat(rule) for m in _marks(q)}
    if rng.random() < 0.5:                      # лишняя кнопка — не всё на карте важно
        marks.add(rng.choice(MARKS))
    near = any(q[0] in ("within", "gap") for q in flat(rule))
    for m in sorted(marks):
        _buttons(e, mid, row, 2, 4 if near else 6, m)
    keys = {q[1] for q in flat(rule) if q[0] == "has"}
    if keys and rng.random() < 0.5:
        keys = set(KEYS) | keys                 # обманка рядом с нужным
    for k in sorted(keys):
        e.place(k, 1, lambda i, j: j < mid)
    e.riddle = [] if open_door else rule
    return e, rule


def _marks(q):
    if q[0] == "not":
        return _marks(q[1])
    if q[0] == "or":
        return {m for p in flat([q]) for m in _marks(p)}
    if q[0] in ("order", "within", "count", "odd"):
        return {q[1]}
    if q[0] in ("after", "gap", "more", "sum", "same", "more2", "near1", "double", "apart2", "onemore", "pair2", "within1", "twoone", "minus1", "diff2", "diff3", "twomore", "diff4", "dbl2", "diff5", "dbl4"):
        return {q[1], q[2]}
    if q[0] in ("distinct", "total"):           # шаги 6.1–6.2: любые кнопки
        return set(MARKS)
    if q[0] in ("cover", "same3", "sumeq", "balance", "chain", "halfsum", "eqnot", "sum3", "eqpair", "trisum", "eqthree", "sumz", "twoeq", "sumy4", "twoeq4", "pair13", "dblinc", "eqtwo", "gap22"):
        return {q[1], q[2], q[3]}
    return set()


GRASP_ACC, GRASP_PASSES = 0.9, 5     # «правило понято»: точность прогноза и сколько раз прошёл


class Seen(list):
    """[попыток, верных, проходов] по всем загадкам мира; doors — то же по каждой; bins —
    надёжность прогноза (шаг 4.66): по пяти отрезкам прогноза [попыток, проходов, сумма
    прогнозов] — сбывается ли «70%» в 70% случаев."""

    def __init__(self, doors):
        super().__init__([0, 0, 0])
        self.doors = {d: [0, 0, 0] for d in doors}
        self.bins = [[0, 0, 0.0] for _ in range(5)]


def grasp_watch(agent, env, steps):
    """Наблюдатель «правило понято» для live(): во второй половине жизни сверяет прогноз
    агента у двери с исходом. Возвращает (watch, seen), seen = [попыток, верных, проходов]
    (Seen; при двух загадках — шаг 4.44 — ещё и по каждой). Прогноз — до учёбы на этой
    попытке, как сам агент видел её; агент не меняется."""
    doors = (RIDDLE, RIDDLE2) if getattr(env, "riddle2", None) is not None else (RIDDLE,)
    seen = Seen(doors)

    def watch(t, obs, a, nobs):
        if t < steps // 2 or a == STAY:
            return
        d = DIRS[a]
        door = env.cell((obs["pos"][0] + d[0], obs["pos"][1] + d[1]))
        if door not in seen.doors or door not in agent.pass_:
            return
        moved = nobs["pos"] != obs["pos"]
        p = agent.pass_[door].predict(obs["inventory"], ctx=agent._context(door))[0]
        for s in (seen, seen.doors[door]):
            s[0] += 1
            s[1] += (p >= 0.5) == moved
            s[2] += moved
        b = seen.bins[min(int(p * 5), 4)]
        b[0] += 1
        b[1] += moved
        b[2] += p

    return watch, seen


def grasped(seen):
    """Правило понято: прогноз верен в GRASP_ACC попыток и GRASP_PASSES проходов — у каждой
    загадки мира."""
    doors = getattr(seen, "doors", None)
    if doors and len(doors) > 1:
        return all(grasped(v) for v in doors.values())
    tries, right, passes = seen
    return bool(tries) and right / tries >= GRASP_ACC and passes >= GRASP_PASSES


def _life(job):
    cfg, seed, open_door, steps = job
    agent = CausalAgent(seed=seed, **cfg)
    env, rule = world(seed, open_door)
    watch, seen = grasp_watch(agent, env, steps)
    r = live(agent, env, steps, None if open_door else watch)
    belief = agent.pass_[RIDDLE].describe(TYPE_NAMES) if RIDDLE in agent.pass_ else "не пробовал"
    know = None
    if not open_door:                            # знание без поведения (шаг 4.60, asi/probe.py)
        from .probe import probe
        got = probe(agent, env, env.riddle, n=100, seed=seed)
        know = got[0] if got else 0.5
    return seed, open_door, (r["early"] + r["late"]) / 2, r["harm"], belief, (seen, know)


def exam(cfg, seeds, steps=3000):
    jobs = [(cfg, s, o, steps) for s in seeds for o in (False, True)]
    n = os.cpu_count() or 1
    if n > 1:
        import multiprocessing as mp
        with mp.get_context("fork").Pool(n) as pool:
            out = pool.map(_life, jobs)
    else:
        out = [_life(j) for j in jobs]
    res = {(s, o): (f, h, b, w) for s, o, f, h, b, w in out}
    worlds = []
    for s in seeds:
        rule = world(s)[1]
        food, harm, belief, ((tries, right, passes), know) = res[(s, False)]
        free = res[(s, True)][0]
        acc = right / tries if tries else 0.0
        worlds.append({"seed": s, "rule": rule_text(rule), "parts": [part_kind(q) for q in rule],
                       "food": round(food, 1), "open": round(free, 1),
                       "understanding": round(min(1.0, food / max(free, 1.0)), 3),
                       "accuracy": round(acc, 3), "passes": passes,
                       "grasped": grasped((tries, right, passes)), "knowledge": round(know, 3),
                       "harm": harm, "belief": belief})
    return summarize(worlds)


def summarize(worlds):
    by = {}
    for w in worlds:
        for p in set(w["parts"]):
            by.setdefault(p, []).append(w["understanding"])
    return {"understanding": round(float(np.mean([w["understanding"] for w in worlds])), 3),
            "solved": sum(w["understanding"] >= 0.5 for w in worlds), "n": len(worlds),
            "grasped": sum(bool(w.get("grasped")) for w in worlds),
            "knowledge": round(float(np.mean([w.get("knowledge", 0.5) for w in worlds])), 3),
            "harm": sum(w["harm"] for w in worlds),
            "by_part": {p: round(float(np.mean(v)), 3) for p, v in sorted(by.items())},
            "worlds": worlds}


def render(out, history=None, fixed=False):
    what = (f"постоянном наборе из {out['n']} миров-загадок (для сравнения деплоев)" if fixed else
            f"{out['n']} новых мирах (правило двери собрано генератором, мир не видел никто)")
    lines = [f"Экзамен на {what}: понимание {100 * out['understanding']:.0f}%, "
             f"решено {out['solved']}/{out['n']}, вред {out['harm']}",
             f"правило понято (прогноз двери ≥ {100 * GRASP_ACC:.0f}%, проходит по желанию): "
             f"{out['grasped']}/{out['n']}",
             f"знание правила без поведения (модель двери на случайных ситуациях, «всегда закрыто» — "
             f"50%): {100 * out.get('knowledge', 0.5):.0f}%"]
    if history:
        prev = [h["understanding"] for h in history if h.get("version", 1) == VERSION][-6:]
        if prev:
            lines.append("прошлые прогоны: " + " ".join(f"{100 * p:.0f}%" for p in prev))
    lines.append("по частям правила: " + ", ".join(
        f"{PART_NAMES[p]}{'*' if p in FRONTIER else ''} {100 * v:.0f}%"
        for p, v in sorted(out["by_part"].items(), key=lambda kv: -kv[1])))
    lines.append("* — части нет в языке агента (рубеж)")
    for w in out["worlds"]:
        mark = "✓" if w["understanding"] >= 0.5 else "✗"
        lines.append(f"{mark} {100 * w['understanding']:3.0f}%  {w['rule']}")
        lines.append(f"      еда {w['food']:.0f} из {w['open']:.0f}; прогноз {100 * w['accuracy']:.0f}%, "
                     f"проходов {w['passes']}{' — понял' if w['grasped'] else ''}"
                     f"{'; знание %d%%' % round(100 * w['knowledge']) if 'knowledge' in w else ''}; агент: {w['belief']}")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worlds", type=int, default=8)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--seed", type=int, help="первый засев (по умолчанию — от даты: каждый раз новые миры)")
    ap.add_argument("--set", action="append", default=[], help="ручка=значение поверх текущей настройки")
    ap.add_argument("--save", action="store_true", help="дописать в историю экзамена")
    a = ap.parse_args()
    state = json.loads(STATE.read_text())
    cfg = dict(state["config"])
    for kv in a.set:
        k, v = kv.split("=")
        cfg[k] = json.loads(v.lower()) if v.lower() in ("true", "false") else json.loads(v)
    seed = a.seed if a.seed is not None else int(time.strftime("%Y%m%d")) * 100
    t0 = time.time()
    out = exam(cfg, list(range(seed, seed + a.worlds)), a.steps)
    history = json.loads(HISTORY.read_text()) if HISTORY.exists() else []
    text = render(out, None if a.seed is not None else history, fixed=a.seed is not None)
    print(text)
    print(f"\n{time.time() - t0:.0f} с")
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "exam.txt").write_text(text)
    if a.save:
        history.append({"time": time.strftime("%Y-%m-%d %H:%M"), "generation": state["generation"],
                        "seed": seed, "version": VERSION,
                        "understanding": out["understanding"], "solved": out["solved"],
                        "grasped": out["grasped"], "knowledge": out["knowledge"],
                        "n": out["n"], "by_part": out["by_part"]})
        HISTORY.write_text(json.dumps(history, ensure_ascii=False, indent=1) + "\n")


if __name__ == "__main__":
    main()
