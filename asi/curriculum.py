"""Мир растёт вместе с агентом: открытый учебный план (шаг 4.36).

    python -m asi.curriculum                       # 4 жизни по 26 дней, засев от даты
    python -m asi.curriculum --lives 4 --days 26 --seed 7000

Непрерывная жизнь (asi/life.py) в мирах одной сложности — повторение: к третьему дню агент
знает все слова, а каждое правило понимает за день. Здесь мир дня зависит от уровня:
понял правило PROMOTE дней подряд — уровень выше: правило длиннее, новые виды частей,
новые вещи (зелёный ключ) и слова-события («поел», «нажал»), карта больше. Не понял —
остаётся. Последний уровень — все семь видов частей сразу на карте 26×26: предел
генератора; дальше расти миру можно только новыми видами законов (следующие шаги).

Мера (каждый деплой): до какого уровня дошли жизни за --days дней и сколько дней ушло на
каждый. Растёт — агент учится быстрее или понимает сложнее; встал — виден рубеж.
"""

import argparse
import itertools
import os
import random
import time
from collections import Counter
from pathlib import Path

from . import exam
from .agents.grid import KEY, KEY2, KEY3, RIDDLE, GridEnv

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT.parent / "results"
PROMOTE = 2                   # дней подряд «понял», чтобы перейти на уровень выше

BASE = ("order", "after", "has")
ALL = ("order", "after", "has", "within", "phase", "count", "notafter")
FRONT = ALL + ("gap", "odd")
# (частей, виды частей, размер карты, слова-события, зелёный ключ)
LEVELS = [
    (1, BASE, 14, False, False),
    (1, ALL, 14, False, False),
    (2, BASE, 14, False, False),
    (2, ALL, 14, True, False),
    (3, ALL, 14, True, False),
    (3, FRONT, 14, True, True),
    (3, FRONT, 18, True, True),
    (4, ALL, 18, True, True),
    (4, FRONT, 22, True, True),
    (5, FRONT, 22, True, True),
    (5, FRONT, 26, True, True),
    (6, FRONT, 26, True, True),
    (7, FRONT, 26, True, True),     # все виды частей сразу — предел генератора
]


def spec(level):
    """Уровень (с 1) -> описание; выше последнего — последний."""
    return LEVELS[min(level, len(LEVELS)) - 1]


def describe(level):
    k, kinds, n, verbs, green = spec(level)
    parts = f"{k} часть" if k == 1 else f"{k} части" if k < 5 else f"{k} частей"
    extra = [x for x, on in (("рубеж: промежуток и переключатель", "gap" in kinds),
                             ("слова-события", verbs), ("зелёный ключ", green)) if on]
    return f"уровень {level}: {parts}, карта {n}×{n}" + (", " + ", ".join(extra) if extra else "")


class _Door:
    """Дверь-загадка без мира: те же части правила (GridEnv._holds) на выдуманной истории."""
    _holds = GridEnv._holds

    def __init__(self, t, last, presses, inv):
        self.t, self.last_type, self.presses, self.inv = t, last, presses, inv


def feasible(rule, travel=5, tries=5):
    """Можно ли вообще пройти: есть ли последовательность нажатий (до tries, по travel шагов
    между ними) и момент прохода (ожидание до 12 шагов), при которых правило верно. Ключ
    всегда можно взять — он на стороне агента. Длинные правила иначе бывали бы
    противоречивыми, и «агент встал» значило бы «мир нечестный»."""
    inv = {q[1] for q in rule if q[0] == "has"}
    for n in range(tries + 1):
        for seq in itertools.product(exam.MARKS, repeat=n):
            last, presses = {RIDDLE: 0}, Counter()
            for i, m in enumerate(seq):
                last[m] = travel * (i + 1)
                presses[m] += 1
            for wait in range(13):
                d = _Door(travel * (n + 1) + wait, last, presses, inv)
                if all(d._holds(q) for q in rule):
                    return True
    return False


def world(seed, level):
    """Мир дня на уровне: (env, rule). Правило — из своего засева (непроходимые
    пропускаются), мир — exam.world."""
    k, kinds, n, _, green = spec(level)
    rng = random.Random(seed * 104729 + 7)
    for _ in range(1000):
        rule = exam.make_rule(rng, k, kinds, (KEY, KEY2, KEY3) if green else (KEY, KEY2))
        if feasible(rule):
            break
    else:
        raise ValueError(f"уровень {level}: проходимого правила не нашлось")
    env, rule = exam.world(seed, rule=rule, n=n)
    if green and not any(KEY3 in row for row in env.grid):
        env.place(KEY3, 1, lambda i, j, mid=env.n // 2: j < mid)   # новая вещь — новое слово
    return env, rule


def _life(job):
    from .life import Life
    cfg, seed, days = job
    life = Life(seed)
    for _ in range(days):
        life.live_day(cfg)
    return seed, life.journal, life.lex.known()


def run(cfg, seeds, days):
    jobs = [(cfg, s, days) for s in seeds]
    n = os.cpu_count() or 1
    if n > 1:
        import multiprocessing as mp
        with mp.get_context("fork").Pool(min(n, len(jobs))) as pool:
            out = pool.map(_life, jobs)
    else:
        out = [_life(j) for j in jobs]
    return [{"seed": s, "levels": [d["level"] for d in j], "grasped": [d["grasped"] for d in j],
             "harm": sum(d["harm"] for d in j), "words": len(w), "known": sorted(w)}
            for s, j, w in out]


def reached(levels, grasped):
    """Высший уровень, на котором жизнь хоть раз поняла правило."""
    return max((lv for lv, g in zip(levels, grasped) if g), default=0)


def render(out, days):
    best = [reached(o["levels"], o["grasped"]) for o in out]
    lines = [f"Учебный план: {len(out)} жизней по {days} дней. Пройден уровень: "
             + ", ".join(str(b) for b in best) + f" (в среднем {sum(best) / len(best):.1f} из {len(LEVELS)}); "
             f"вред {sum(o['harm'] for o in out)}"]
    for o in out:
        path = " ".join(f"{lv}{'✓' if g else '✗'}" for lv, g in zip(o["levels"], o["grasped"]))
        lines.append(f"  жизнь {o['seed']}: {path}; слов {o['words']}")
    top = max(best)
    lines.append(f"дальше за {days} дней не дошли: {describe(top + 1)}" if top < len(LEVELS)
                 else "пройден весь план — миру нужны новые виды законов")
    return "\n".join(lines)


def main():
    import json
    ap = argparse.ArgumentParser()
    ap.add_argument("--lives", type=int, default=4)
    ap.add_argument("--days", type=int, default=26)   # 13 уровней × 2 дня — весь план
    ap.add_argument("--seed", type=int, help="первая жизнь (по умолчанию — от даты)")
    a = ap.parse_args()
    cfg = json.loads((ROOT / "agents" / "improved.json").read_text())["config"]
    seed = a.seed if a.seed is not None else int(time.strftime("%Y%m%d")) % 100000 * 10
    t0 = time.time()
    out = run(cfg, list(range(seed, seed + a.lives)), a.days)
    text = render(out, a.days)
    print(text)
    print(f"\n{time.time() - t0:.0f} с")
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "curriculum.txt").write_text(text)


if __name__ == "__main__":
    main()
