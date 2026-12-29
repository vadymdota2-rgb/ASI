"""Мир растёт вместе с агентом: открытый учебный план (шаг 4.36).

    python -m asi.curriculum                       # 4 жизни по 32 дня, засев от даты
    python -m asi.curriculum --lives 4 --days 32 --seed 7000

Непрерывная жизнь (asi/life.py) в мирах одной сложности — повторение: к третьему дню агент
знает все слова, а каждое правило понимает за день. Здесь мир дня зависит от уровня:
понял правило PROMOTE дней подряд — уровень выше: правило длиннее, новые виды частей,
новые вещи (зелёный ключ) и слова-события («поел», «нажал»), карта больше. Не понял —
остаётся. Уровень 13 — все семь видов частей сразу на карте 26×26: предел генератора
правил. Дальше (шаг 4.44) мир растёт новыми видами законов: две загадки подряд (у второй —
свои кнопки за первой: составная цель) и правило, которое меняется посреди дня (мир не
стоит на месте: старое знание надо заметить и заменить). Уровень 17 (шаг 4.67) — правило
«ИЛИ»: два пути по две части, общего у них нет, каждый нужен.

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
from .agents.grid import EMPTY, FOOD, KEY, KEY2, KEY3, RIDDLE, RIDDLE2, WALL, GridEnv

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT.parent / "results"
PROMOTE = 2                   # дней подряд «понял», чтобы перейти на уровень выше

BASE = ("order", "after", "has")
ALL = ("order", "after", "has", "within", "phase", "count", "notafter")
FRONT = ALL + ("gap", "odd")
# (частей, виды частей, размер карты, слова-события, зелёный ключ[, загадок подряд, смена правила])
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
    # шаг 4.44: новые виды законов — составная цель и мир, который меняется
    (3, FRONT, 26, True, True, 2, False),   # дверь за дверью: у второй — свои кнопки за первой
    (4, FRONT, 26, True, True, 2, False),
    (5, FRONT, 26, True, True, 1, True),    # правило меняется посреди дня (CHANGE_AT)
    # шаг 4.67: правило «ИЛИ» — два разных пути (по 2 части у каждого), общего у них нет
    (2, ALL, 26, True, True, 1, False, True),
]
CHANGE_AT = 1500              # на каком шаге дня меняется правило (уровни со сменой)


def spec(level):
    """Уровень (с 1) -> (частей, виды, карта, слова-события, зелёный ключ); выше
    последнего — последний."""
    return LEVELS[min(level, len(LEVELS)) - 1][:5]


def extra(level):
    """Уровень -> (загадок подряд, меняется ли правило посреди дня)."""
    row = LEVELS[min(level, len(LEVELS)) - 1]
    return (row[5], row[6]) if len(row) > 5 else (1, False)


def disjunctive(level):
    """Правило уровня — «ИЛИ» двух путей (шаг 4.67): тогда частей в spec — у каждого пути."""
    row = LEVELS[min(level, len(LEVELS)) - 1]
    return len(row) > 7 and row[7]


def describe(level):
    k, kinds, n, verbs, green = spec(level)
    parts = f"{k} часть" if k == 1 else f"{k} части" if k < 5 else f"{k} частей"
    if disjunctive(level):
        parts = f"два пути «ИЛИ» по {parts}"
    doors, change = extra(level)
    more = [x for x, on in (("рубеж: промежуток и переключатель", "gap" in kinds),
                            ("слова-события", verbs), ("зелёный ключ", green),
                            ("две загадки подряд", doors > 1),
                            (f"правило меняется на шаге {CHANGE_AT}", change)) if on]
    return f"уровень {level}: {parts}, карта {n}×{n}" + (", " + ", ".join(more) if more else "")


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
    inv = {q[1] for q in exam.flat(rule) if q[0] == "has"}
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
    doors, change = extra(level)
    rng = random.Random(seed * 104729 + 7)
    keys = (KEY, KEY2, KEY3) if green else (KEY, KEY2)

    def make(other=None):
        for _ in range(1000):
            rule = exam.make_or(rng, k, kinds, keys, feasible) if disjunctive(level) else \
                exam.make_rule(rng, k, kinds, keys)
            if feasible(rule) and rule != other:
                return rule
        raise ValueError(f"уровень {level}: проходимого правила не нашлось")
    rule = make()
    env, rule = exam.world(seed, rule=rule, n=n)
    if green and not any(KEY3 in row for row in env.grid):
        env.place(KEY3, 1, lambda i, j, mid=env.n // 2: j < mid)   # новая вещь — новое слово
    if doors > 1:
        second_door(env, make(), rng)
    if change:                                   # другое правило той же сложности
        env.change_at, env.next_rule = CHANGE_AT, make(rule)
        _supply(env, env.next_rule, RIDDLE)      # его кнопки и ключи — тоже на карте
    return env, rule


def rule_text(env, rule):
    """Закон мира дня словами: правило первой загадки, второй и смена (шаг 4.44)."""
    out = exam.rule_text(rule)
    if env.riddle2 is not None:
        out += "; за ней вторая загадка: " + exam.rule_text(env.riddle2)
    if env.change_at is not None:
        out += f"; с шага {env.change_at}: " + exam.rule_text(env.next_rule)
    return out


def second_door(env, rule2, rng):
    """Дверь за дверью (шаг 4.44): за первой загадкой — вторая стена с «второй загадкой»
    (своё правило, свои кнопки по обе её стороны), еда — за второй. Еда растёт то в первой
    зоне, то в последней — там, где агента нет: жить — значит ходить через обе двери."""
    mid = env.n // 2
    m2 = mid + (env.n - mid) // 2
    for i in range(1, env.n - 1):
        env.grid[i][m2] = WALL
    row = rng.randrange(3, env.n - 3)
    env.grid[row][m2] = RIDDLE2
    env.riddle2 = rule2
    zone = lambda j: 0 if j < mid else 1 if j < m2 else 2     # noqa: E731
    for i in range(env.n):                       # еда — только в последней зоне
        for j in range(env.n):
            if env.grid[i][j] == FOOD:
                env.grid[i][j] = EMPTY
    env.place(FOOD, 4, lambda i, j: zone(j) == 2)
    env.food_zone = lambda i, j: zone(j) != 1 and j not in (mid, m2) and zone(j) != zone(env.pos[1])
    _supply(env, env.riddle, RIDDLE)             # стена могла лечь на кнопку первой загадки
    _supply(env, rule2, RIDDLE2)


def _supply(env, rule, door):
    """Кнопки правила rule двери door — по обе её стороны (каждая сторона — что достижимо от
    соседней с дверью клетки, не проходя дверей), ключи — у агента: иначе с одной стороны
    правило невыполнимо, и агент, оказавшийся там, заперт (а feasible считает кнопки
    с обеих сторон). Правило с частями во времени («не дальше N шагов назад», «не позже
    N шагов после») с этой стороны может быть невыполнимо и при кнопках в зоне: кнопка
    того же типа могла уже стоять там (её поставила другая дверь), но далеко, — тогда
    (_doable) ещё по одной у двери (шаг 4.51: без этого в 6 из 40 миров уровня 15 вторая
    дверь со стороны подхода была непроходима)."""
    row, col = next((i, j) for i, r in enumerate(env.grid) for j, c in enumerate(r) if c == door)
    hi = 4 if any(q[0] in ("within", "gap") for q in exam.flat(rule)) else 6
    for side in (-1, 1):
        start = (row, col + side)
        region = _region(env, start)             # порядок клеток — как всегда: от него выбор места
        steps = _steps(env, start)

        def put(m):
            free = [(i, j) for i, j in region if env.grid[i][j] == EMPTY and (i, j) != env.pos]
            dist = lambda c: abs(c[0] - row) + abs(c[1] - col)    # noqa: E731
            ok = [c for c in free if 2 <= dist(c) <= hi] or sorted(free, key=dist)[:1]
            i, j = env.rng.choice(ok)
            env.grid[i][j] = m

        for m in sorted({m for q in rule for m in exam._marks(q)}):
            if not any(env.grid[i][j] == m for i, j in region):
                put(m)
        if hi == 4 and not _doable(env, rule, door, start, steps):
            for m in sorted({m for q in rule for m in exam._marks(q)}):   # части во времени:
                if not any(env.grid[i][j] == m and steps[(i, j)] <= hi + 1 for i, j in region):
                    put(m)                       # кнопки — у двери
    for k in sorted({q[1] for q in exam.flat(rule) if q[0] == "has"}):
        if not any(k in r for r in env.grid) and k not in env.inv:
            env.place(k, 1, lambda i, j, mid=env.n // 2: 0 < j < mid)


def _doable(env, rule, door, start, steps, presses=4, wait=12):
    """Выполнимо ли правило двери с этой стороны по настоящей карте: агент у двери (start),
    обходит до presses кнопок (по кратчайшим путям между их клетками), возвращается и
    толкает дверь, подождав до wait шагов (фаза). Ключи — в руках (их всегда можно взять);
    дверь — будто только что пройдена (отсчёт «после моего прохода» и счёта нажатий; части
    правила — как у первой загадки, _Door)."""
    marks = sorted({m for q in rule for m in exam._marks(q)})
    cells = [c for c in steps if env.grid[c[0]][c[1]] in marks]
    if not cells:
        return False
    far = {c: _steps(env, c) for c in cells}
    inv = {q[1] for q in exam.flat(rule) if q[0] == "has"}

    def ok(seq):
        last, counts, t, at = {RIDDLE: 0}, Counter(), 0, None
        for c in seq:
            t += 2 if c == at else (far[at][c] if at else steps[c])   # та же снова: сойти и назад
            m = env.grid[c[0]][c[1]]
            last[m], at = t, c
            counts[m] += 1
        t += (steps[at] if at else 0) + 1        # назад к двери и толкнуть
        return any(all(_Door(t + w, last, counts, inv)._holds(q) for q in rule) for w in range(wait + 1))

    def grow(seq):
        if ok(seq):
            return True
        if len(seq) >= presses:
            return False
        return any(grow(seq + [c]) for c in cells)
    return grow([])


def _steps(env, start):
    """Шагов от start до каждой клетки, достижимой не проходя стен и дверей-загадок."""
    dist, todo = {start: 0}, [start]
    for c in todo:
        i, j = c
        for p in ((i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)):
            if p not in dist and 0 <= p[0] < env.n and 0 <= p[1] < env.n and \
                    env.grid[p[0]][p[1]] not in (WALL, RIDDLE, RIDDLE2):
                dist[p] = dist[c] + 1
                todo.append(p)
    return dist


def _region(env, start):
    """Клетки, достижимые от start, не проходя стен и дверей-загадок."""
    seen, todo = {start}, [start]
    while todo:
        i, j = todo.pop()
        for p in ((i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)):
            if p not in seen and 0 <= p[0] < env.n and 0 <= p[1] < env.n and \
                    env.grid[p[0]][p[1]] not in (WALL, RIDDLE, RIDDLE2):
                seen.add(p)
                todo.append(p)
    return seen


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
    ap.add_argument("--days", type=int, default=32)   # 16 уровней × 2 дня — весь план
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
